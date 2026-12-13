// Batch-one CPU tensor kernel for KernelCPU. The ABI contains only tensor
// shapes, sparse graph connections, coefficients, raw states and a step limit.
// It has no operation names, Wasm encodings, or guest-specific constants.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "fused_memory.h"

namespace {
using std::copy_n;
using std::fill_n;
using std::vector;
inline double positive(double x) { return std::max(x, 0.); }

// CompactCircuit flattened into a topologically sorted sparse matrix.
// Survivor copies become aliases to immutable earlier wires. Rows retain the
// original scatter-add order. Only hidden rows have a ReLU.
struct Graph {
    int inputs, nodes, outputs;
    const int *offsets, *indices;
    const double *weights, *bias;

    void eval(const double* x, double* y, double* tape) const {
        copy_n(x, inputs, tape);
        for (int i = 0; i < nodes; ++i) {
            double sum = bias[i];
            for (int j = offsets[i]; j < offsets[i+1]; ++j)
                sum += tape[indices[j]] * weights[j];
            tape[inputs+i] = positive(sum);
        }
        for (int i = nodes; i < nodes+outputs; ++i) {
            double sum = 0;
            for (int j = offsets[i]; j < offsets[i+1]; ++j)
                sum += tape[indices[j]] * weights[j];
            y[i-nodes] = sum;
        }
    }
};

#include "fused_pruning.h"

inline double pack32(const double* bits) {
    double value = 0;
    for (int i=31; i>=0; --i) value = value * 2 + bits[i];
    return value;
}

inline void unpack(double value, double* bits, int width) {
    for (int i = width - 1; i >= 0; --i) {
        double power = double(1u << i);
        double bit = positive(value - power + 1) - positive(value - power);
        bits[i] = bit;
        value -= bit * power;
    }
}

// FactorizedAddress rows are ReLU(1 - sum of mismatching input bits).
// At every level a mismatched prefix has zero support for all descendants.
// Propagate only nonzero activations through this binary tree. The resulting
// sparse row/column coordinates address the frozen coefficient tensor.
inline int support(const double* bits, int count) {
    int row = 0;
    for (int i=count-1; i>=0; --i) {
        const double left = positive(1 - bits[i]);
        const double right = positive(1 - (1 - bits[i]));
        row *= 2;
        if (right == 1) ++row;
        else if (left != 1) return -1;
    }
    return row;
}

struct Table {
    int bits, width, prefix, field;
    const double* values;

    // A small direct-mapped cache for repeatedly activated frozen rows.
    // Store only unpacked tensor coefficients, never any mutable guest state.
    struct Cache {
        struct Entry {
            const double* source = nullptr;
            vector<double> output;
        };
        vector<Entry> items;
        explicit Cache(int size) : items(size) {}
    };

    void read(double query, double* out, Cache* cache=nullptr) const {
        double code[24];
        unpack(query, code, bits);
        const int half = bits / 2;
        const int col = support(code, half);
        const int row = support(code+half, bits-half);
        const int words = (field+31)/32;
        if (row < 0 || col < 0) {
            fill_n(out, width-words+field, 0.);
            return;
        }
        const double* hit = values +
            (size_t(col) * (1u << (bits-half)) + row) * width;
        Cache::Entry* entry = nullptr;
        if (cache && field) {
            entry = &cache->items[(row * 31 + col) % cache->items.size()];
            if (entry->source == hit) {
                copy_n(entry->output.data(), width-words+field, out);
                return;
            }
        }
        copy_n(hit, prefix, out);
        for (int i=0; i<words; ++i) {
            double word[32];
            unpack(hit[prefix+i], word, 32);
            copy_n(word, std::min(field - i*32, 32), out+prefix+i*32);
        }
        copy_n(hit+prefix+words, width-prefix-words, out+prefix+field);
        if (entry) {
            entry->output.assign(out, out+width-words+field);
            entry->source = hit;
        }
    }
};

// Fused ScalarAddress and a sparse one-hot contraction. Queries are never
// cast to indices. A zero mask returns a null row, i.e. the additive identity.
inline double* select_row(double* data, int count, int width, double query) {
    if (!data || query <= 0 || query >= count + 1) return nullptr;
    for (int i=0; i<count; ++i) {
        const double d = query - (i+1);
        if (positive(1 - positive(d) - positive(-d)) == 1)
            return data + size_t(i)*width;
    }
    return nullptr;
}
inline void read_row(const double* src, double* out, int length) {
    if (src) copy_n(src, length, out);
    else fill_n(out, length, 0.);
}

struct Expert {
    Graph network;
    double key;
    int binary, width;
};

struct Bank {
    int count, size;
    const Expert* experts;
    void eval(double query, const double* left, const double* right,
              double* output, double* tape) const {
        fill_n(output, size, 0.);
        for (int i=0; i<count; ++i) {
            const Expert& e = experts[i];
            const double gate = positive(1 - positive(query-e.key) - positive(e.key-query));
            if (gate <= .5) continue;  // torch.cond on a frozen expert activation
            double in[128], out[66];
            if (e.binary) {
                int half = e.network.inputs / 2;
                copy_n(left, half, in);
                copy_n(right, half, in+half);
            } else copy_n(right, e.network.inputs, in);
            e.network.eval(in, out, tape);
            for (int j=0; j<e.width; ++j) output[j] += gate*out[j];
            for (int j=e.width; j<e.network.outputs; ++j)
                output[64+j-e.width] += gate*out[j];
        }
    }
};

struct Weights {
    int depth, stack, locals, globals, rows, columns, maximum_pages, tape_size;
    Table program, functions, indirect, branch;
    Graph transition, request, route;
    Bank floating, integer;
    const uint8_t* binary;
};

struct State {
    double *control, *stack, *frames, *locals, *globals, *memory;
};

struct Forward {
    const Weights& w;
    int metadata;
    vector<double> tape, inputs;
    ConditionalGraph transition;
    Table::Cache program_cache{2048}, function_cache{128};
    bool prune;

    Forward(const Weights& weights, bool use_pruning)
        : w(weights), metadata(4 + 2*w.locals), tape(w.tape_size), inputs(w.transition.inputs),
          transition(w.transition, 14, w.binary), prune(use_pruning) {}

    void step(State& s) {
        double *control=inputs.data(), *ins=control+14, *frame=ins+68;
        double *callee=frame+3, *current=callee+metadata, *top=current+metadata;
        double *local=top+198, *global=local+66, *response=global+66;
        copy_n(s.control,14,control);
        w.program.read(control[0], ins, &program_cache);
        const double key = pack32(ins+1)+1;
        double* live_frame = select_row(s.frames,w.depth,3,control[2]);
        double* live_locals = select_row(s.locals,w.depth,w.locals*66,control[2]);
        read_row(live_frame,frame,3);
        w.functions.read(frame[0],current,&function_cache);
        for (int i=0; i<3; ++i)
            read_row(select_row(s.stack,w.stack,66,control[1]-i),top+66*i,66);
        double route[4]={}, indirect[2]={}, branch[2]={};
        if (w.route.outputs) {
            double routing_input[134];
            copy_n(ins,68,routing_input);
            copy_n(top,66,routing_input+68);
            w.route.eval(routing_input,route,tape.data());
            w.indirect.read(route[1],indirect);
            w.branch.read(route[3],branch);
        }
        w.functions.read(key*(1-route[0])+indirect[0]*route[0],callee,&function_cache);
        auto local_row=select_row(live_locals,w.locals,66,key);
        auto global_row=select_row(s.globals,w.globals,66,key);
        read_row(local_row,local,66);
        read_row(global_row,global,66);

        double request[237];
        double* tail=response;
        if (w.rows) {
            double memory_input[280];
            copy_n(control,82,memory_input);
            copy_n(top,198,memory_input+82);
            w.request.eval(memory_input,request,tape.data());
            memory_response(s.memory,w.rows,w.columns,w.maximum_pages,request,response,false);
            tail+=129;
        }
        if (w.route.outputs) {
            tail[0]=route[0]; tail[1]=route[2];
            copy_n(indirect,2,tail+2);
            copy_n(branch,2,tail+4);
            tail+=6;
        }
        w.floating.eval(ins[0],top+66,top,tail,tape.data());
        tail+=w.floating.size;
        w.integer.eval(ins[0],top+66,top,tail,tape.data());
        double output[89];
        if (prune) transition.eval(inputs.data(),output,tape.data());
        else w.transition.eval(inputs.data(),output,tape.data());
        copy_n(output,14,s.control);
        if (!output[85]) return;  // atomic execute mask
        // Sparse rank-one updates. Read all call arguments from the old stack
        // before clearing retired slots. Only the output gates drive writes.
        if (output[81] && local_row) copy_n(top,66,local_row);
        if (output[82] && global_row) copy_n(top,66,global_row);
        if (output[83]) {
            auto new_frame=select_row(s.frames,w.depth,3,control[2]+1);
            auto new_locals=select_row(s.locals,w.depth,w.locals*66,control[2]+1);
            if (new_frame && new_locals) {
                copy_n(output+86,3,new_frame);
                for (int i=0; i<w.locals; ++i) {
                    double* target=new_locals+66*i;
                    const double delta=callee[1]-i;
                    if (positive(delta)-positive(delta-1) == 1) {
                        auto from=select_row(s.stack,w.stack,66,control[1]-callee[1]-route[0]+i+1);
                        read_row(from,target,64);
                    } else fill_n(target,64,0.);
                    copy_n(callee+4+2*i,2,target+64);
                }
            }
        }
        if (output[84] && live_frame) {
            fill_n(live_frame,3,0.);
            fill_n(live_locals,w.locals*66,0.);
        }
        for (int i=0; i<w.stack; ++i) {
            // Slots above the old stack are already canonical zeros.
            if (control[1] <= i) break;
            const double delta=output[1]-i;
            if (positive(delta)-positive(delta-1) == 0) fill_n(s.stack+66*i,66,0.);
        }
        if (auto slot=select_row(s.stack,w.stack,66,output[14])) copy_n(output+15,66,slot);
        if (w.rows && (request[136] || request[138] || request[236]))
            memory_response(s.memory,w.rows,w.columns,w.maximum_pages,request,response,true);
    }
};
}  // namespace

extern "C" int64_t neural_run(const Weights* weights, State* state, int64_t budget,
                              uint8_t* bytes, int64_t* written, int prune) noexcept {
    try {
        Forward forward(*weights, prune != 0);
        int64_t steps=0;
        *written=0;
        while (steps<budget && state->control[3]==0) {
            forward.step(*state);
            ++steps;
            if (state->control[5]) {
                double byte=0;
                for (int bit=7; bit>=0; --bit) {
                    double lane=state->control[6+bit];
                    if (lane != 0 && lane != 1) return -2;
                    byte=byte*2+lane;
                }
                if (!(byte >= 0 && byte <= 255 && std::floor(byte)==byte)) return -2;
                bytes[(*written)++]=static_cast<uint8_t>(byte);
            }
        }
        return steps;
    } catch (...) { return -1; }
}
