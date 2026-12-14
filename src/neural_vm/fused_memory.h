#pragma once

// Batch-one sparse lowering of PackedKernelMemory. The caller validates the
// frozen coefficients with validate_packed_memory before using this kernel.
// All value, gate, fault and codec equations operate in FP64. Integer indices
// below are fixed tensor positions or sparse activation coordinates. No guest
// address, payload or opcode is converted to a host integer.

#include <algorithm>
#include <vector>

struct Memory {
    double* table;
    int rows, cols, maximum_pages;

    static double relu(double x) { return std::max(x, 0.0); }
    static double bit(double x) { return relu(x) - relu(x - 1); }

    template <int width> static double pack(const double* bits) {
        double result = 0;
        for (int i = 0; i < width; ++i) result += bits[i] * (1ULL << i);
        return result;
    }

    template <int width> static void unpack(double x, double* bits) {
        for (int i = width - 1; i >= 0; --i) {
            double power = 1ULL << i;
            bits[i] = bit(x - power + 1);
            x -= power * bits[i];
        }
    }

    // Each decoder row is ReLU(1 - HammingDistance(pattern, input)).
    // Factor the rows into a prefix tree. A zero prefix cannot have any
    // nonzero descendants. Binary inputs give exactly one surviving leaf.
    struct Support {
        int position;
        double weight;
    };
    static Support select(const double* inputs, int count) {
        Support node{0, 1};
        for (int stride = 1; stride < count; stride *= 2) {
            double x = *inputs++;
            double left = relu(node.weight - x);
            double right = relu(node.weight + x - 1);
            if (right > 0) node.position += stride;
            node.weight = left + right;
        }
        return node;
    }

    Support word_support(const double* bits) const {
        int low_bits = 0;
        for (int n = cols; n > 1; n /= 2) ++low_bits;
        Support col = select(bits, cols);
        Support row = select(bits + low_bits, rows);
        return {row.position * cols + col.position, row.weight * col.weight};
    }

    void scalar(const double* req, double* out, bool commit, double limit) {
        double effective = pack<32>(req) + pack<32>(req + 32);
        double bad = 0;
        for (int i = 0; i < 8; ++i)
            bad += relu(bit(effective + i - limit + 1) + req[128 + i] - 1);
        out[64] = bit(bad);
        if (out[64] > 0) return;

        double effective_bits[34], data[96]={};
        unpack<34>(effective, effective_bits);
        double base = pack<32>(effective_bits + 2);
        // Only words with a live lane need a read. For committed writes
        // preserve the full original three-cell projection, including the
        // exact bit pattern of untouched lanes.
        bool live[3]={commit,commit,commit};
        double gates[4];
        for (int offset=0; offset<4; ++offset) {
            double gate=relu(1 - (offset % 2 ? 1 - effective_bits[0] : effective_bits[0])
                               - (offset / 2 ? 1 - effective_bits[1] : effective_bits[1]));
            gates[offset]=gate;
            if (gate!=0 && !commit)
                for (int lane=0; lane<8; ++lane)
                    if (req[128+lane]!=0) live[(lane+offset)/4]=true;
        }
        Support slots[3];
        for (int i = 0; i < 3; ++i) {
            if (!live[i]) continue;
            double bits[32];
            unpack<32>(base + i, bits);
            slots[i] = word_support(bits);
            unpack<32>(table[slots[i].position] * slots[i].weight, data + 32 * i);
        }
        // The alignment tensor has a single nonzero at byte i + offset
        // in output row i. Fuse both directions of this one-hot projection.
        for (int offset = 0; offset < 4; ++offset) {
            double gate = gates[offset];
            if (gate == 0) continue;
            for (int i = 0; i < 64; ++i) {
                double allowed = gate * req[128 + i / 8];
                double& old = data[8 * offset + i];
                out[i] = allowed * old;
                old += allowed * (req[64 + i] - old);
            }
        }
        if (commit && req[136] > 0) {
            for (int i = 0; i < 3; ++i) {
                double& cell = table[slots[i].position];
                cell += slots[i].weight * (pack<32>(data + 32 * i) - cell);
            }
        }
    }

    struct Bulk {
        double* table;
        int cells;
        double begin, end, copy, fill;
        double shift[34];
        std::vector<double> staged;

        // Sparse backward evaluation of the selected output of every
        // power-of-two roll. Each layer has one surviving tensor edge.
        double permuted(int slot) const {
            int i = 2;
            for (int stride = 1; stride < cells; stride *= 2) {
                if (shift[i++] > 0) {
                    slot += stride;
                    if (slot >= cells) slot -= cells;
                }
            }
            return table[slot];
        }

        double replacement(int slot) const {
            double bytes[64] = {};
            if (copy > 0) {
                unpack<32>(permuted(slot), bytes);
                unpack<32>(permuted(slot + 1 == cells ? 0 : slot + 1), bytes + 32);
            }
            double original[32];
            unpack<32>(table[slot], original);
            double result = 0;
            for (int i = 0; i < 4; ++i) {
                double incoming = 0;
                for (int offset = 0; offset < 4; ++offset) {
                    double gate = relu(1 - (offset % 2 ? 1 - shift[0] : shift[0])
                                         - (offset / 2 ? 1 - shift[1] : shift[1]));
                    incoming += gate * pack<8>(bytes + 8 * (i + offset));
                }
                double value = copy * incoming + (1 - copy) * fill;
                double position = 4 * slot + i;
                double mask = bit(position - begin + 1) - bit(position - end + 1);
                double kept = (1 - mask) * pack<8>(original + 8 * i);
                result += (kept + mask * value) * (1U << (8 * i));
            }
            return result;
        }

        // The minimum and maximum of each fixed block bound the original
        // per-byte ReLU mask. Skip zero blocks and broadcast a fully enabled
        // fill. For copies read the complete support before any writes, so
        // overlapping lanes always observe the original tensor.
        template <bool publish> void visit(int lo, int hi, std::size_t& cursor) {
            if (bit(4 * hi - begin) * bit(end - 4 * lo) == 0) return;
            if (copy == 0 && bit(4 * lo - begin + 1) * bit(end - 4 * hi + 1) > 0) {
                std::fill(table + lo, table + hi, fill * 16843009.0);
                return;
            }
            if (hi - lo > 1) {
                int mid = (lo + hi) / 2;
                visit<publish>(lo, mid, cursor);
                visit<publish>(mid, hi, cursor);
            } else if (publish) {
                table[lo] = staged[cursor++];
            } else if (copy > 0) {
                staged.push_back(replacement(lo));
            } else {
                table[lo] = replacement(lo);
            }
        }
    };

    void bulk(const double* req, double* out, bool commit, double limit) {
        double dst = pack<32>(req + 139);
        double src = pack<32>(req + 171);
        double len = pack<32>(req + 203);
        double copy = req[235];
        double bad_src = relu(bit(src + len - limit) + copy - 1);
        out[64] = bit(bit(dst + len - limit) + bad_src);
        if (!commit || out[64] > 0 || bit(len) == 0) return;
        Bulk op{table, rows * cols, dst, dst + len, copy, pack<8>(req + 171), {}, {}};
        unpack<34>(src - dst + 4294967296.0, op.shift);
        std::size_t cursor = 0;
        op.visit<false>(0, op.cells, cursor);
        if (copy > 0) op.visit<true>(0, op.cells, cursor);
    }

    void respond(const double* req, double* out, bool commit) {
        std::fill(out, out + 129, 0.0);
        double& pages = table[rows * cols];
        // For a bounded page count all higher ReLU thresholds have zero
        // activation. The response was cleared above.
        if (pages >= 0 && pages <= 1024) unpack<11>(pages, out + 65);
        else unpack<32>(pages, out + 65);
        // These are mutually exclusive output gates of the frozen request
        // circuit. Inactive branches have zero response and identity state.
        if (req[137] > 0) scalar(req, out, commit, pages * 65536);
        if (req[236] > 0) bulk(req, out, commit, pages * 65536);
        if (req[138] > 0) {
            double delta = pack<32>(req + 203);
            double failure = bit(pages + delta - maximum_pages);
            for (int i = 0; i < 32; ++i)
                out[97 + i] = relu(out[65 + i] - failure) + failure;
            if (commit) pages += relu(delta - failure * 4294967296.0);
        }
    }
};

inline void memory_response(double* memory, int rows, int cols, int maximum_pages,
                            const double* request, double* response, bool commit) {
    Memory{memory, rows, cols, maximum_pages}.respond(request, response, commit);
}
