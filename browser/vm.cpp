// Wasm reactor for the same FP64 forward pass as the desktop runner.
// The host verifies the image's SHA-256 before passing any coefficients here.
#include <unistd.h>
#include "../src/neural_vm/fused.cpp"

namespace {
// The image uses u32 byte offsets instead of platform-dependent pointers.
// Its descriptors are little-endian u32 words, followed by aligned arrays.
struct Reader {
    const uint8_t* image;
    size_t bytes;
    const uint32_t* cursor;
    const uint32_t* end;

    int number() {
        if (cursor >= end || *cursor > INT32_MAX) __builtin_trap();
        return int(*cursor++);
    }

    template<class T> const T* array(size_t count) {
        size_t offset = number();
        if (offset > bytes || count > (bytes-offset)/sizeof(T) || offset%alignof(T))
            __builtin_trap();
        return reinterpret_cast<const T*>(image+offset);
    }

    Table table() {
        Table t{number(),number(),number(),number(),nullptr};
        if (t.bits > 24) __builtin_trap();
        t.values = array<double>((size_t(1)<<t.bits) * t.width);
        return t;
    }

    Graph graph() {
        Graph g{number(),number(),number(),nullptr,nullptr,nullptr,nullptr};
        size_t rows = size_t(g.nodes)+g.outputs;
        g.offsets = array<int>(rows+1);
        size_t edges = g.offsets[rows];
        g.indices = array<int>(edges);
        g.weights = array<double>(edges);
        g.bias = array<double>(g.nodes);
        return g;
    }

    Bank bank(vector<Expert>& experts) {
        int count = number(), size = number();
        experts.reserve(count);
        for (int i=0; i<count; ++i)
            experts.push_back({graph(),double(number()),number(),number()});
        return {count,size,experts.data()};
    }
};

Weights weights;
vector<Expert> floating, integer;
State state;
Cache* cache;
vector<uint8_t> direct_output;
uint8_t* image;
uint32_t image_bytes, cells;
} // namespace

// Each worker has its own isolated instance. Installing immutable weights
// and shaping its shared state happen once, even across shell resets.
extern "C" __attribute__((export_name("reserve")))
uint8_t* reserve_image(uint32_t bytes, uint32_t state_cells) {
    if (image || !bytes || bytes%8 || bytes > 256u*1024*1024 ||
        !state_cells || state_cells > 16u*1024*1024) return nullptr;
    // Both allocations live for the reactor's lifetime. Request exact Wasm
    // pages here to avoid rounding these large tensors to powers of two.
    const uint32_t page = 65536;
    void* memory = sbrk((bytes+8*state_cells+page-1)/page*page);
    if (memory == reinterpret_cast<void*>(-1)) return nullptr;
    image = static_cast<uint8_t*>(memory);
    image_bytes = bytes;
    cells = state_cells;
    return image;
}

extern "C" __attribute__((export_name("prepare")))
double* prepare() {
    if (cache || !image) return nullptr;
    const auto* words = reinterpret_cast<const uint32_t*>(image);
    if (words[0] > image_bytes/4-1) return nullptr;
    Reader r{image,image_bytes,words+1,words+1+words[0]};
    weights = {
        r.number(),r.number(),r.number(),r.number(),r.number(),r.number(),r.number(),r.number(),
        r.table(),r.table(),r.table(),r.table(),
        r.graph(),r.graph(),r.graph(),r.bank(floating),r.bank(integer),nullptr
    };
    const auto& w = weights;
    weights.binary = r.array<uint8_t>(w.transition.inputs+w.transition.nodes);
    if (r.cursor != r.end) return nullptr;
    auto* active = reinterpret_cast<double*>(image+image_bytes);
    uint32_t state_cells = cells;
    auto take = [&](size_t n) {
        if (n > state_cells) __builtin_trap();
        auto* p = active+(cells-state_cells);
        state_cells -= n;
        return p;
    };
    state = {take(14),take(66*w.stack),take(3*w.depth),take(66*w.locals*w.depth),
             take(66*w.globals),take((w.rows+1)*w.columns)};
    if (state_cells) return nullptr;
    cache = neural_cache(&weights,1);
    return cache ? active : nullptr;
}

extern "C" __attribute__((export_name("run")))
int run(int budget) {
    if (!cache || budget < 1 || budget > 1000000) return -1;
    direct_output.resize(budget);
    int64_t written = 0;
    int64_t steps = neural_run(&weights,cache,&state,budget,direct_output.data(),&written,1,1);
    // Linux I/O is via suspended imports, never the older CPU byte lane.
    return written ? -2 : int(steps);
}
