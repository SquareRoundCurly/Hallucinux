// Qwen2.5-0.5B-Instruct and the selected Hallucinux LoRA + learned gate.
// Each worker owns a single Wasm memory. JS supplies authenticated tensors,
// prompt IDs, a branch choice and the prefix length shared with the last call.
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <wasm_simd128.h>

#define EXPORT(name) __attribute__((export_name(#name)))
enum {
    D = 896, MLP = 4864, QKV = 1152, KV = 128, HEAD = 64, DEPTH = 24,
    VOCAB = 151936, CTX = 1024, RANK = 16, FIRST_LORA = 8, BATCH = 64
};

typedef uint16_t BF;
typedef struct {
    const BF *pre, *post, *q, *qb, *k, *kb, *v, *vb, *out, *gate, *up, *down;
} Layer;
typedef struct {
    const BF *embedding, *norm;
    Layer blocks[DEPTH];
} Weights;
typedef struct {
    float qa[RANK * D], qb[QKV * RANK];
    float oa[RANK * D], ob[D * RANK];
    float da[RANK * MLP], db[D * RANK];
} LoRA;
typedef struct {
    LoRA blocks[DEPTH - FIRST_LORA];
    float project[96][D], project_bias[96];
    float conv[96][96][3], conv_bias[96];
    float hidden[128][290], hidden_bias[128];
    float classifier[4][128], classifier_bias[4];
    float cos[CTX][32], sin[CTX][32];
} Adapter;

// Reserve the full safetensors file, including the header. A streaming
// download can write here directly without a second copy of the backbone.
static BF model[988097824 / 2] __attribute__((aligned(16)));
static Weights weights;
static Adapter adapter;
static uint32_t ids[CTX];
static float logits[VOCAB];
static float keys[DEPTH][CTX][KV], values[DEPTH][CTX][KV];
static float x[BATCH][D], norm[BATCH][D], attn[BATCH][D], proj[BATCH][D];
static float qkv[BATCH][QKV], up[BATCH][MLP], gate[BATCH][MLP];
static float router_x[CTX][96];

EXPORT(base_buffer) BF *base_buffer(void) { return model; }
EXPORT(base_bytes) int base_bytes(void) { return sizeof(model); }
EXPORT(adapter_buffer) Adapter *adapter_buffer(void) { return &adapter; }
EXPORT(adapter_bytes) int adapter_bytes(void) { return sizeof(adapter); }
EXPORT(weight_table) Weights *weight_table(void) { return &weights; }
EXPORT(token_buffer) uint32_t *token_buffer(void) { return ids; }
EXPORT(logit_buffer) float *logit_buffer(void) { return logits; }

static float expand(BF value) {
    union { uint32_t u; float f; } bits = { .u = (uint32_t)value << 16 };
    return bits.f;
}

static float sum4(v128_t v) {
    float lo = wasm_f32x4_extract_lane(v, 0) + wasm_f32x4_extract_lane(v, 1);
    float hi = wasm_f32x4_extract_lane(v, 2) + wasm_f32x4_extract_lane(v, 3);
    return lo + hi;
}

// Inner dimensions in the transformer and learned projections are multiples of 4.
static float dot(const float *a, const float *b, int n) {
    v128_t v = wasm_f32x4_splat(0);
    for (int i = 0; i < n; i += 4) {
        v128_t product = wasm_f32x4_mul(wasm_v128_load(a+i), wasm_v128_load(b+i));
        v = wasm_f32x4_add(v, product);
    }
    return sum4(v);
}

static int argmax(const float *scores, int count) {
    int best = 0;
    for (int i = 1; i < count; ++i)
        if (scores[i] > scores[best]) best = i;
    return best;
}

static float gelu(float z) {
    return 0.5f * z * (1.0f + erff(z * 0.7071067811865475f));
}

// Router.forward on a single unpadded latest user message.
EXPORT(route) int route(int n, int prior_user, int prior_tool) {
    float word[D], features[290] = {0}, hidden[128], scores[4];
    for (int t = 0; t < n; ++t) {
        const BF *embedding = weights.embedding + ids[t] * D;
        for (int i = 0; i < D; ++i) word[i] = expand(embedding[i]);
        float scale = 1.0f / sqrtf(dot(word, word, D) / D + 1e-5f);
        for (int i = 0; i < D; ++i) word[i] *= scale;
        for (int i = 0; i < 96; ++i)
            router_x[t][i] = gelu(dot(adapter.project[i], word, D) + adapter.project_bias[i]);
    }
    for (int i = 0; i < 96; ++i) {
        float peak = -INFINITY, total = 0;
        for (int t = 0; t < n; ++t) {
            float y = adapter.conv_bias[i];
            for (int j = 0; j < 96; ++j) {
                const float *w = adapter.conv[i][j];
                if (t > 0) y += w[0] * router_x[t-1][j];
                y += w[1] * router_x[t][j];
                if (t+1 < n) y += w[2] * router_x[t+1][j];
            }
            peak = fmaxf(peak, gelu(y));
            total += router_x[t][i];
        }
        features[i] = peak;
        features[96+i] = router_x[0][i];
        features[192+i] = total / n;
    }
    features[288] = prior_user;
    features[289] = prior_tool;
    for (int i = 0; i < 128; ++i) {
        float s = dot(features, adapter.hidden[i], 288) + adapter.hidden_bias[i];
        s += features[288] * adapter.hidden[i][288];
        s += features[289] * adapter.hidden[i][289];
        hidden[i] = gelu(s);
    }
    for (int i = 0; i < 4; ++i)
        scores[i] = dot(hidden, adapter.classifier[i], 128) + adapter.classifier_bias[i];
    return argmax(scores, 4);
}

// Read each BF16 weight once per group of prompt tokens. Interleave zero
// halfwords to materialize the exact FP32 values in SIMD registers only.
static inline __attribute__((always_inline))
void tile(const BF *row, const float *input, int width, float bias,
          float *output, int stride, int count) {
    v128_t zero = wasm_i32x4_splat(0), sums[8];
    for (int t = 0; t < count; ++t) sums[t] = zero;
    for (int j = 0; j < width; j += 8) {
        v128_t w = wasm_v128_load(row + j);
        v128_t lo = wasm_i16x8_shuffle(zero,w, 0,8,1,9,2,10,3,11);
        v128_t hi = wasm_i16x8_shuffle(zero,w, 4,12,5,13,6,14,7,15);
        #pragma clang loop unroll(full)
        for (int t = 0; t < count; ++t) {
            const float *v = input + t * width + j;
            sums[t] = wasm_f32x4_add(sums[t], wasm_f32x4_mul(lo, wasm_v128_load(v)));
            sums[t] = wasm_f32x4_add(sums[t], wasm_f32x4_mul(hi, wasm_v128_load(v+4)));
        }
    }
    for (int t = 0; t < count; ++t) output[t * stride] = sum4(sums[t]) + bias;
}

static void linear(const BF *matrix, const BF *bias, const float *input, int width,
                   float *output, int rows, int stride, int n) {
    for (int r = 0; r < rows; ++r) {
        const BF *row = matrix + r * width;
        float b = bias ? expand(bias[r]) : 0;
        int t = 0;
        for (; t+8 <= n; t += 8)
            tile(row, input+t*width, width, b, output+r+t*stride, stride, 8);
        if (n-t >= 4) {
            tile(row, input+t*width, width, b, output+r+t*stride, stride, 4);
            t += 4;
        }
        if (n-t >= 2) {
            tile(row, input+t*width, width, b, output+r+t*stride, stride, 2);
            t += 2;
        }
        if (t < n) tile(row, input+t*width, width, b, output+r+t*stride, stride, 1);
    }
}

static void update(const float *a, const float *b, const float *input, int width,
                   float *output, int rows, int n) {
    for (int t = 0; t < n; ++t) {
        float low[RANK];
        for (int i = 0; i < RANK; ++i)
            low[i] = dot(a + i * width, input + t * width, width);
        for (int r = 0; r < rows; ++r)
            output[t * rows + r] += 2.0f * dot(low, b + r * RANK, RANK);
    }
}

static void rms(const float *input, const BF *weight, float *output) {
    float scale = 1.0f / sqrtf(dot(input, input, D) / D + 1e-6f);
    for (int j = 0; j < D; ++j) output[j] = input[j] * scale * expand(weight[j]);
}

static void rotate(float *head, int pos) {
    for (int j = 0; j < HEAD/2; ++j) {
        float a = head[j], b = head[j+32];
        float c = adapter.cos[pos][j], s = adapter.sin[pos][j];
        head[j] = a*c - b*s;
        head[j+32] = b*c + a*s;
    }
}

static void attention(int layer, int pos, float *query, float *output) {
    float scores[CTX];
    for (int h = 0; h < KV; h += HEAD) rotate(query+D+h, pos);
    memcpy(keys[layer][pos], query+D, KV*sizeof(float));
    memcpy(values[layer][pos], query+D+KV, KV*sizeof(float));
    for (int h = 0; h < D / HEAD; ++h) {
        float *q = query + h * HEAD, *y = output + h * HEAD;
        int kv = (h / 7) * HEAD;
        rotate(q, pos);
        float peak = -INFINITY;
        for (int i = 0; i <= pos; ++i) {
            scores[i] = dot(q, keys[layer][i]+kv, HEAD) * 0.125f;
            peak = fmaxf(peak, scores[i]);
        }
        float total = 0;
        for (int i = 0; i <= pos; ++i) {
            scores[i] = expf(scores[i] - peak);
            total += scores[i];
        }
        memset(y, 0, HEAD*sizeof(float));
        for (int i = 0; i <= pos; ++i) {
            const float *v = values[layer][i] + kv;
            v128_t probability = wasm_f32x4_splat(scores[i] / total);
            for (int j = 0; j < HEAD; j += 4) {
                v128_t contribution = wasm_f32x4_mul(probability, wasm_v128_load(v+j));
                wasm_v128_store(y+j, wasm_f32x4_add(wasm_v128_load(y+j), contribution));
            }
        }
    }
}

static void block(int layer, int pos, int n, int enabled) {
    const Layer *w = &weights.blocks[layer];
    const LoRA *lora = enabled && layer >= FIRST_LORA ? &adapter.blocks[layer-FIRST_LORA] : NULL;
    for (int t = 0; t < n; ++t) rms(x[t], w->pre, norm[t]);
    linear(w->q, w->qb, norm[0], D, qkv[0], D, QKV, n);
    linear(w->k, w->kb, norm[0], D, qkv[0]+D, KV, QKV, n);
    linear(w->v, w->vb, norm[0], D, qkv[0]+D+KV, KV, QKV, n);
    if (lora) update(lora->qa, lora->qb, norm[0], D, qkv[0], QKV, n);
    for (int t = 0; t < n; ++t) attention(layer, pos+t, qkv[t], attn[t]);
    linear(w->out, NULL, attn[0], D, proj[0], D, D, n);
    if (lora) update(lora->oa, lora->ob, attn[0], D, proj[0], D, n);
    for (int t = 0; t < n; ++t) {
        for (int j = 0; j < D; ++j) x[t][j] += proj[t][j];
        rms(x[t], w->post, norm[t]);
    }
    linear(w->gate, NULL, norm[0], D, gate[0], MLP, MLP, n);
    linear(w->up, NULL, norm[0], D, up[0], MLP, MLP, n);
    for (int t = 0; t < n; ++t) {
        for (int j = 0; j < MLP; ++j) {
            float a = gate[t][j];
            up[t][j] *= a / (1.0f + expf(-a));
        }
    }
    linear(w->down, NULL, up[0], MLP, proj[0], D, D, n);
    if (lora) update(lora->da, lora->db, up[0], MLP, proj[0], D, n);
    for (int t = 0; t < n; ++t)
        for (int j = 0; j < D; ++j) x[t][j] += proj[t][j];
}

// Append validated tokens ids[start:end] to the existing branch-specific cache.
EXPORT(forward) int forward(int start, int end, int enabled) {
    int n = 0;
    for (int pos = start; pos < end; pos += BATCH) {
        n = end-pos < BATCH ? end-pos : BATCH;
        for (int t = 0; t < n; ++t) {
            const BF *word = weights.embedding + ids[pos+t] * D;
            for (int j = 0; j < D; ++j) x[t][j] = expand(word[j]);
        }
        for (int i = 0; i < DEPTH; ++i) block(i, pos, n, enabled);
    }
    rms(x[n-1], weights.norm, norm[0]);
    linear(weights.embedding, NULL, norm[0], D, logits, VOCAB, VOCAB, 1);
    return argmax(logits, VOCAB);
}
