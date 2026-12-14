// Qwen2.5-0.5B decoder and the Goal 014 learned router. The asset loader
// authenticates the files before this module maps their tensors into Wasm.
const CONTEXT = 1024;
const VOCAB = 151936;
const END = 151645;
const ROUTES = ["base", "context", "workspace", "workspace_turn"];
const PREFIX_BYTES = 32288;

function mapBase(wasm, source) {
  const size = source.byteLength - PREFIX_BYTES;
  const headerSize = PREFIX_BYTES - 8;
  if (new DataView(source.buffer, source.byteOffset).getBigUint64(0, true) !== BigInt(headerSize)) {
    throw new Error("Unexpected Qwen safetensors header");
  }
  const header = JSON.parse(new TextDecoder().decode(source.subarray(8, 8 + headerSize)));
  const offsets = [];
  const base = wasm.base_buffer() + PREFIX_BYTES;
  function tensor(name, ...shape) {
    const entry = header["model." + name];
    const [start, end] = entry?.data_offsets ?? [];
    const bytes = shape.reduce((n, d) => n * d, 2);
    if (
      entry?.dtype !== "BF16" || entry.shape.length !== shape.length ||
      shape.some((d, i) => entry.shape[i] !== d) ||
      !Number.isInteger(start) || start < 0 || start % 2 !== 0 ||
      end !== start + bytes || end > size
    ) throw new Error("Unexpected Qwen tensor " + name);
    offsets.push(base + start);
  }
  // Pointer order matches Weights and Layer in browser/qwen.c.
  tensor("embed_tokens.weight", VOCAB, 896);
  tensor("norm.weight", 896);
  for (let i = 0; i < 24; ++i) {
    const layer = "layers." + i + ".";
    tensor(layer + "input_layernorm.weight", 896);
    tensor(layer + "post_attention_layernorm.weight", 896);
    for (const [part, count] of [["q", 896], ["k", 128], ["v", 128]]) {
      const prefix = layer + "self_attn." + part + "_proj.";
      tensor(prefix + "weight", count, 896);
      tensor(prefix + "bias", count);
    }
    tensor(layer + "self_attn.o_proj.weight", 896, 896);
    tensor(layer + "mlp.gate_proj.weight", 4864, 896);
    tensor(layer + "mlp.up_proj.weight", 4864, 896);
    tensor(layer + "mlp.down_proj.weight", 896, 4864);
  }
  const memory = wasm.memory.buffer;
  new Uint32Array(memory, wasm.weight_table(), 290).set(offsets);
}

function checkTokens(tokens) {
  if (!Number.isInteger(tokens.length) || tokens.length < 1 || tokens.length > CONTEXT) {
    throw new Error("Invalid Qwen input length");
  }
  for (let i = 0; i < tokens.length; ++i) {
    const id = tokens[i];
    if (!Number.isInteger(id) || id < 0 || id >= VOCAB) throw new Error("Invalid Qwen token");
  }
}

export async function createQwen(assets) {
  const { bytes, finish } = await prepareQwen(assets);
  const model = assets["model.safetensors"];
  if (model.byteLength !== bytes.byteLength) throw new Error("Invalid Qwen model size");
  bytes.set(model);
  return finish();
}

// The caller fills bytes with the pinned safetensors file, verifies the
// download and calls finish() exactly once before using the decoder.
export async function prepareQwen(assets) {
  const { instance } = await WebAssembly.instantiate(assets["qwen.wasm"]);
  const wasm = instance.exports;
  wasm._initialize();
  const adapter = assets["adapter.bin"];
  if (adapter.byteLength !== wasm.adapter_bytes()) throw new Error("Invalid Goal 014 adapter size");
  const memory = wasm.memory.buffer;
  new Uint8Array(memory, wasm.adapter_buffer(), wasm.adapter_bytes()).set(adapter);
  const bytes = new Uint8Array(memory, wasm.base_buffer(), wasm.base_bytes());
  return {
    bytes,
    finish() {
      mapBase(wasm, bytes);
      return decoder(wasm);
    },
  };
}

function decoder(wasm) {
  const memory = wasm.memory.buffer;
  const ids = new Uint32Array(memory, wasm.token_buffer(), CONTEXT);
  const previous = new Uint32Array(CONTEXT);
  let cached = 0;
  let branch = null;

  function route(userTokenIDs, hasPriorUser, hasPriorTool) {
    checkTokens(userTokenIDs);
    ids.set(userTokenIDs);
    return ROUTES[wasm.route(userTokenIDs.length, +!!hasPriorUser, +!!hasPriorTool)];
  }

  function prefill(prompt, route) {
    checkTokens(prompt);
    if (!ROUTES.includes(route)) throw new Error("Unknown Qwen route");
    const enabled = route !== "base";
    // Reuse only tokens that still have identical causal inputs. Recompute
    // the final token for fresh logits even on an exactly repeated prompt.
    let start = 0;
    if (branch === enabled) {
      const common = Math.min(cached, prompt.length - 1);
      while (start < common && previous[start] === prompt[start]) ++start;
    }
    cached = 0;
    branch = enabled;
    ids.set(prompt);
    const token = wasm.forward(start, prompt.length, enabled);
    previous.set(prompt);
    cached = prompt.length;
    return token;
  }

  function generate(promptTokenIDs, route, maxTokens = 48) {
    if (!Number.isInteger(maxTokens) || maxTokens < 1 || promptTokenIDs.length + maxTokens > CONTEXT) {
      throw new Error("Insufficient remaining Qwen context");
    }
    let token = prefill(promptTokenIDs, route);
    const result = [];
    for (let i = 0; i < maxTokens; ++i) {
      result.push(token);
      if (token === END) return result;
      if (i + 1 < maxTokens) {
        ids[cached] = previous[cached] = token;
        token = wasm.forward(cached, cached + 1, branch);
        ++cached;
      }
    }
    throw new Error("Unterminated Qwen generation");
  }

  return {
    route,
    generate,
    // Copy a single distribution for comparison with the CPU reference.
    firstLogits(prompt, route) {
      prefill(prompt, route);
      return new Float32Array(memory, wasm.logit_buffer(), VOCAB).slice();
    },
    get tensorBytes() { return wasm.base_bytes() - PREFIX_BYTES + wasm.adapter_bytes(); },
  };
}
