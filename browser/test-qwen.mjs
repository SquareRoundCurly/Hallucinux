// Compare the browser decoder and tokenizer with a separate CPU reference.
// PYTHONPATH=src artifacts/unkernel/cuda-env/bin/python scripts/export_browser_qwen.py --reference
// node browser/test-qwen.mjs [--buffered]
import assert from "node:assert/strict";
import { createReadStream, readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { ChatCodec, END } from "../web/codec.js";
import { createQwen, prepareQwen } from "../web/qwen.js";

const {cases, routes} = JSON.parse(readFileSync("artifacts/goal015/qwen/reference.json"));
const directory = "artifacts/goal015/dist/";
const base = "artifacts/goal012/base/model.safetensors";
const codec = new ChatCodec(readFileSync("artifacts/goal012/base/tokenizer.json"));
const assets = {
  "qwen.wasm": readFileSync(directory + "qwen.wasm"),
  "adapter.bin": gunzipSync(readFileSync(directory + "adapter.bin.gz")),
};
async function load() {
  if (process.argv.includes("--buffered")) {
    return createQwen({...assets, "model.safetensors": readFileSync(base)});
  }
  const {bytes, finish} = await prepareQwen(assets);
  assert.throws(finish, /safetensors/);
  let offset = 0;
  for await (const chunk of createReadStream(base)) {
    bytes.set(chunk, offset);
    offset += chunk.length;
  }
  assert.equal(offset, bytes.length);
  return finish();
}
const decoder = await load();
for (const test of [...routes, ...cases]) {
  assert.equal(decoder.route(test.user, ...test.flags), test.route);
}
assert.throws(() => decoder.generate([], "base"));
assert.throws(() => decoder.generate([42], "base", 1024));
assert.throws(() => decoder.generate([-1], "base"));
assert.throws(() => decoder.route([151936], false, false));
console.log(JSON.stringify({tensorBytes: decoder.tensorBytes, routes: routes.length + cases.length}));
for (const test of cases) {
  assert.deepEqual(codec.prompt(test.visible), test.prompt);
  const raw = Buffer.from(test.logits, "base64");
  const cpu = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
  const started = performance.now();
  const actual = decoder.firstLogits(test.prompt, test.route);
  const prefillMs = Math.round(performance.now() - started);
  assert.equal(actual.length, cpu.length);
  let largest = 0, squares = 0;
  for (let i = 0; i < cpu.length; ++i) {
    const delta = Math.abs(actual[i] - cpu[i]);
    largest = Math.max(largest, delta);
    squares += delta * delta;
  }
  const rms = Math.sqrt(squares / cpu.length);
  const decodeStart = performance.now();
  const tokens = decoder.generate(test.prompt, test.route, 48);
  const decodeMs = Math.round(performance.now() - decodeStart);
  console.log(JSON.stringify({
    route: test.route, prompt: test.prompt.length, largest, rms,
    prefillMs, decodeMs, generated: tokens.length, expected: test.text,
  }));
  assert.ok(largest < 0.005 && rms < 0.001, "CPU logit disagreement");
  assert.deepEqual(tokens, test.tokens);
  assert.equal(tokens.at(-1), END);
  assert.equal(codec.render(tokens.slice(0, -1)), test.text);
}
