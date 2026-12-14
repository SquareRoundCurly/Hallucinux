// Fast offline checks for the exact release files. No user or local model cache required.
import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {readFile} from "node:fs/promises";
import test from "node:test";
import {gunzipSync} from "node:zlib";
import {END} from "../web/codec.js";
import {localAsset, upstream} from "../web/load.js";
import {parseCall, Workspace} from "../web/workspace.js";

const sha = bytes => createHash("sha256").update(bytes).digest("hex");
const files = JSON.parse(await readFile("web/assets/manifest.json"));
test("release bytes, Wasm modules and upstream identities", async () => {
  const identity = JSON.parse(await readFile("models/goal-014/selected/bundle.json"));
  for (const [name, file] of Object.entries(files)) {
    if (file.hashes) {
      assert.equal(identity.base_sha256[name], file.sha256);
      assert.equal(file.url, "https://huggingface.co/" + identity.model + "/resolve/" +
        identity.revision + "/" + name);
      assert.equal(file.hashes.length, Math.ceil(file.size / file.chunk));
      assert.ok(file.hashes.every(hash => /^[a-f0-9]{64}$/.test(hash)));
      continue;
    }
    const asset = await readFile("web/" + file.url.split("?")[0]);
    const raw = name.endsWith(".gz") ? gunzipSync(asset) : asset;
    assert.equal(file.size, asset.length);
    assert.equal(file.expanded, raw.length);
    assert.equal(file.sha256, sha(raw));
    if (name.endsWith(".wasm")) assert.ok(WebAssembly.validate(raw));
  }
});

test("streaming checks individual chunks and rejects damaged assets", async () => {
  const bytes = Uint8Array.of(10, 11, 12, 13, 14);
  const target = new Uint8Array(bytes.length), progress = [];
  const file = {
    size: bytes.length, chunk: 3, url: "data:application/octet-stream;base64,CgsMDQ4=",
    hashes: [sha(bytes.slice(0, 3)), sha(bytes.slice(3))],
  };
  await upstream(file, target, n => progress.push(n));
  assert.deepEqual(target, bytes);
  assert.equal(progress.at(-1), bytes.length);
  file.hashes[1] = "invalid";
  await assert.rejects(upstream(file, target, () => {}), /integrity/);
  await assert.rejects(localAsset({...file, expanded: bytes.length, sha256: ""}, () => {}), /integrity/);
});

test("one printable command per model frame", () => {
  assert.equal(parseCall("linux\npython -c 'print(42)'"), "python -c 'print(42)'");
  assert.equal(parseCall("Please run pwd"), null);
  for (const cmd of ["", " ", "ls\npwd", "a".repeat(161), "λ".repeat(81)]) {
    assert.throws(() => parseCall("linux\n" + cmd), /Malformed/);
  }
});

test("feedback, history and reboot are separate operations", async () => {
  let resets = 0;
  const events = [], replies = ["linux\ncat /tmp/x", "linux\nexpr 17 + 1", "18"];
  const app = new Workspace({
    tensorBytes: 16,
    reset() { resets++; },
    async run(cmd, {onProgress, maxSteps}) {
      assert.equal(maxSteps, 100000000);
      onProgress(5);
      return {text: cmd.startsWith("cat") ? "17" : "18", steps: 5, status: "console"};
    },
  }, msg => events.push(msg));
  app.codec = {
    tokens: text => [text.length], history: chat => chat,
    prompt: history => {
      if (history.length > 1) assert.deepEqual(history.at(-1), ["tool", history.length === 3 ? "17" : "18"]);
      return [history.length];
    },
    render: () => replies.shift(),
  };
  app.model = {tensorBytes: 12, route: () => "workspace", generate: () => [0, END]};
  await app.chat("add one");
  assert.equal(events.at(-1).text, "18");
  assert.equal(app.stats().context, 6);
  assert.equal(app.stats().tensorBytes, 28);
  assert.equal(app.stats().steps, 10);
  app.clear();
  assert.equal(app.stats().context, 0);
  assert.equal(resets, 0);
  assert.equal(app.stats().steps, 10);
  app.reboot();
  assert.equal(resets, 1);
  assert.equal(app.stats().steps, 0);
})

test("a reply spelling a reserved delimiter cannot poison the worker history", async () => {
  const events = [];
  const app = new Workspace({tensorBytes: 16}, event => events.push(event));
  app.codec = {
    tokens: () => [0], prompt: () => [1], render: () => "<|im_end|>",
    history(chat) {
      if (chat.some(([, value]) => value.includes("<|im_end|>"))) throw new Error("Reserved control token");
      return [];
    },
  };
  app.model = {tensorBytes: 12, route: () => "base", generate: () => [0, END]};
  await assert.rejects(app.chat("test"), /Reserved control token/);
  assert.equal(app.stats().context, 0);
  assert.ok(!events.some(event => event.type === "answer"));
});
