// Short real-kernel differential test. The expected digests are desktop
// FusedRunner FP64 tensors from Goal 014's clean KernelDriver snapshot.
// Run with node browser/test-vm.mjs [asset-directory] [--full].
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { gunzipSync } from "node:zlib";
import { GuestHost } from "../web/guest-host.js";
import { loadVM } from "../web/vm.js";

const root = process.argv.slice(2).find(arg => arg !== "--full") ?? "web/assets";
const vm = await loadVM({
  "vm.wasm": await readFile(join(root, "vm.wasm")),
  "vm.bin.gz": gunzipSync(await readFile(join(root, root === "web/assets" ? "vm.bin" : "vm.bin.gz"))),
});

const sha = value => createHash("sha256").update(value).digest("hex");

function hashes() {
  const names = ["control", "stack", "frames", "locals", "globals", "ram"];
  return names.map(name => sha(vm[name]));
}

const initial = hashes();
assert.equal(vm.parked.size, 19);
assert.throws(() => vm.run(-1), /budget/);
const task = vm.capture();
vm.zeroTask();
vm.restore(task);
assert.deepEqual(hashes(), initial);

// Native runner(model, driver.runtime.tasks.state, 100000) suspends
// at the first clock request. Chunking must not change its outputs.
assert.equal(vm.run(100), 100);
assert.equal(vm.run(100000), 202);
assert.equal(vm.control[3], 5);
assert.deepEqual(hashes(), [
  "0f8362043890ddd6703a9be609a20fd085a0af3dc2c6c0a0a56c798a192fa4e1",
  "8d500437a4b5876abe4057326cdaadfc3f8a985ef7cbd4fa58ea1d7a81b15341",
  "1ec2c55416961946705cdcd0c464dd65b3cb522a75cb5fb85859c07aa6fe52c1",
  "ae8e6e853ff5b46b35f71727e58d40e67a0405e403713eaa0897f07b290e8fda",
  "ef26e13a99c72805cd10db51ffce6fe410822fa50d1c069348fd50a87dc17a98",
  "fc11207cbb8d4974a940c3c83a2509a7e4521662a50ae04d808f62a107d1e418",
]);

// Native driver.run(250000, stdin=command + b"\n", chunk_size=100000).
// This crosses real I/O and task switches. Compare before the first output.
vm.reset();
const host = new GuestHost(vm);
const command = "python -c 'print(sum(range(11)))'";
host.enqueue(command);
const output = [];
let imports = 0;
function advance(remaining) {
  while (remaining > 0) {
    const steps = vm.run(Math.min(100000, remaining));
    assert.ok(steps > 0 && steps <= remaining);
    remaining -= steps;
    if (vm.control[3] === 5) {
      host.handle(output);
      imports++;
    }
  }
}
advance(250000);
assert.equal(imports, 30);
assert.deepEqual(output, []);
assert.deepEqual(hashes(), [
  "43f1cbcb3edf50d466944fbb56b7528bf2de315ed72cc574be93990a5ff87f0a",
  "1dbe3ea172a960421ded4894bb5873096352e4b1c590a896121b72efea9a7be1",
  "dffd61102dde9313fb5b9b1ed62383f4772b353b163efbcb050dd849e5e8b76f",
  "38a5686a8f16e0c59214e47110ba8430f172d7867281564163818bfa88da8958",
  "0708a1bf4333a020fa53540d399f15d3768a956f35a1e6fd7c59d62432eb6f35",
  "c9d51c9307e5a18ff7de470b45df709a76e30cfcd471da3644010cef03d7ad45",
]);

if (process.argv.includes("--full")) {
  // Desktop run through the next prompt. Hash each active tensor separately
  // and each parked task's concatenated private tensors in ascending ID order.
  advance(18_761_602 - 250000);
  assert.ok(host.atPrompt());
  assert.equal(Buffer.concat(output).toString(), command + "\r\n55\r\nneural-linux# ");
  assert.equal(imports, 90);
  assert.equal(host.active, 16187392);
  assert.equal(host.monotonic, 509000n);
  assert.equal(host.random, 2810352161);
  assert.equal(sha(hashes().join("")),
    "bf588043fe7521d0d73ba9dbb1b812db10027bd80f9fdbeb6ae5419433b91bf0");
  assert.equal(vm.parked.size, 19);
  const parked = [...vm.parked.keys()].sort((a, b) => a - b).map(id => {
    vm.restore(vm.parked.get(id));
    return id + " " + sha(vm.task) + "\n";
  });
  assert.equal(sha(parked.join("")),
    "5e07fade6a36685fccbdc3c466f5055a24c3edffe4f477b1d770196bcdf7ee89");
  console.log("Python command matched desktop execution through all 18,761,602 transitions");
}
vm.reset();
assert.deepEqual(hashes(), initial);
assert.equal(vm.parked.size, 19);
console.log("Six tensors match native FP64 after 302 and 250,000 transitions, reset verified");
