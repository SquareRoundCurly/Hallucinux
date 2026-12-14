// Integration test using the real frozen CPU, exported snapshot and BusyBox.
// Run from the repository root with node browser/test-guest.mjs [asset-directory].
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { gunzipSync } from "node:zlib";
import { createGuest } from "../web/guest.js";

const root = process.argv[2] ?? "web/assets";
const guest = await createGuest({
  "vm.wasm": await readFile(join(root, "vm.wasm")),
  "vm.bin.gz": gunzipSync(await readFile(join(root, root === "web/assets" ? "vm.bin" : "vm.bin.gz"))),
});
assert.ok(guest.tensorBytes > 0);
await assert.rejects(guest.run("echo a\necho b"), /printable/);
await assert.rejects(guest.run("echo neural-linux# "), /prompt/);
await assert.rejects(guest.run("echo partial", { maxSteps: 1 }), /step limit/);
await assert.rejects(guest.run("echo stale"), /Reset/);
guest.reset();

// Exact console results, transition and import counts from the Goal 014
// desktop run of scripts/verify_guest_micropython.py, in order.
for (const [command, text, steps, hostCalls] of [
  ["readlink /bin/python", "micropython", 10_742_420, 74],
  ["micropython -c 'print(6*7)'", "42", 15_608_276, 80],
  ["python -c 'print(sum(i*i for i in range(1,100+1)))'", "338350", 24_835_910, 118],
  ["echo 'print(91*73)' > /tmp/test.py", "", 5_829_336, 67],
  ["python /tmp/test.py", "6643", 12_944_616, 125],
]) {
  let progress = 0;
  const result = await guest.run(command, {
    maxSteps: steps,
    onProgress(n) {
      assert.ok(n > progress && n <= steps);
      progress = n;
    },
  });
  console.log(command, result);
  assert.equal(result.status, "console");
  assert.equal(result.text, text);
  assert.equal(result.steps, steps);
  assert.equal(result.hostCalls, hostCalls);
  assert.equal(progress, steps);
}

// Reset must also restore the initial task set, entropy and clock.
guest.reset();
const reboot = await guest.run("reboot -f", { maxSteps: 6_600_804 });
console.log("reboot -f", reboot);
assert.equal(reboot.status, "terminate");
assert.equal(reboot.exitCode, 2);
assert.equal(reboot.text, "[    0.000505] reboot: Restarting system");
assert.equal(reboot.hostCalls, 54);
assert.equal(reboot.steps, 6_600_804);
await assert.rejects(guest.run("echo late"), /Reset/);
guest.reset();
