// Fast framing checks. No tensor downloads or guest execution required.
import assert from "node:assert/strict";
import test from "node:test";
import { consoleResponse } from "../web/guest.js";

const prompt = "neural-linux# ";
const first = "echo " + "0123456789".repeat(6) + "0"; // 66 chars after a 14-column prompt
const wrap = "\r\r\n";

function read(command, bytes, terminated) {
  // The host can receive echo, cursor queries and soft wraps across writes.
  const parts = Array.from(new TextEncoder().encode(bytes), byte => Uint8Array.of(byte));
  return consoleResponse(parts, command, terminated);
}

test("a full first row ends the echo, preserving output bytes", () => {
  assert.equal(read(first, first + wrap + "ok\r\r\nnext\r\n" + prompt), "ok\r\nnext");
  assert.equal(read(first, first + wrap + prompt), "");
});

test("a wrapped command can span several rows and a cursor query", () => {
  const tail = "a".repeat(14);
  assert.equal(read(first + tail, "\x1b[6n" + first + wrap + tail + "\r\n42\r\n" + prompt), "42");
  const second = "x".repeat(80);
  assert.equal(read(first + second, first + wrap + second + wrap + "42\r\n" + prompt), "42");
  assert.equal(read(first + second + tail,
    first + wrap + second + wrap + tail + "\r\n42\r\n" + prompt), "42");
});

test("ordinary echoes and shutdown still require an exact command", () => {
  assert.equal(read("pwd", "pwd\r\n/\r\n" + prompt), "/");
  assert.equal(read("reboot -f", "reboot -f\r\nRestarting\r\n", true), "Restarting");
  assert.throws(() => read("pwd", "p" + wrap + "wd\r\n" + prompt), /framing/);
  assert.throws(() => read(first + "a", first + wrap + "b\r\n" + prompt), /framing/);
  assert.throws(() => read(first, first + wrap + "missing prompt"), /framing/);
});
