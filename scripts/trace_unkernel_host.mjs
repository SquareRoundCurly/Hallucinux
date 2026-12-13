#!/usr/bin/env node
// Conventional oracle only. Guest instructions remain in the pinned Wasm kernel.
import { createHash } from "node:crypto";
import { readFileSync, readlinkSync, writeFileSync, mkdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
const option = (name, fallback) => {
  const index = args.indexOf(name);
  return index < 0 ? fallback : args[index + 1];
};
const build = resolve(root, option("--build-root", "artifacts/unkernel/minimal-build"));
const kernelPath = resolve(root, option("--kernel", `${build}/output/kernel/vmlinux32.wasm`));
const output = resolve(root, option("--output", "artifacts/unkernel/host-trace"));
const memoryMiB = Number(option("--memory-mib", "16"));
if (!Number.isInteger(memoryMiB) || memoryMiB < 1) throw new Error("invalid --memory-mib");
mkdirSync(output, { recursive: true });
const sha = (data) => createHash("sha256").update(data).digest("hex");
const target = JSON.parse(readFileSync(`${root}/examples/unkernel/minimal/verified-target.json`));
const bytes = readFileSync(kernelPath);
const expected = target.build.artifacts["output/kernel/vmlinux32.wasm"].sha256;
if (sha(bytes) !== expected) throw new Error("kernel differs from the verified minimal target");
function uleb(value) {
  const out = [];
  do { let byte = value & 127; value = Math.floor(value / 128); if (value) byte |= 128; out.push(byte); } while (value);
  return Buffer.from(out);
}
function lebAt(data, offset) {
  let value = 0, scale = 1, byte;
  do { byte = data[offset++]; value += (byte & 127) * scale; scale *= 128; } while (byte & 128);
  return [value, offset];
}
const debugNames = ["__neural_debug_stack_pointer", "__neural_debug_current"];
function debugExports(original) {
  const sections = [original.subarray(0, 8)];
  let position = 8, found = false, originalCode = null;
  while (position < original.length) {
    const start = position, id = original[position++];
    const [size, body] = lebAt(original, position);
    position = body + size;
    if (id === 10) originalCode = sha(original.subarray(body, position));
    if (id !== 7) { sections.push(original.subarray(start, position)); continue; }
    const [count, entries] = lebAt(original, body);
    const added = debugNames.map((name, index) => {
      const encoded = Buffer.from(name);
      return Buffer.concat([uleb(encoded.length), encoded, Buffer.from([3]), uleb(index)]);
    });
    const payload = Buffer.concat([uleb(count + 2), original.subarray(entries, position), ...added]);
    sections.push(Buffer.from([7]), uleb(payload.length), payload);
    found = true;
  }
  if (!found || !originalCode) throw new Error("expected export/code sections");
  return { bytes: Buffer.concat(sections), code_sha256: originalCode };
}
const instrumented = debugExports(bytes);
// Only export entries were added; every other original section is copied verbatim.
writeFileSync(`${output}/debug-exports.wasm`, instrumented.bytes);
const source = `${build}/unkernel`;
const sourceFiles = JSON.parse(readFileSync(`${root}/examples/unkernel/minimal/host-source-files.json`));
const sourceCommit = sourceFiles.commit;
if (sourceCommit !== target.build.unkernel_source) throw new Error("unexpected host runtime source");
for (const item of sourceFiles.files) {
  const content = item.mode === "120000" ? Buffer.from(readlinkSync(`${source}/${item.path}`))
    : readFileSync(`${source}/${item.path}`);
  const digest = createHash("sha1").update(`blob ${content.length}\0`).update(content).digest("hex");
  if (digest !== item.git_blob_sha1) throw new Error(`modified host runtime source: ${item.path}`);
}

// JSPI wrappers are opaque objects. Capture their original callbacks as the
// pinned host constructs them, then wrap those callbacks before re-wrapping.
const NativeSuspending = WebAssembly.Suspending;
const suspendingCallbacks = new WeakMap();
WebAssembly.Suspending = new Proxy(NativeSuspending, {
  construct(ctor, [callback]) {
    const value = Reflect.construct(ctor, [callback]);
    suspendingCallbacks.set(value, callback);
    return value;
  },
});
const { Kernel } = await import(pathToFileURL(`${source}/js/core/kernel.ts`).href);
const module = await WebAssembly.compile(instrumented.bytes);
const requested = WebAssembly.Module.imports(module);
const signatures = new Map(target.imports.filter((x) => x.kind === "function")
  .map((x) => [`${x.module}.${x.name}`, x]));
const events = [];
let sequence = 0;
let callId = 0;
let currentTask = "boot";
let firstConsole = null;
let initialMemory = null;
let initialGlobals = null;
let inputQueued = false;
let monoNs = 0n;
const epochNs = 1797033600000000000n; // Fixed external realtime epoch, not host wall time.
const clockQuantumNs = 1000n;
let randomState = 8008;
let consoleBytes = [];
let hostLogs = [];
const commands = [
  "uname -a", "mkdir -p /root/work", "echo WORKSPACE_PERSIST_OK > /root/work/state",
  "cat /root/work/state", "expr 19 + 23", '/bin/sh -c "echo CHILD_EXEC_OK"', "poweroff -f",
];
const input = Buffer.from(commands.join("\n") + "\n");
const encode = (value) => typeof value === "bigint" ? { i64: value.toString() } : value;
function append(event) {
  if (events.length >= 200000) throw new Error("trace event limit exceeded");
  events.push({ sequence: sequence++, ...event });
}
function range(k, address, length) {
  address = Number(address);
  length = Number(length);
  if (!Number.isSafeInteger(address) || !Number.isSafeInteger(length)
    || address < 0 || length < 0 || address + length > k.memory.buffer.byteLength)
    return { address, length, invalid: true };
  return { address, length, hex: Buffer.from(k.memory.buffer, address, length).toString("hex") };
}
function view(k) { return new DataView(k.memory.buffer); }
function globals(k) {
  return debugNames.map((name, index) => ({ index, name, value: encode(k.exports[name].value) }));
}
function iovecs(k, ptr, count) {
  const dv = view(k);
  const out = [];
  for (let i = 0; i < count; i++) out.push([dv.getUint32(ptr + i * 8, true), dv.getUint32(ptr + i * 8 + 4, true)]);
  return out;
}
function memoryIO(k, name, a, after, result) {
  const reads = [], writes = [];
  const read = (p, n) => reads.push(range(k, p, n));
  const write = (p, n) => writes.push(range(k, p, n));
  const ok = !after || result === 0;
  try {
    if (name === "clock_time_get") { if (ok) write(a[2], 8); }
    else if (name === "random_get") { if (ok) write(a[0], a[1]); }
    else if (name === "args_sizes_get") { if (ok) { write(a[0], 4); write(a[1], 4); } }
    else if (name === "args_get") {
      if (ok) { write(a[0], k.wasi.args.length * 4); write(a[1], k.wasi.args.reduce((n, s) => n + s.length, 0)); }
    } else if (name === "fd_read" || name === "fd_write") {
      if (!after) read(a[1], a[2] * 8);
      if (ok) write(a[3], 4);
      let remaining = after && ok ? view(k).getUint32(a[3], true) : Infinity;
      for (const [p, n] of iovecs(k, a[1], a[2])) {
        if (name === "fd_write" && !after) read(p, n);
        if (name === "fd_read" && ok) {
          const count = Math.min(n, remaining);
          write(p, count); remaining -= count;
        }
      }
    } else if (name === "fd_prestat_get") { if (ok) write(a[1], 8); }
    else if (name === "fd_filestat_get") { if (ok) write(a[1], 64); }
    else if (name === "path_open") {
      if (!after) read(a[2], a[3]);
      if (ok) write(a[8], 4);
    } else if (name === "poll_oneoff") {
      if (!after) read(a[0], a[2] * 48);
      if (ok) {
        write(a[3], 4);
        write(a[1], (after ? view(k).getUint32(a[3], true) : a[2]) * 32);
      }
    } else if (name === "wasm_dump_stacktrace") { write(a[0], a[1]); }
    else if (name === "wasm_snapshot_point" && !after) {
      if (a[1]) read(a[1], 64);
      if (a[2] && a[3]) read(a[2], Math.ceil(Number(a[3]) / 8));
    }
  } catch (error) {
    // Recording must not introduce a trap where the underlying ABI would
    // return an errno before dereferencing an invalid argument.
    return { reads, writes, observation_error: String(error) };
  }
  return { reads, writes };
}

class TracedKernel extends Kernel {
  imports() {
    const available = super.imports();
    const wasi = this.wasi;
    wasi.clockNs = (id) => (id === 0 ? epochNs : 0n) + monoNs;
    wasi.monotonicMs = () => Number(monoNs) / 1e6;
    // Deliver a requested timer deterministically when nothing else is ready.
    // This advances only the external clock; all guest timer handling remains
    // ordinary Linux/Wasm execution.
    const ready = wasi.ready.bind(wasi);
    wasi.ready = (subscriptions) => {
      let value = ready(subscriptions);
      if (!value.length) {
        const deadlines = subscriptions.filter((s) => s.tag === 0)
          .map((s) => s.deadline - (s.clock === 0 ? epochNs : 0n));
        if (deadlines.length) {
          const deadline = deadlines.reduce((a, b) => a < b ? a : b);
          if (deadline > monoNs) {
            monoNs = deadline;
            append({ kind: "external_clock_advance", monotonic_ns: monoNs.toString() });
          }
          value = ready(subscriptions);
        }
      }
      return value;
    };
    const imports = {};
    for (const entry of requested) {
      (imports[entry.module] ??= {});
      if (entry.kind === "memory") { imports[entry.module][entry.name] = this.memory; continue; }
      const signature = signatures.get(`${entry.module}.${entry.name}`);
      if (entry.kind !== "function" || !signature) throw new Error(`unexpected import ${entry.module}.${entry.name}`);
      const value = available[entry.module]?.[entry.name];
      const suspending = suspendingCallbacks.has(value);
      let callback = suspendingCallbacks.get(value) ?? value;
      if (typeof callback !== "function") throw new Error(`missing real host implementation: ${entry.name}`);
      if (entry.name === "clock_time_get") callback = (id, _precision, ptr) => {
        if (id > 3) return 28;
        monoNs += clockQuantumNs;
        view(this).setBigUint64(ptr, (id === 0 ? epochNs : 0n) + monoNs, true);
        return 0;
      };
      if (entry.name === "random_get") callback = (ptr, length) => {
        const out = new Uint8Array(this.memory.buffer, ptr, length);
        for (let i = 0; i < out.length; i++) {
          randomState ^= randomState << 13; randomState ^= randomState >>> 17;
          randomState ^= randomState << 5; randomState >>>= 0;
          out[i] = randomState & 255;
        }
        return 0;
      };
      const wrapped = (...a) => {
        const id = callId++;
        const task = entry.name === "wasm_switch_to" ? a[0].toString() : currentTask;
        const before = memoryIO(this, entry.name, a, false);
        const prefix = firstConsole === null;
        const preMemory = prefix ? Buffer.from(new Uint8Array(this.memory.buffer)) : null;
        append({ kind: "call", call_id: id, function_index: signature.function_index,
          module: entry.module, name: entry.name, task, arguments: a.map(encode),
          ...before, suspending_import: suspending,
          ...(prefix ? { ram_sha256: sha(Buffer.from(this.memory.buffer)), globals: globals(this) } : {}),
          ...(entry.name === "wasm_switch_to" ? { parked_tasks: [...this.resumers.keys()].map(String).sort() } : {}) });
        if (entry.name === "fd_write" && a[0] === 1 && firstConsole === null
          && before.reads.slice(1).some((r) => r.length > 0)) {
          firstConsole = { call_id: id, sequence: sequence - 1,
            bytes_hex: before.reads.slice(1).map((r) => r.hex ?? "").join("") };
        }
        if (entry.name === "wasm_switch_to") currentTask = a[1].toString();
        const returned = (result, async) => {
          if (async) currentTask = task;
          const io = memoryIO(this, entry.name, a, true, result);
          const postHash = prefix ? sha(Buffer.from(this.memory.buffer)) : null;
          if (prefix) {
            for (const patch of io.writes) {
              if (patch.invalid) throw new Error("invalid prefix host output range");
              Buffer.from(patch.hex, "hex").copy(preMemory, patch.address);
            }
            if (sha(preMemory) !== postHash) throw new Error("unrecorded host mutation in first-console prefix");
          }
          append({ kind: "return", call_id: id, task, result: encode(result), async,
            ...io,
            ...(prefix ? { ram_sha256: postHash, globals: globals(this),
              host_patches_explain_all_ram_changes: true } : {}) });
          return result;
        };
        const failed = (error, async) => {
          append({ kind: "reject", call_id: id, task, async,
            error: typeof error === "symbol" ? error.description : String(error) });
          throw error;
        };
        let result;
        try { result = callback(...a); } catch (error) { return failed(error, false); }
        if (result && typeof result.then === "function") {
          append({ kind: "suspend", call_id: id, task,
            parked_tasks: [...this.resumers.keys()].map(String).sort() });
          return result.then((value) => returned(value, true), (error) => failed(error, true));
        }
        return returned(result, false);
      };
      imports[entry.module][entry.name] = suspending ? new NativeSuspending(wrapped) : wrapped;
    }
    return imports;
  }
}

const k = new TracedKernel({ module, memoryMiB, memory64: false, cpus: 1,
  cmdline: "console=hvc0 rdinit=/init", initrd: null, jit: false,
  write: (data) => consoleBytes.push(Buffer.from(data)),
  log: (message) => hostLogs.push(message),
  onStage: (stage) => {
    if (stage !== "start") return;
    initialMemory = Buffer.from(k.memory.buffer);
    // Preserve this image before queuing input changes the IRQ word.
    initialMemory = Buffer.from(initialMemory);
    initialGlobals = globals(k);
    writeFileSync(`${output}/initial-memory.bin`, initialMemory);
    const original = k.retFromFork;
    k.retFromFork = (prev, next) => {
      currentTask = next.toString();
      append({ kind: "export_entry", name: "ret_from_fork", task: currentTask,
        arguments: [encode(prev), encode(next)] });
      return original(prev, next);
    };
    append({ kind: "external_input", bytes_hex: input.toString("hex"),
      irq_before: range(k, k.irqAddr, 4) });
    k.sendInput(new Uint8Array(input));
    events.at(-1).irq_after = range(k, k.irqAddr, 4);
    inputQueued = true;
    append({ kind: "export_entry", name: "_start", task: "boot", arguments: [] });
  },
});
const timeout = setTimeout(() => k.stop({ reason: "trace timeout" }), 15000);
let result;
try { result = await k.boot(); }
finally { clearTimeout(timeout); }
await new Promise(setImmediate); // Include STACK_DROPPED rejection events at shutdown.
WebAssembly.Suspending = NativeSuspending;
const stdout = Buffer.concat(consoleBytes);
writeFileSync(`${output}/stdout.log`, stdout);
writeFileSync(`${output}/host.log`, hostLogs.join("\n") + "\n");
writeFileSync(`${output}/final-memory.bin`, Buffer.from(k.memory.buffer));
const journal = events.map((event) => JSON.stringify(event)).join("\n") + "\n";
writeFileSync(`${output}/events.jsonl`, journal);
const lines = stdout.toString().split(/\r?\n/);
const passed = result.code === 0 && inputQueued && firstConsole !== null
  && ["NEURAL_LINUX_INIT", "WORKSPACE_PERSIST_OK", "42", "CHILD_EXEC_OK"].every((x) => lines.includes(x))
  && lines.some((x) => x.startsWith("Linux neural-linux "));
const observed = {};
for (const event of events) if (event.kind === "call") observed[event.name] = (observed[event.name] ?? 0) + 1;
// Independently account for the task continuation lifecycle from the journal.
// This validates host scheduling only; it does not simulate guest instructions.
function validateTaskLifecycle(journal) {
  const parked = new Map(), expectedReturns = new Map(), dropped = new Set();
  const newEntries = [], completed = new Set();
  let switches = 0, fresh = 0, dead = 0, resumed = 0, rejected = 0, maxParked = 0;
  const equal = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  const taskId = (value) => value.i64;
  for (const event of journal) {
    if (event.kind === "call" && event.name === "wasm_switch_to") {
      const [prevValue, nextValue, isNew, prevDead] = event.arguments;
      const prev = taskId(prevValue), next = taskId(nextValue);
      if (!equal([...parked.keys()].sort(), event.parked_tasks))
        throw new Error(`parked context mismatch at switch ${event.call_id}`);
      if (parked.has(prev)) throw new Error("running task already parked");
      if (prevDead) { dropped.add(event.call_id); dead++; }
      else parked.set(prev, event.call_id);
      if (isNew) {
        if (parked.has(next)) { dropped.add(parked.get(next)); parked.delete(next); }
        newEntries.push([prevValue, nextValue]); fresh++;
      } else {
        if (!parked.has(next)) throw new Error(`switch to missing task ${next}`);
        expectedReturns.set(parked.get(next), prevValue);
        parked.delete(next);
      }
      switches++;
      maxParked = Math.max(maxParked, parked.size);
    } else if (event.kind === "export_entry" && event.name === "ret_from_fork") {
      if (!equal(newEntries.shift(), event.arguments)) throw new Error("unexpected fresh task entry");
    } else if (event.kind === "call" && event.name === "proc_exit") {
      for (const id of parked.values()) dropped.add(id);
      parked.clear();
    } else if (event.kind === "return" && expectedReturns.has(event.call_id)) {
      if (!event.async || !equal(expectedReturns.get(event.call_id), event.result))
        throw new Error(`wrong task resume value for call ${event.call_id}`);
      expectedReturns.delete(event.call_id); completed.add(event.call_id); resumed++;
    } else if (event.kind === "reject" && dropped.has(event.call_id)) {
      if (event.error !== "unkernel stack dropped") throw new Error("wrong dropped context outcome");
      dropped.delete(event.call_id); completed.add(event.call_id); rejected++;
    }
  }
  if (newEntries.length || parked.size || expectedReturns.size || dropped.size || completed.size !== switches)
    throw new Error("unaccounted task continuation lifecycle");
  return { status: "passed", switches, fresh_entries: fresh, dead_previous_tasks: dead,
    resumed_calls: resumed, discarded_calls: rejected, maximum_parked_contexts: maxParked,
    rule: "Every resumed call returns the later switching task ID; dead and shutdown contexts never resume." };
}
const taskLifecycle = validateTaskLifecycle(events);
const report = {
  status: passed ? "passed" : "failed", execution: "conventional Node/V8 host-ABI oracle; no neural execution",
  kernel_sha256: expected, host_source_commit: sourceCommit, node: process.version,
  trace_script_sha256: sha(readFileSync(fileURLToPath(import.meta.url))),
  host_source_manifest_sha256: sha(readFileSync(`${root}/examples/unkernel/minimal/host-source-files.json`)),
  instrumentation: { kind: "two added mutable-global exports; all other sections unchanged",
    instrumented_sha256: sha(instrumented.bytes), code_section_sha256: instrumented.code_sha256,
    global_exports: debugNames },
  memory_mib: memoryMiB, external_initrd: null, input_hex: input.toString("hex"),
  providers: { realtime_epoch_ns: epochNs.toString(), clock_quantum_ns: clockQuantumNs.toString(),
    entropy: "xorshift32, seed 8008, low byte per step; deterministic test input, not secure entropy",
    idle_clock: "advance to earliest requested timer only when no other event is ready" },
  first_console: firstConsole, event_count: events.length, import_calls: callId, observed_imports: observed,
  task_lifecycle: taskLifecycle,
  unobserved_imports: [...signatures.values()].filter((x) => !observed[x.name]).map((x) => x.name),
  events_sha256: sha(journal), stdout_sha256: sha(stdout),
  initial_memory_sha256: sha(initialMemory), final_memory_sha256: sha(Buffer.from(k.memory.buffer)),
  result, initial_image_stage: "after engine data/start initialization, before external input and Linux _start",
};
writeFileSync(`${output}/report.json`, JSON.stringify(report, null, 2) + "\n");
if (firstConsole) {
  const prefixCalls = events.filter((event) => event.kind === "call" && event.call_id <= firstConsole.call_id);
  const byReturn = new Map(events.filter((event) => event.kind === "return").map((event) => [event.call_id, event]));
  const replay = {
    schema: "neural-vm.host-replay.v1", kernel_sha256: expected,
    trace_script_sha256: report.trace_script_sha256, host_source_commit: sourceCommit,
    instrumentation: report.instrumentation, memory_mib: memoryMiB,
    initialization: { module_start_function: target.start, module_start_already_executed_in_image: true,
      image: "initial-memory.bin", image_sha256: sha(initialMemory), mutable_globals: initialGlobals,
      stage: report.initial_image_stage, source_of_image: "independent conventional instantiation; comparison only" },
    external_initialization: { stdin_hex: input.toString("hex"),
      memory_writes: [events.find((event) => event.kind === "external_input").irq_after] },
    entry: { export: "_start", function_index: target.exports.find((item) => item.name === "_start").index,
      arguments: [] },
    calls: prefixCalls.map((call) => {
      const response = byReturn.get(call.call_id);
      if (!response || response.async) throw new Error("first-console prefix must return synchronously");
      return { call_id: call.call_id, function_index: call.function_index, module: call.module,
        name: call.name, signature: signatures.get(`${call.module}.${call.name}`).signature,
        arguments: call.arguments, request_reads: call.reads,
        pre_ram_sha256: call.ram_sha256, pre_globals: call.globals,
        result: response.result ?? null, external_memory_writes: response.writes,
        post_ram_sha256: response.ram_sha256, post_globals: response.globals,
        host_patches_explain_all_ram_changes: response.host_patches_explain_all_ram_changes };
    }),
    first_console: firstConsole,
    rule: "Execute guest instructions between calls. Apply only listed external memory writes and return values; never inject a later guest RAM image.",
  };
  writeFileSync(`${output}/first-console-replay.json`, JSON.stringify(replay, null, 2) + "\n");
}
console.log(JSON.stringify(report, null, 2));
if (!passed) process.exitCode = 1;
