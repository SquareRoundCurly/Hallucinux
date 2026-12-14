// Deterministic external providers for the Goal 014 idle shell. Its only
// preopen is an empty directory. Files such as /tmp live entirely in Linux.
import { HostMemory, acknowledged, importFrame, resumeImport, switchTask } from "./guest-abi.js";

const AGAIN = 6, BADF = 8, INVAL = 28, NOENT = 44, NOTDIR = 54, ROFS = 69;
const encoder = new TextEncoder();
const decoder = new TextDecoder("utf-8", { ignoreBOM: true });
export const PROMPT = "neural-linux# ";

function iovecs(memory, ptr, count) {
  const raw = new DataView(memory.read(ptr, count * 8).buffer);
  const rows = [];
  for (let start = 0; start < raw.byteLength; start += 8) {
    const address = raw.getUint32(start, true);
    const size = raw.getUint32(start + 4, true);
    memory.check(address, size);
    rows.push([address, size]);
  }
  return rows;
}

export class GuestHost {
  constructor(vm) {
    const host = vm.meta.host;
    if (host.stdin.__bytes_hex__ || host.stdout.__bytes_hex__ || host.queued_irqs ||
        host.pending_poll || host.exit_result || host.snapshot_request || host.snapshot_point ||
        host.stop_at_next_suspend || Object.keys(host.files).length || Object.keys(host.fds).length !== 4) {
      throw Error("Expected an idle Goal 014 console");
    }
    this.vm = vm;
    this.active = vm.meta.active_task;
    this.epoch = BigInt(host.epoch_ns);
    this.monotonic = BigInt(host.monotonic_ns);
    this.quantum = BigInt(host.quantum_ns);
    this.random = host.random_state;
    this.stderr = host.stderr;
    this.stdin = new Uint8Array();
    this.irq = false;
    this.exitCode = null;
  }

  atPrompt() {
    if (this.stdin.length || this.irq || this.exitCode !== null) return false;
    const frame = importFrame(this.vm);
    const [fd, ptr, count, written] = frame.args;
    if (frame.signature.name !== "fd_write" || fd !== 1 || count !== 1 ||
        !acknowledged(this.vm, frame)) return false;
    const memory = new HostMemory(this.vm);
    return memory.u32(ptr + 4) === PROMPT.length && memory.u32(written) === PROMPT.length &&
      decoder.decode(memory.read(memory.u32(ptr), PROMPT.length)) === PROMPT;
  }

  enqueue(command) {
    this.stdin = encoder.encode(command + "\n");
    this.irq = true;
  }

  // Like UnkernelRuntime.handle, deliver the console IRQ at the first import
  // boundary after input. The Linux driver itself decides when to read stdin.
  handle(stdout) {
    const vm = this.vm;
    const { signature, args } = importFrame(vm);
    const memory = new HostMemory(vm);
    if (this.irq) {
      const address = vm.meta.irq_address;
      memory.put32(address, memory.u32(address) | 2);
      this.irq = false;
    }
    if (signature.module === "unkernel" && signature.name === "wasm_switch_to") {
      this.active = switchTask(vm, this.active, args);
      return;
    }
    const result = this.dispatch(signature.name, args, memory, stdout);
    if (this.exitCode === null) resumeImport(vm, signature, result);
  }

  clock(id) {
    return (id === 0 ? this.epoch : 0n) + this.monotonic;
  }

  // poll_oneoff uses 48-byte subscriptions and 32-byte results. A timer may
  // advance the deterministic clock when no descriptor is ready.
  poll([ptr, out, count, written], memory) {
    if (!count) return INVAL;
    const raw = new DataView(memory.read(ptr, count * 48).buffer);
    const subscriptions = [];
    let earliest = null;
    for (let i = 0; i < raw.byteLength; i += 48) {
      const tag = raw.getUint8(i + 8);
      const id = raw.getUint32(i + 16, true);
      const item = { tag, user: raw.getBigUint64(i, true), error: 0, bytes: 0 };
      if (tag === 0) {
        const flags = raw.getUint16(i + 40, true);
        if (id > 3 || flags > 1) return INVAL;
        const timeout = raw.getBigUint64(i + 24, true);
        item.deadline = timeout + (flags ? (id === 0 ? -this.epoch : 0n) : this.monotonic);
        if (earliest === null || item.deadline < earliest) earliest = item.deadline;
      } else if (tag === 1 && id === 0) {
        if (!this.stdin.length) continue;
        item.bytes = this.stdin.length;
      } else if (tag > 2) {
        return INVAL;
      } else if (tag !== 2 || (id !== 1 && id !== 2)) {
        item.error = BADF;
      }
      subscriptions.push(item);
    }
    const ready = () => subscriptions.filter(item => item.tag || this.monotonic >= item.deadline);
    let events = ready();
    if (!events.length && earliest !== null && this.vm.meta.host.advance_timers) {
      if (earliest >= 1n << 64n) throw Error("Guest monotonic clock overflow");
      this.monotonic = earliest;
      events = ready();
    }
    if (!events.length) throw Error("Guest is waiting for additional input");
    const data = new DataView(new ArrayBuffer(events.length * 32));
    events.forEach((item, index) => {
      const offset = index * 32;
      data.setBigUint64(offset, item.user, true);
      data.setUint16(offset + 8, item.error, true);
      data.setUint8(offset + 10, item.tag);
      data.setBigUint64(offset + 16, BigInt(item.bytes), true);
    });
    memory.put32(written, events.length);
    memory.write(out, new Uint8Array(data.buffer));
    return 0;
  }

  dispatch(name, args, memory, stdout) {
    const [a, b, c, d] = args;
    const profile = this.vm.meta.host;
    switch (name) {
      case "args_sizes_get":
      case "args_get": {
        const argv = profile.argv.map(word => encoder.encode(word + "\0"));
        if (name === "args_sizes_get") {
          memory.put32(a, argv.length);
          memory.put32(b, argv.reduce((sum, item) => sum + item.length, 0));
        } else {
          let address = b;
          argv.forEach((item, i) => {
            memory.put32(a + 4 * i, address);
            memory.write(address, item);
            address += item.length;
          });
        }
        break;
      }
      case "clock_time_get": {
        if (a > 3) return INVAL;
        this.monotonic += this.quantum;
        if (this.monotonic >= 1n << 64n) throw Error("Guest monotonic clock overflow");
        const time = new DataView(new ArrayBuffer(8));
        time.setBigUint64(0, this.clock(a), true);
        memory.write(c, new Uint8Array(time.buffer));
        break;
      }
      case "random_get": {
        memory.check(a, b);
        const bytes = new Uint8Array(b);
        for (let i = 0; i < b; i++) {
          this.random ^= this.random << 13;
          this.random ^= this.random >>> 17;
          this.random ^= this.random << 5;
          bytes[i] = this.random;
        }
        memory.write(a, bytes);
        break;
      }
      case "fd_write": {
        if (a !== 1 && a !== 2) return BADF;
        let total = 0;
        for (const [ptr, size] of iovecs(memory, b, c)) {
          const bytes = memory.read(ptr, size);
          if (a === 1 && size) stdout.push(bytes);
          if (a === 2) this.stderr = (this.stderr + decoder.decode(bytes)).slice(-4096);
          total += size;
        }
        memory.put32(d, total);
        break;
      }
      case "fd_read": {
        if (a !== 0) return BADF;
        let total = 0;
        for (const [ptr, size] of iovecs(memory, b, c)) {
          const part = this.stdin.subarray(0, size);
          memory.write(ptr, part);
          total += part.length;
          this.stdin = this.stdin.subarray(part.length);
          if (part.length < size) break;
        }
        if (!total && c) return AGAIN;
        memory.put32(d, total);
        break;
      }
      case "fd_prestat_get":
        if (a !== 3) return BADF;
        memory.put32(b, 0);
        memory.put32(b + 4, 1);
        break;
      case "path_open":
        if (a > 3) return BADF;
        if (a !== 3) return NOTDIR;
        if (args[4] & 9) return ROFS;
        memory.check(c, d);
        return NOENT; // No externally mounted files in this image.
      case "fd_close":
        return BADF;
      case "fd_filestat_get": {
        if (a > 3) return BADF;
        const data = new Uint8Array(64);
        data[16] = a === 3 ? 3 : 2;
        data[24] = 1;
        memory.write(b, data);
        break;
      }
      case "poll_oneoff":
        return this.poll(args, memory);
      case "sched_yield":
        break;
      case "proc_exit":
        this.exitCode = a | 0;
        this.vm.parked.clear();
        if (this.exitCode === 253) throw Error("Guest panic: " + this.stderr.trim());
        break;
      case "wasm_driver_console_size":
        return profile.console_size;
      case "wasm_dump_stacktrace": {
        if (!b) throw Error("Empty diagnostic buffer");
        const text = profile.diagnostic_text ?? new Error().stack ?? "";
        const bytes = encoder.encode(text).subarray(0, Number(b - 1n));
        memory.write(Number(a), bytes);
        memory.write(Number(a) + bytes.length, Uint8Array.of(0));
        break;
      }
      case "wasm_snapshot_point":
        return -16; // No host-initiated capture transaction in this session.
      default:
        throw Error("Unsupported neural Linux import " + name);
    }
    return 0;
  }
}
