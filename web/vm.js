// Fixed FP64 tensor runner. The caller verifies both assets before installation.
// All Linux I/O goes through suspended requests to the separate host bridge.
const unsupported = () => { throw Error("Unexpected reactor I/O"); };

function scatter(target, pairs) {
  target.fill(0);
  for (let i = 0; i < pairs.length; i += 2) target[pairs[i]] = pairs[i + 1];
}

class TensorVM {
  constructor(native, bytes) {
    const header = new DataView(bytes.buffer, bytes.byteOffset, bytes.length);
    if (header.getUint32(0) !== 0x48564d31) throw Error("Unknown tensor image format");
    const start = 8 + header.getUint32(4, true);
    const meta = JSON.parse(new TextDecoder().decode(bytes.subarray(8, start)));
    const { depth, stack, max_locals, globals, rows, columns, word_width, frame_width } = meta.layout;
    this.shape = {
      control: 14,
      stack: stack * word_width,
      frames: depth * frame_width,
      locals: depth * max_locals * word_width,
      globals: globals * word_width,
      ram: (rows + 1) * columns,
    };
    const cells = Object.values(this.shape).reduce((a, b) => a + b);
    const end = start + meta.plan_bytes;
    if (end + this.shape.ram * 4 !== bytes.length) throw Error("Invalid tensor image size");
    // Slice only the u32 reset image so the uncompressed plan can be collected.
    this.bootRam = new Uint32Array(bytes.buffer.slice(bytes.byteOffset + end,
                                                      bytes.byteOffset + bytes.length));
    this.boot = meta;
    this.native = native;
    native._initialize();
    const pointer = native.reserve(meta.plan_bytes, cells);
    if (!pointer) throw Error("Failed to allocate frozen weights");
    new Uint8Array(native.memory.buffer, pointer, meta.plan_bytes).set(bytes.subarray(start, end));
    this.pointer = native.prepare();
    if (!this.pointer) throw Error("Invalid frozen tensor plan");
    this.tensorBytes = meta.plan_bytes + cells * 8;
    this.refresh();
    this.reset();
  }

  refresh() {
    const buffer = this.native.memory.buffer;
    if (this.control?.buffer === buffer) return;
    let offset = this.pointer;
    for (const [name, size] of Object.entries(this.shape)) {
      this[name] = new Float64Array(buffer, offset, size);
      if (name === "globals") {
        this.task = new Float64Array(buffer, this.pointer, (offset - this.pointer) / 8);
      }
      offset += size * 8;
    }
  }

  // Park only the private tensors. Shared RAM and globals survive task switches.
  capture() {
    const pairs = [];
    const task = this.task;
    for (let i = 0; i < task.length; i++) {
      if (!Object.is(task[i], 0)) pairs.push(i, task[i]);
    }
    return pairs;
  }

  restore(state) { scatter(this.task, state); }
  zeroTask() { this.task.fill(0); }

  reset() {
    this.meta = structuredClone(this.boot);
    this.parked = new Map(Object.entries(this.meta.parked).map(([id, t]) => [Number(id), t.state]));
    this.restore(this.meta.state);
    scatter(this.globals, this.meta.globals);
    this.ram.set(this.bootRam);
  }

  run(budget) {
    if (!Number.isSafeInteger(budget) || budget <= 0) throw RangeError("Invalid tensor budget");
    const steps = this.native.run(Math.min(budget, 1000000));
    this.refresh(); // scratch/cache allocations may grow linear memory
    if (steps < 0) throw Error("Fused tensor execution failed");
    return steps;
  }
}

export async function loadVM(assets) {
  const { instance } = await WebAssembly.instantiate(assets["vm.wasm"], {
    wasi_snapshot_preview1: { fd_close: unsupported, fd_seek: unsupported, fd_write: unsupported },
  });
  return new TensorVM(instance.exports, assets["vm.bin.gz"]);
}
