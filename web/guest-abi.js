// The only decoded values are ABI buffers, import frames and response words.
// Guest instructions, shared globals and the Linux scheduler stay in the VM.
const WORD = 66;
const KINDS = ["i32", "i64", "f32", "f64"];

function readWord(tensor, row, kind) {
  const start = row * WORD;
  for (let i = start; i < start + WORD; i++) {
    if (tensor[i] !== 0 && tensor[i] !== 1) throw Error("Nonbinary neural word at import");
  }
  if (KINDS[tensor[start + 64] + 2 * tensor[start + 65]] !== kind) {
    throw Error("Import argument differs from its declared type");
  }
  let value = 0n;
  for (let i = 63; i >= 0; i--) value = value * 2n + BigInt(tensor[start + i]);
  if (kind === "i64") return value;
  if (kind !== "i32" || value > 0xffffffffn) throw Error("Invalid i32 import word");
  return Number(value);
}

function writeWord(tensor, row, kind, value) {
  const tag = KINDS.indexOf(kind);
  if (tag < 0) throw Error("Unknown neural word type");
  let bits = BigInt.asUintN(tag & 1 ? 64 : 32, BigInt(value));
  const start = row * WORD;
  for (let i = 0; i < 64; i++, bits >>= 1n) tensor[start + i] = Number(bits & 1n);
  tensor[start + 64] = tag & 1;
  tensor[start + 65] = tag >> 1;
}

// HostMemory from kernel_unkernel_host.py, four little-endian bytes per FP64
// cell. Never expose a raw Wasm heap address to a guest import.
export class HostMemory {
  constructor(vm) {
    this.ram = vm.ram;
    const { rows, columns } = vm.meta.layout;
    this.size = this.ram[rows * columns] * 65536;
    this.check(0, 0);
    if (this.size > rows * columns * 4) throw Error("Invalid guest page count");
  }

  check(address, length) {
    if (!(Number.isSafeInteger(address) && Number.isSafeInteger(length) &&
          address >= 0 && length >= 0 && address + length <= this.size)) {
      throw RangeError("Import buffer outside guest memory");
    }
  }

  read(address, length) {
    this.check(address, length);
    const bytes = new Uint8Array(length);
    for (let i = 0; i < length; i++, address++) {
      bytes[i] = this.ram[address >>> 2] >>> ((address & 3) * 8);
    }
    return bytes;
  }

  write(address, bytes) {
    this.check(address, bytes.length);
    for (const byte of bytes) {
      const shift = (address & 3) * 8;
      const index = address++ >>> 2;
      this.ram[index] = ((this.ram[index] & ~(255 << shift)) | (byte << shift)) >>> 0;
    }
  }

  u32(address) {
    return new DataView(this.read(address, 4).buffer).getUint32(0, true);
  }

  put32(address, value) {
    const view = new DataView(new ArrayBuffer(4));
    view.setUint32(0, value, true);
    this.write(address, new Uint8Array(view.buffer));
  }
}

export function importFrame(vm) {
  const { layout, imports } = vm.meta;
  const depth = vm.control[2];
  if (!Number.isInteger(depth) || depth < 1 || depth > layout.depth) {
    throw Error("Invalid import frame depth");
  }
  const frame = (depth - 1) * layout.frame_width;
  const signature = imports[vm.frames[frame] - 1];
  if (!signature) throw Error("Suspended function is not a host import");
  const first = (depth - 1) * layout.max_locals;
  const args = signature.parameters.map((kind, i) => readWord(vm.locals, first + i, kind));
  return { signature, args, base: vm.frames[frame + 2] };
}

export function acknowledged(vm, { signature, base }) {
  const [pc, sp, , status] = vm.control;
  return status === 0 && pc === signature.entry + 1 && sp === base + 1 &&
    readWord(vm.stack, sp - 1, "i32") === 0;
}

// HostReturn.forward from kernel_host.py. Evaluate the exported sparse
// affine/ReLU residual layers and apply their one-hot stack write.
function accumulate(matrix, input, output) {
  for (const [row, column, weight] of matrix) output[row] += weight * input[column];
}

export function resumeImport(vm, signature, result) {
  const { width, layers, readout, positions } = vm.meta.returns;
  const residual = new Float64Array(width);
  residual.set(vm.control);
  residual[vm.control.length] = signature.results.length;
  for (const layer of layers) {
    const hidden = new Float64Array(layer.bias);
    accumulate(layer.incoming, residual, hidden);
    for (let i = 0; i < hidden.length; i++) hidden[i] = Math.max(0, hidden[i]);
    accumulate(layer.outgoing, hidden, residual);
  }
  const output = new Float64Array(vm.control.length + 2);
  accumulate(readout, residual, output);
  vm.control.set(output.subarray(0, vm.control.length));
  if (output.at(-2)) {
    const address = output.at(-1);
    for (let i = 0; i < positions.length; i++) {
      if (Math.max(0, 1 - Math.abs(address - positions[i]))) {
        writeWord(vm.stack, i, signature.results[0], result);
      }
    }
  }
}

// One private continuation per parked Linux task. The guest supplies the
// scheduling decision through wasm_switch_to. A new task enters ret_from_fork.
export function switchTask(vm, active, [prev, next, isNew, dead]) {
  const from = Number(prev), to = Number(next);
  if (from !== active || !Number.isSafeInteger(to) || !to || from === to ||
      vm.parked.has(from)) throw Error("Invalid guest task switch");
  if (!dead) vm.parked.set(from, vm.capture());
  const target = vm.parked.get(to);
  vm.parked.delete(to);
  if (vm.parked.size > vm.meta.capacity) throw Error("Guest task capacity exceeded");
  if (isNew) {
    const fork = vm.meta.ret_from_fork;
    vm.zeroTask();
    vm.control.set([fork.entry, 0, 1]);
    vm.frames[0] = fork.index + 1;
    const kinds = [...fork.parameters, ...fork.locals];
    kinds.forEach((kind, i) => writeWord(vm.locals, i, kind, [prev, next][i] ?? 0));
  } else {
    if (!target) throw Error("Missing parked guest task");
    vm.restore(target);
    const { signature, args } = importFrame(vm);
    if (vm.control[3] !== 5 || signature.name !== "wasm_switch_to" || args[0] !== next) {
      throw Error("Parked guest task differs from the requested continuation");
    }
    resumeImport(vm, signature, prev);
  }
  return to;
}
