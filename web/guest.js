// One persistent, model-bound Goal 014 shell per worker. No guest instruction
// or shell syntax is interpreted here. Only a verified BusyBox prompt can
// make a session available for its next command.
import { loadVM } from "./vm.js";
import { GuestHost, PROMPT } from "./guest-host.js";

const CHUNK = 100_000;
const decoder = new TextDecoder("utf-8", { ignoreBOM: true });

// BusyBox redraws a full terminal row with CR CR LF. When the last
// character fills the row that marker also terminates the echoed line.
// Match only the echo, leaving any identical bytes in command output alone.
function wrappedEcho(command) {
  let echo = "", column = PROMPT.length;
  for (const char of command) {
    echo += char;
    if (++column === 80) {
      echo += "\r\r\n";
      column = 0;
    }
  }
  return column ? echo + "\r\n" : echo;
}

export function consoleResponse(parts, command, terminated = false) {
  const bytes = new Uint8Array(parts.reduce((n, part) => n + part.length, 0));
  let offset = 0;
  for (const part of parts) {
    bytes.set(part, offset);
    offset += part.length;
  }
  const output = decoder.decode(bytes).replace(/^\x1b\[6n/, "");
  let echo = command + "\r\n";
  if (!output.startsWith(echo)) echo = wrappedEcho(command);
  if (!output.startsWith(echo) || (!terminated && !output.endsWith(PROMPT))) {
    throw Error("Unrecognized neural Linux console framing");
  }
  return output.slice(echo.length, terminated ? undefined : -PROMPT.length)
    .replaceAll("\r\n", "\n").replace(/\n$/, "");
}

export async function createGuest(assets) {
  const vm = await loadVM(assets);
  let host = new GuestHost(vm);
  let busy = false;
  let ready = host.atPrompt();
  if (!ready) throw Error("Expected an idle neural Linux shell");

  return {
    get tensorBytes() { return vm.tensorBytes; },

    reset() {
      if (busy) throw Error("A guest command is still running");
      ready = false;
      vm.reset();
      host = new GuestHost(vm);
      ready = host.atPrompt();
      if (!ready) throw Error("Could not restore the idle shell");
    },

    async run(command, { maxSteps = 200_000_000, onProgress } = {}) {
      if (busy) throw Error("A guest command is still running");
      if (!ready) throw Error("Reset the guest before issuing another command");
      if (typeof command !== "string" || !command.trim() ||
          /[\p{C}\p{Z}]/u.test(command.replaceAll(" ", "")) || command.includes(PROMPT)) {
        throw Error("Expected one printable command without the reserved prompt");
      }
      if (!Number.isSafeInteger(maxSteps) || maxSteps < 1) throw RangeError("Invalid step budget");
      if (onProgress != null && typeof onProgress !== "function") {
        throw TypeError("Expected a progress callback");
      }
      const start = performance.now();
      const stdout = [];
      let steps = 0, hostCalls = 0, reported = 0;
      busy = true;
      ready = false;
      try {
        host.enqueue(command);
        while (steps < maxSteps) {
          const budget = Math.min(maxSteps - steps, CHUNK);
          const executed = vm.run(budget);
          if (!Number.isInteger(executed) || executed <= 0 || executed > budget) {
            throw Error("Neural CPU violated the transition budget");
          }
          steps += executed;
          if (steps - reported >= CHUNK) {
            onProgress?.(steps);
            reported = steps;
          }
          const [pc, , , status, error] = vm.control;
          if (status === 0) continue;
          if (status !== 5) {
            throw Error(`Neural CPU stopped at PC ${pc} (status ${status}, error ${error})`);
          }
          // Service a request even on the last allowed transition. Resuming
          // its host frame consumes no guest instruction.
          const before = stdout.length;
          host.handle(stdout);
          hostCalls++;
          const terminated = host.exitCode !== null;
          if (!terminated && (stdout.length === before || !host.atPrompt())) continue;
          const text = consoleResponse(stdout, command, terminated);
          if (steps !== reported) onProgress?.(steps);
          ready = !terminated;
          return {
            text, steps, seconds: (performance.now() - start) / 1000, hostCalls,
            status: terminated ? "terminate" : "console", exitCode: host.exitCode,
          };
        }
        throw Error(`Guest step limit reached after ${steps} transitions`);
      } finally {
        busy = false;
      }
    },
  };
}
