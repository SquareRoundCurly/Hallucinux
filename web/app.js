import {readManifest} from "./load.js";

const $ = id => document.getElementById(id);
const input = $("input"), output = $("output");
const number = n => n.toLocaleString("en-US");
const size = n => n >= 1e9 ? (n / 1e9).toFixed(2) + " GB" :
  n >= 1e6 ? (n / 1e6).toFixed(1) + " MB" : Math.ceil(n / 1000) + " KB";
let mode = "chat", busy = false, guest = false, chat = false, halted = false;
let trace = false, files, worker, bootFailed = false;
const history = {chat: [], shell: []};
let cursor, draft = "", active = null;
const samples = {
  chat: [
    ["Sum of squares", "What is the sum of the squares of all integers from 1 to 100?"],
    ["Save a number", "Save 317 in /tmp/cedar"],
    ["Square the file", "Use Python to read /tmp/cedar and square the number."],
  ],
  shell: [["System", "uname -a"], ["Try Python", "python -c 'print(6*7)'"], ["List files", "ls /tmp"]],
};

function status(label, state) {
  $("state").textContent = label;
  $("state").dataset.state = state;
}
function metric(data) {
  if ("steps" in data) $("transitions").textContent = number(data.steps);
  if ("context" in data) $("context").textContent = number(data.context) + " / 1,024";
  if ("tensorBytes" in data) $("memory").textContent = data.tensorBytes
    ? number(Math.round(data.tensorBytes / 1048576)) + " MiB" : "—";
  if ("shellLoaded" in data) guest = data.shellLoaded;
  if ("chatLoaded" in data) chat = data.chatLoaded;
  if ("halted" in data) halted = data.halted;
}
function line(type, value, prefix = "") {
  const row = document.createElement("div");
  row.className = "line " + type;
  if (prefix) {
    const tag = document.createElement("span");
    tag.textContent = prefix + " ";
    row.append(tag);
  }
  row.append(document.createTextNode(value));
  output.append(row);
  output.scrollTop = output.scrollHeight;
}
function progress(id, bytes, total) {
  $(id).max = Math.max(total, 1);
  $(id).value = bytes;
  $(id + "Text").textContent = (bytes ? size(bytes) : "0") + " / " + size(total);
}
function available() { return mode === "chat" ? chat : guest; }
function choose(next) {
  if (busy) return;
  mode = next;
  cursor = history[mode].length;
  input.value = draft = "";
  $("warning").hidden = true;
  bootFailed = false;
  render();
  if (available() && !halted) input.focus();
}
function render() {
  const isChat = mode === "chat", ready = available();
  const blocked = busy || halted || !ready;
  for (const id of ["chat", "shell"]) {
    $(id).setAttribute("aria-pressed", String(mode === id));
    $(id).disabled = busy;
  }
  $("clear").disabled = busy || !guest;
  $("reboot").disabled = busy || !guest;
  $("trace").disabled = !isChat;
  $("trace").setAttribute("aria-checked", String(trace));
  output.classList.toggle("hide-trace", !trace);
  $("loader").hidden = ready;
  output.hidden = !ready;
  $("prompt").textContent = isChat ? "you ›" : "linux $";
  input.disabled = blocked;
  input.placeholder = halted ? "Reboot Linux to continue" : busy ? "Working…" :
    !ready ? (isChat ? "Load the model to chat" : "Boot Linux to start") :
    (isChat ? "Ask Qwen a question…" : "Enter a Linux command…");
  $("send").disabled = blocked || !input.value.trim();
  $("stop").hidden = !busy || !ready;
  $("send").hidden = !$("stop").hidden;
  $("examples").hidden = blocked || output.childElementCount > 1;
  $("examples").replaceChildren();
  for (const [label, value] of samples[mode]) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = label;
    btn.title = value;
    btn.onclick = () => { input.value = value; $("send").disabled = false; input.focus(); };
    $("examples").append(btn);
  }
  if (!ready) {
    $("heading").firstChild.textContent = isChat ? "Linux inside a language model" : "Neural Linux shell";
    $("description").textContent = isChat ?
      "Run Qwen and its own Linux guest in this tab. The first download is about 1 GB." :
      "Run commands directly on the neural CPU. Start a clean Linux guest with MicroPython, without loading Qwen.";
    $("weightLabel").textContent = isChat ? "Model weights" : "VM weights";
    $("load").disabled = busy || !files;
    $("load").querySelector("span").textContent = busy ? "Loading…" : bootFailed ? "Retry" :
      isChat ? "Load model" : "Boot Linux";
    $("alternate").textContent = busy ? "Cancel" : !isChat ? "Back to chat" :
      guest ? "Back to Linux" : "Linux only · 11 MB";
    if (!busy && files) {
      const n = name => files[name].size;
      progress("runtime", 0, (guest ? 0 : n("vm.wasm")) + (isChat ? n("qwen.wasm") : 0));
      progress("weights", 0, (guest ? 0 : n("vm.bin.gz")) +
        (isChat ? n("adapter.bin.gz") + n("tokenizer.json") + n("model.safetensors") : 0));
    }
  }
  if (!busy) status(halted ? "Stopped" : bootFailed ? "Load failed" : ready ? "Ready" : "Idle",
    halted || bootFailed ? "error" : ready ? "ready" : "idle");
}
function resetScreen() {
  output.replaceChildren();
  history.chat.length = history.shell.length = cursor = 0;
  input.value = draft = "";
}
function error(message) {
  const action = active;
  busy = false;
  active = null;
  if (action === "start" || !available()) {
    bootFailed = true;
    $("warning").textContent = message;
    $("warning").hidden = false;
  } else {
    line("error", message + (halted ? " Reboot to restore the initial shell." : ""));
  }
  render();
}
function events({data}) {
  metric(data);
  switch (data.type) {
    case "stats": break;
    case "load": progress(data.group, data.bytes, data.total); break;
    case "decode": status("Thinking", "busy"); break;
    case "command":
      if (data.viaModel) line("trace", data.command, "linux $");
      status("Running Linux", "busy");
      break;
    case "console": {
      const r = data.result;
      if (r.text) line(data.viaModel ? "trace" : "console", r.text);
      line(data.viaModel ? "trace" : "notice", r.seconds.toFixed(1) + " s · " +
        number(r.steps) + " transitions");
      break;
    }
    case "answer": line("answer", data.text, "qwen ›"); break;
    case "error": error(data.message); break;
    case "done":
      busy = false;
      active = null;
      if (data.action === "clear" || data.action === "reboot") resetScreen();
      if (data.action === "clear") line("notice", "Chat cleared. Linux files preserved.");
      if (data.action === "reboot") line("notice", "Clean Linux snapshot restored. Chat and guest files reset.");
      if (data.action === "start") line("notice", mode === "chat" ?
        "Qwen is ready. Linux commands can take a minute. Enable Trace to see them." :
        "Linux is ready. Files live in this tab until you reboot or reload.");
      render();
      input.focus();
      break;
  }
}
function dispatch(data) {
  if (busy) return;
  if (!worker) {
    worker = new Worker("./worker.js", {type: "module"});
    worker.onmessage = events;
    worker.onerror = event => {
      worker.terminate();
      worker = null;
      resetScreen();
      metric({steps: 0, context: 0, tensorBytes: 0, chatLoaded: false, shellLoaded: false, halted: false});
      error(event.message || "The worker stopped. Check browser support and available memory.");
    };
  }
  busy = true;
  active = data.type;
  $("warning").hidden = true;
  bootFailed = false;
  render();
  status(data.type === "start" ? "Loading" : "Working", "busy");
  worker.postMessage(data);
}
function interrupt(restart) {
  if (guest && !confirm("Stop and discard this tab’s Linux files and chat?")) return;
  worker?.terminate();
  worker = null;
  busy = false;
  active = null;
  resetScreen();
  metric({steps: 0, context: 0, tensorBytes: 0, chatLoaded: false, shellLoaded: false, halted: false});
  render();
  if (restart) dispatch({type: "start", chat: mode === "chat"});
}
$("load").onclick = () => dispatch({type: "start", chat: mode === "chat"});
$("alternate").onclick = () => {
  if (busy) interrupt(false);
  else if (mode === "chat" && !guest) { choose("shell"); dispatch({type: "start", chat: false}); }
  else choose(mode === "chat" ? "shell" : "chat");
};
$("stop").onclick = () => interrupt(true);
$("shell").onclick = () => choose("shell");
$("chat").onclick = () => choose("chat");
$("clear").onclick = () => dispatch({type: "clear"});
$("trace").onclick = () => {
  trace = !trace;
  $("trace").setAttribute("aria-checked", String(trace));
  output.classList.toggle("hide-trace", !trace);
  output.scrollTop = output.scrollHeight;
};
$("reboot").onclick = () => {
  if (confirm("Reboot Linux from the clean snapshot? This discards guest files and chat.")) {
    dispatch({type: "reboot"});
  }
};
input.oninput = () => { $("send").disabled = !input.value.trim(); };
input.onkeydown = e => {
  if (e.key !== "ArrowUp" && e.key !== "ArrowDown") return;
  const list = history[mode];
  if (!list.length) return;
  e.preventDefault();
  if (cursor === list.length) draft = input.value;
  cursor = Math.max(0, Math.min(list.length, cursor + (e.key === "ArrowUp" ? -1 : 1)));
  input.value = list[cursor] ?? draft;
  input.oninput();
  input.setSelectionRange(input.value.length, input.value.length);
};
$("inputForm").onsubmit = event => {
  event.preventDefault();
  if (busy || !input.value.trim() || halted || !available()) return;
  const text = input.value;
  if (text === "/clear") { $("clear").click(); return; }
  const list = history[mode];
  list.push(text);
  cursor = list.length;
  input.value = draft = "";
  line("user", text, $("prompt").textContent);
  dispatch({type: mode, text});
};

render();
try {
  if (!window.isSecureContext || !window.Worker || !window.DecompressionStream || !window.WebAssembly) {
    throw new Error("Use a recent browser with WebAssembly over HTTPS or localhost.");
  }
  files = await readManifest();
  render();
} catch (e) {
  $("alternate").disabled = true;
  $("warning").textContent = e.message + " Reload this page to retry.";
  $("warning").hidden = false;
}
