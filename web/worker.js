import {ChatCodec} from "./codec.js";
import {createGuest} from "./guest.js";
import {prepareQwen} from "./qwen.js";
import {localAsset, readManifest, upstream} from "./load.js";
import {Workspace} from "./workspace.js";

let workspace, busy = false;
const send = data => self.postMessage(data);

async function start(chat) {
  const files = await readManifest();
  const runtimes = [], tensors = [];
  if (!workspace) { runtimes.push("vm.wasm"); tensors.push("vm.bin.gz"); }
  if (chat && !workspace?.model) {
    runtimes.push("qwen.wasm");
    tensors.push("adapter.bin.gz", "tokenizer.json", "model.safetensors");
  }

  function progress(group, names) {
    const total = names.reduce((sum, name) => sum + files[name].size, 0);
    const loaded = {};
    let last = 0;
    send({type: "load", group, total, bytes: 0});
    return name => n => {
      loaded[name] = n;
      if (n !== files[name].size && performance.now() - last < 80) return;
      last = performance.now();
      send({type: "load", group, total, bytes: Object.values(loaded).reduce((a,b) => a+b, 0)});
    };
  }

  const runtime = progress("runtime", runtimes);
  const weights = progress("weights", tensors);
  const assets = {};
  for (const name of runtimes) assets[name] = await localAsset(files[name], runtime(name));
  if (!workspace) {
    const name = "vm.bin.gz";
    assets[name] = await localAsset(files[name], weights(name));
    workspace = new Workspace(await createGuest(assets), send);
    delete assets[name];
    send({type: "stats", ...workspace.stats()});
  }
  if (chat && !workspace.model) {
    const adapter = "adapter.bin.gz", vocab = "tokenizer.json", base = "model.safetensors";
    assets["adapter.bin"] = await localAsset(files[adapter], weights(adapter));
    const tokenizer = new Uint8Array(files[vocab].size);
    await upstream(files[vocab], tokenizer, weights(vocab));
    const codec = new ChatCodec(tokenizer);
    const {bytes, finish} = await prepareQwen(assets);
    await upstream(files[base], bytes, weights(base));
    workspace.model = finish();
    workspace.codec = codec;
  }
}

self.onmessage = async ({data}) => {
  if (busy) return;
  busy = true;
  try {
    switch (data.type) {
      case "start": await start(data.chat); break;
      case "reboot": workspace.reboot(); break;
      case "clear": workspace.clear(); break;
      case "shell": await workspace.shell(data.text); break;
      case "chat": await workspace.chat(data.text); break;
      default: throw new Error("Unknown request");
    }
    send({type: "done", action: data.type, ...workspace.stats()});
  } catch (error) {
    send({type: "error", action: data.type, message: error.message, ...workspace?.stats()});
  } finally { busy = false; }
};
