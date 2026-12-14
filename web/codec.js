// Goal 014's pinned Qwen tokenizer. Only supports its NFC + regex + byte BPE pipeline.
const system = "You are a helpful assistant. You have a persistent Linux workspace. " +
  "To use it reply with linux, a newline, and one command. Answer from the tool result. " +
  "For other questions answer directly. Read the current file before editing and verify changes by reading it again.";
const pattern = /'(?:s|t|re|ve|m|ll|d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/giu;
const encoder = new TextEncoder();
const decoder = new TextDecoder("utf-8", {ignoreBOM: true});
export const START = 151644, END = 151645, CONTEXT = 1024, OUTPUT = 48;

const bytes = [];
for (let i = 0, mapped = 256; i < 256; i++) {
  const literal = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174;
  bytes.push(String.fromCodePoint(literal ? i : mapped++));
}
const reverse = new Map(bytes.map((c, i) => [c, i]));

export class ChatCodec {
  constructor(tokenizerBytes) {
    const {model, added_tokens: special} = JSON.parse(decoder.decode(tokenizerBytes));
    if (model.type !== "BPE" || model.merges.length !== 151387 ||
        !special.some(t => t.id === END && t.content === "<|im_end|>")) {
      throw new Error("Unexpected Qwen vocabulary");
    }
    this.reserved = special.map(t => t.content);
    this.vocab = new Map(Object.entries(model.vocab));
    this.symbol = [];
    for (const [sym, id] of this.vocab) this.symbol[id] = sym;
    this.ranks = new Map(model.merges.map((pair, rank) => [pair, rank]));
    this.headers = new Map(["system", "user", "assistant", "tool"].map(
      role => [role, [START, ...this.tokens(role + "\n")]]));
    this.nl = this.tokens("\n");
    this.initial = [...this.headers.get("system"), ...this.tokens(system), END, ...this.nl];
  }

  tokens(text) {
    if (this.reserved.some(piece => text.includes(piece))) throw new Error("Reserved control token");
    if (text.length > 65536) throw new Error("Message too long for this model");
    const result = [];
    for (const [piece] of text.normalize("NFC").matchAll(pattern)) {
      let symbols = Array.from(encoder.encode(piece), b => bytes[b]);
      // Merge nonoverlapping occurrences of the best-ranked pair at each pass.
      while (symbols.length > 1) {
        let rank = Infinity, at = -1;
        for (let i = 1; i < symbols.length; i++) {
          const r = this.ranks.get(symbols[i-1] + " " + symbols[i]);
          if (r < rank) { rank = r; at = i; }
        }
        if (at < 0) break;
        const left = symbols[at-1], right = symbols[at], next = [];
        for (let i = 0; i < symbols.length; i++) {
          if (symbols[i] === left && symbols[i+1] === right) {
            next.push(left + right);
            i++;
          } else next.push(symbols[i]);
        }
        symbols = next;
      }
      for (const sym of symbols) {
        const id = this.vocab.get(sym);
        if (id === undefined) throw new Error("Unknown token");
        result.push(id);
      }
    }
    return result;
  }

  history(chat) {
    const ids = [...this.initial];
    for (const [role, text] of chat) {
      ids.push(...this.headers.get(role));
      for (const token of this.tokens(text)) ids.push(token);
      ids.push(END, ...this.nl);
    }
    return ids;
  }

  prompt(chat) {
    const ids = this.history(chat);
    ids.push(...this.headers.get("assistant"));
    if (ids.length > CONTEXT) throw new Error("Context full. Clear chat to keep using Linux.");
    return ids;
  }

  render(ids) {
    const decoded = [];
    for (const id of ids) {
      if (!this.symbol[id]) throw new Error("Unexpected special token in generated text");
      for (const c of this.symbol[id]) decoded.push(reverse.get(c));
    }
    return decoder.decode(Uint8Array.from(decoded));
  }
}
