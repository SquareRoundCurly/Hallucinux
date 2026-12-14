# Goal 015 — Hallucinux on GitHub Pages

**Complete · 2026-12-14 · published and verified**

Can someone open a link, talk to the Goal 014 model and watch it run
Python in its own Linux guest, with no installation or GPU?

Yes. [Try Hallucinux](https://squareroundcurly.github.io/Hallucinux/).
On the public site, Qwen chose Python to sum the squares of 1 through
100 and answered `338350`. The guest used exactly the same 27,771,635
transitions as the desktop trial. Clear kept a test file and Reboot
removed it. The [browser notes](../experiments/015-browser.md) and
[test record](../../examples/graft/goal-015.json) include the timings,
download sizes and limits of the Chromium tests.

## Acceptance criteria

1. Publish a project-relative static site from main with a small GitHub
   Actions workflow. Provide the sources, build recipe and model provenance.
   Deploy only the intended site files and test the public URL.
2. Keep the page in vanilla HTML, CSS and JavaScript. Show real, separate
   progress for the Wasm engine and model data. State the download size,
   make loading opt-in and allow retry. Run computation in a worker.
3. Preserve the trained 0.5B Qwen, tokenizer, router, adapter, FP64 neural
   CPU and MicroPython-enabled guest. Execute the frozen VM weights in
   browser Wasm. Keep prompts, guest state and inference on the device.
   No server inference, host shell, canned transcripts or kernel fallback.
4. Offer a plain terminal with chat, direct guest commands, trace, clear
   history and reboot. Label direct shell probes separately. Clear chat
   keeps files. Reboot restores the clean boot snapshot and clears history.
   Support cancelling long runs without reloading the page.
5. Show measured tensor memory, tokenizer-based context usage and CPU
   transitions. Distinguish download size, tensor buffers and browser memory.
   Report the limits of this desktop CPU experiment.
6. Verify real generation, a Python challenge, both interpreter names,
   persistent file reads, context clearing and an independent reboot.
   Compare the browser results with the native model and check failure
   handling, narrow screens and the deployed site.

## Initial feasibility

The original bundle is 1,220,917,977 bytes, plus a 147,202,157-byte
snapshot. [GitHub Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits)
limits a site to 1 GB. Fetch the pinned base from its upstream publisher
and verify the bytes locally. Export compact VM arrays and only the clean
snapshot. Keep the existing desktop artifacts separate.
