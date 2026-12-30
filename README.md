# BitsAndBytes

Random bits and bytes that I find interesting to document — technical notes
and source-level code traces.

📖 **These notes are also a website:** [zilutian.github.io/BitsAndBytes](https://zilutian.github.io/BitsAndBytes/) — Jekyll on GitHub Pages; the articles live in [`_posts/`](_posts/).

## Docs

| Doc | What it covers |
|---|---|
| [Firmware programming on RISC-V](_posts/2026-12-29-bare-metal-boot.md) | Build a timer-driven program from reset to main, then link, download and verify it. |
| [[NPU Programming - Part 1]: Interrupt deep dive](_posts/2026-12-29-interrupt-programming.md) | How a RISC-V core takes an interrupt: the CSRs hardware writes, the vector table and its slots, the entry wrapper that bridges to C, identify–dispatch–ack at the controller, and `mret` back. |
| [[NPU Programming - Part 2]: C runtime startup and early boot](_posts/2026-12-30-crt-startup.md) | Trace an anonymized BSP bring-up file: hand-walked constructor arrays, then clocks → console → interrupts → DMA → caches → payload, and why the order is not negotiable. |
| [Beyond Saturation: What a Passing INT8 Test Can Hide](_posts/2026-12-29-beyond-saturation.md) | Trace a rounding error through an INT8 clamp and work backwards to generate interior, boundary and overflow tests. |
| [[CUDA Simulator - Series 1/2] Memory lifetime and coherence in a CUDA simulator backend](_posts/2026-12-29-cuda-simulator-backend.md) | Part 1 traces a use-after-free across Python and C, and a stale copy that returned plausible wrong numbers, back to the reference-counted mirror mechanism that keeps the two copies coherent. |
| [[CUDA Simulator - Series 2/2] Speeding Up CUDA Simulation with Reusable Scratchpads and 2D Copies](_posts/2026-12-29-cuda-simulator-memory.md) | Part 2 traces allocation overhead and millions of small copies to their source, then measures the effect of each round of changes. |
| [From ecall to mret — Tracing a RISC-V Heap Request](_posts/2026-12-29-riscv-ecall.md) | Trace a bare-metal heap query through `ecall` and `mret`, including a register restore bug that successful growth can hide. |
| [Earley vs LALR(1), in pseudocode](_posts/2026-12-10-lark-earley-vs-lalr.md) | What Lark's *default* parser actually is (Earley — there is no "LARK" algorithm): chart-parser pseudocode (items, predict/scan/complete, SPPF, dynamic lexer) vs the table-driven LALR(1) machine (LR(0) automaton → core merging → lookahead propagation → shift/reduce loop), the ambiguous grammar that separates them, plus a Quartz field note: switching the CSP qconfig solver's JSON grammars from Earley to LALR(1) — ~35–40× per parse, byte-identical output, `resolve_qfo` median 5.2 s → 0.3 s, cw tuner run ~10.6 min → ~35 s. |
| [Tool calls in LLM](_posts/2026-11-22-how-llm-tool-calling-works.md) | Trace a weather query across two model requests: next-token logits, grammar masks, application dispatch, and which latency belongs to the tool. |
| [`conv2d` on GPU vs TPU, side by side](_posts/2026-11-01-cuda-vs-tpu-conv2d-comparison.md) | Same ATen funnel, two roads at the `convolution` dispatch: in-tree CUDA-key kernel calling closed cuDNN per op (no IR, per-shape algo cache) vs out-of-tree TorchTPU kernel deferring to StableHLO, compiled per graph by closed libtpu (192-bit key, 3-tier cache). 15 comparison axes (IR, compile unit, caching, layout, bias, backward, precision, determinism, closed stage, observability, …) + "same thing at different levels" observations. |
| [Optimizing a CPU- and I/O-Dominated Quantization Workload](_posts/2026-11-01-making-the-tuner-faster.md) | Follow a 53-second detector evaluation from a bit-width change to an accuracy verdict, then see how the full run fell from 135 minutes to 16 minutes. |
| [Fusing Q/DQ Kernels Cut Validation Time by 53% Without Changing Outputs](_posts/2026-11-01-qdq-fusion-and-codesign.md) | How I traced thousands of GPU launches to Q/DQ and cut 77.3 seconds from a tuning run while preserving the final model. |
