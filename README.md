# BitsAndBytes

Random bits and bytes that I find interesting to document — technical notes
and source-level code traces.

📖 **These notes are also a website:** [zilutian.github.io/BitsAndBytes](https://zilutian.github.io/BitsAndBytes/) — Jekyll on GitHub Pages; the articles live in [`_posts/`](_posts/).

## Docs

| Doc | What it covers |
|---|---|
| [From ecall to mret — Tracing a RISC-V Heap Request](_posts/2026-12-29-riscv-ecall.md) | Trace a bare-metal heap query through `ecall` and `mret`, including a register restore bug that successful growth can hide. |
| [Earley vs LALR(1), in pseudocode](_posts/2026-12-10-lark-earley-vs-lalr.md) | What Lark's *default* parser actually is (Earley — there is no "LARK" algorithm): chart-parser pseudocode (items, predict/scan/complete, SPPF, dynamic lexer) vs the table-driven LALR(1) machine (LR(0) automaton → core merging → lookahead propagation → shift/reduce loop), the ambiguous grammar that separates them, plus a Quartz field note: switching the CSP qconfig solver's JSON grammars from Earley to LALR(1) — ~35–40× per parse, byte-identical output, `resolve_qfo` median 5.2 s → 0.3 s, cw tuner run ~10.6 min → ~35 s. |
| [When an LLM calls a tool, who actually waits?](_posts/2026-11-22-how-llm-tool-calling-works.md) | Trace a weather query across two model requests: next-token logits, grammar masks, application dispatch, and which latency belongs to the tool. |
| [How `conv2d` is lowered on Google TPU](_posts/2026-11-01-torchtpu-conv2d-lowering.md) | File-level trace of one `F.conv2d` through TorchTPU: ATen dispatcher → deferred op → StableHLO emission (`stablehlo.convolution` + bias `add`) → XLA compile (open StableHLO→HLO / closed TPU backend) → PjRT runtime. Verified against `google-pytorch/torch_tpu` @ `main` and `openxla/xla` @ `main`, 2026-11-01. |
| [`conv2d` on GPU vs TPU, side by side](_posts/2026-11-01-cuda-vs-tpu-conv2d-comparison.md) | Same ATen funnel, two roads at the `convolution` dispatch: in-tree CUDA-key kernel calling closed cuDNN per op (no IR, per-shape algo cache) vs out-of-tree TorchTPU kernel deferring to StableHLO, compiled per graph by closed libtpu (192-bit key, 3-tier cache). 15 comparison axes (IR, compile unit, caching, layout, bias, backward, precision, determinism, closed stage, observability, …) + "same thing at different levels" observations. |
| [When the customer says "make the tuner faster"](_posts/2026-11-01-making-the-tuner-faster.md) | Follow a 53-second detector evaluation from a bit-width change to an accuracy verdict, then see how the full run fell from 135 minutes to 16 minutes. |
| [Fusing the Q/DQ chain, and other bit-exact compiler-side co-design wins](_posts/2026-11-01-qdq-fusion-and-codesign.md) | Trace one activation through a fused Triton kernel, test rounding at half steps, and account for 736 device copies in a forward pass. |
