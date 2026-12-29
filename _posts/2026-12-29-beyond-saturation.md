---
title: "Beyond Saturation: What a Passing INT8 Test Can Hide"
date: 2026-12-29 00:00:00 +0000
permalink: /beyond-saturation/
tags: [quantization, verification, accelerators]
description: "Trace a rounding bug that disappears at 127, then work backwards from the clamp to generate tests that expose it."
---

# Beyond Saturation: What a Passing INT8 Test Can Hide

I put a rounding bug into a simulated normalization layer. With the offset set to `1012`, the test caught it. I changed the offset to `1020` and the test passed.

Both times, the reference returned **127**.

If I were collecting coverage on the output tensor, I'd give both tests credit for hitting the largest signed 8-bit value. Here's what I'd miss.

## One line of Python, two different tests

This is a slice of the integer model I used in *Beyond Saturation: Distribution-Aware Test Generation for Quantized Neural Network Accelerators*. I've fixed the scale at `8`, the bias at zero and the output divisor at `64`. The fault replaces rounding to nearest (ties toward positive infinity) with rounding down.

```python
def clip(value, lo, hi):
    return min(hi, max(lo, value))

def trace(offset, x=0):
    register = clip((x + offset) * 8, -32768, 32767)
    reference = (register + 32) // 64
    faulty = register // 64
    return (reference, faulty,
            clip(reference, -128, 127), clip(faulty, -128, 127))

for offset in (1012, 1020):
    print(offset, trace(offset))
```

| Offset | Before clipping: reference / faulty | Stored: reference / faulty | Test |
|---:|---:|---:|:---|
| 1012 | 127 / 126 | 127 / 126 | Fail |
| 1020 | 128 / 127 | 127 / 127 | Pass |

The first product is `8096`. Divide by 64 and you get `126.5`. The second gives `127.5`. **Both tests trigger exactly the same rounding error.** Only the first lets it reach the checker.

That distinction changed how I think about generating layer tests. I used to ask how often the output hit an endpoint. Now I also want to know *how it got there*.

## Where did the offset come from?

When replaying a trained network, I already have the constants. In a layer test, I might get just the tensor shapes and quantization formats. Now the generator has to invent the constants too.

The hardware legalizer can align binary points, reconcile signedness across operators and check that operands fit the arithmetic units. It can't tell me which offsets and scales occurred together during calibration. Sampling each tensor independently loses that relationship.

For example, keep the scale at `8` and draw an offset of `2000`. Let the activation vary from `-13` to `13`. Before rounding, the output spans `248.375` to `251.625`. Every position stores `127`. Because the whole channel shares those constants, drawing more activations from the same range won't buy me a single new output code.

So why not just shrink the ranges until nothing clips? That's a good way to miss a broken clamp.

## Pick the result first

Google's [gemmlowp fixed-point tests](https://github.com/google/gemmlowp/blob/16e8662c34917be0065110bfcd9cc27d30f52fdf/test/test_fixedpoint.cc) mix random inputs with values around powers of two and integer limits. That's straightforward when you can call the arithmetic primitive directly. In a fused layer, I can't feed `127` straight into the clamp. I can only choose the buffers upstream of it.

So I work backwards. At `x = 0`, which offsets make the reference reach **exactly** `127` before clipping?

```text
             (8 * offset + 32) // 64 = 127
    127 * 64 <= 8 * offset + 32 < 128 * 64
        8096 <= 8 * offset      < 8160
        1012 <= offset          <= 1019
```

The 16-bit register doesn't saturate anywhere in that interval. Try all eight offsets: the first four expose the rounding bug, the next four don't. The formula guarantees a boundary hit. It doesn't guarantee a failing test.

In the full generator I draw a scale and bias, then compute the allowable offset interval, accounting for the intermediate register. If the interval is empty, I redraw that pair. I use the same calculation for three kinds of tensors:

| Test | What I ask the reference to do |
|:---|:---|
| Interior | Stay between `-126` and `125` for **every** activation from `-13` to `13`. |
| Boundary | At one chosen position per channel, reach `-128`, `-127`, `126` and `127` before clipping. |
| Overflow | At those positions, cross each endpoint by one code and also exercise larger excursions in both directions. |

## If I can afford three tensors

Here's how often **one tensor** caught each deliberately introduced bug in one fixed-point configuration (M2). Each tensor had four channels with 16 positions each. A single wrong stored code was enough to fail.

| Bug | Independent draws | Interior | Boundary | Overflow |
|:---|---:|---:|---:|---:|
| Round down instead of nearest | 3.6% | 100% | 100% | 99.4% |
| Intermediate register wraps instead of saturating | 100% | 0% | 31.6% | 99.8% |
| Return `-127` only when the pre-clamp value is exactly `-128` | 0.1% | 0% | 100% | 17.1% |

The last row is why I keep boundary and overflow tests separate. A thousand results below `-128` won't exercise a bug at equality. The boundary test hits it by construction. The overflow test can still catch it because only one position per channel is constrained; the other 15 are random.

Across three fixed-point configurations, one tensor of each kind detected **95.3–97.2% of 17 seeded faults** on average. Three independent draws detected **51.4–82.9%**. These are simulation results for one operator family, not estimates of how many bugs a production regression will find.

I also tried picking the mix that scored best in a pilot run. On eight additional faults, the simple one-of-each mix beat the tuned mix in all three configurations. I'd start with one of each.

## One change I'd make to a testbench

Keep comparing every stored output code. On the reference side, record separate counts for `126`, `127`, `128` and `>128` **before** the clamp, and mirror them at the lower end. This fits the split between stimulus generation and checking in flows like [NVIDIA's NVDLA verification suite](https://nvdla.org/hw/v2/verif_guide.html). It doesn't require a probe inside the device.

If the reference only exposes the final INT8 tensor, there's no way to reconstruct those counts from it. That's the first place I'd add instrumentation. Otherwise, the two tests we started with look identical in the coverage report.
