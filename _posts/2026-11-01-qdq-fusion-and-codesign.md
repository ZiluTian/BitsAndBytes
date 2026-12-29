---
title: "Fusing Q/DQ Kernels Cut Validation Time by 53% Without Changing Outputs"
date: 2026-11-01 10:00:00 +0100
permalink: /qdq-fusion-and-codesign/
tags: [quantization, triton, compiler]
description: "Combining roughly seven GPU launches per Q/DQ pair into one Triton kernel cut a validation pass from 2.42 seconds to 1.13 seconds. See how the fused kernel preserves the rounding rule."
---

# Fusing Q/DQ Kernels Cut Validation Time by 53% Without Changing Outputs

Of the 3,083 GPU compute kernels launched in one forward pass, roughly **2,600** handled quantization and dequantization (Q/DQ). A single Q/DQ pair took about seven launches. Each step read the previous step’s result from GPU memory and wrote another intermediate tensor.

I fused those steps into one Triton kernel per pair. The kernel loads each value once, computes the intermediate values locally, and writes the final value back. A full validation pass fell from **2.42 seconds to 1.13 seconds**, a **53% reduction**. I checked the fused outputs against the original tensors with `torch.equal` and found no differences in the tested cases.

## One activation at a glance

The [mixed-precision tuner]({{ site.baseurl }}/making-the-tuner-faster/) runs a reference model over and over to test possible bit widths. The model simulates the values an accelerator can represent while letting the next operator consume floating-point tensors.

```text
Previous layer      x = 0.625
                       │
Quantize (Q)        Multiply by 4        → 2.5
                    Add 0.5             → 3.0
                    Take the floor      → 3
                    Clamp to [-128,127] → 3
                       │
                    Integer code          3
                       │
Dequantize (DQ)     Divide by 4          → 0.75
                       │
Next layer          y = 0.75
```

Why immediately undo the scaling? Dividing by four restores the units. It can't recover the fraction lost when we chose the integer code. The next layer now sees the effect of quantization.

This example uses a zero point of zero and a scale of four codes per unit. The input `0.625` lands exactly halfway between codes 2 and 3. If the fused kernel replaced the add and floor steps with nearest-even rounding, it would pick code 2 and pass **0.5** to the next layer. Keeping both steps inside the same kernel saves a launch while preserving **0.75**.

## How expensive can a few arithmetic operations be?

In an eager implementation, each line can launch a separate GPU kernel over the entire tensor. Follow one element through those launches.

```text
Separate operations
    read x → scale → write temporary
    read temporary → add → write temporary
    read temporary → floor → write temporary
    read temporary → clamp → write temporary
    read temporary → rescale → write y

Fused operation
    read x → scale → add → floor → clamp → rescale → write y
```

The diagram omits zero-point adjustments. The full eager path took about seven launches per pair. On a small tensor, the CPU can spend longer preparing the next launch than the GPU spends doing the arithmetic.

I counted events in one forward pass of a small reference model.

| What ran | Count |
|---|---:|
| Compute kernels | 3,083 |
| Of those, Q/DQ elementwise kernels | ~2,600 |
| Device copies from the evaluation clone and copy path | 736 |
| Other copies and memory fills | ~347 |
| Total device events | 4,166 |

About **84% of the compute launches** came from Q/DQ. That fraction counts launches. It doesn't tell us how much time the convolutions took. The timing clue was about 26 ms of CPU dispatch and launch activity alongside 11.2 ms of device work. Those intervals can overlap, so adding them would overstate elapsed time.

## What goes inside the fused kernel?

A Triton kernel can load a tile of values, compute the intermediate results locally, and store the final tile. Here's pseudocode for the zero-point-zero case above.

```text
for each tile in parallel:
    index = tile_start + lane_offsets
    valid = index < number_of_elements
    x = load(input, index, mask=valid)

    scaled = x * scale
    code = floor(scaled + 0.5)
    code = clamp(code, lowest_code, highest_code)
    y = code / scale

    store(output, index, y, mask=valid)
```

The mask handles the last tile. For example, 1,000 elements split into tiles of 256 leave 232 valid positions in the fourth tile. The remaining 24 lanes must avoid reading or writing beyond the tensor.

### The half-step test

The reference uses `floor(scaled + 0.5)`. A nearest-even rounding function makes a different choice at some ties. Try both signs before looking at a validation score.

| Input | Scaled | Reference code | Nearest-even code |
|---:|---:|---:|---:|
| 0.625 | 2.5 | 3 | 2 |
| 0.875 | 3.5 | 4 | 4 |
| −0.375 | −1.5 | −1 | −2 |
| −0.625 | −2.5 | −2 | −2 |

Testing only the second and fourth rows would miss the bug. I also want cases just to either side of a tie and at both ends of the code range. For example, `32.0 × 4` gives 128. Clamping to 127 makes the largest representable output **31.75**.

The scales here are powers of two. Scaling a float32 value by a power of two is exact when the result stays in the normal representable range. That still leaves the addition, the rounding rule and the order of operations to check. I kept the arithmetic in float32 and compared outputs directly.

### When should we use the original path?

```text
if fusion_enabled and Triton_available
    and input_is_contiguous_float32_on_CUDA
    and quantizer_matches_supported_formula:
        run_fused_kernel()
else:
        run_reference_operations()
```

A quantizer that looks up a value in a 4-bit codebook can have uneven distances between neighboring values. Multiplying by a single scale can't reproduce that mapping. Keeping the original implementation available also gives us a reference for every comparison.

## How can reading one number stall calibration?

During calibration, each quantizer tracks the smallest and largest values it has observed. The CPU used to request those numbers after every batch. A scalar is only a few bytes, but the CPU has to wait for the GPU to finish producing it.

```text
Per batch, per quantizer
    GPU computes a minimum → CPU waits and reads it
    GPU computes a maximum → CPU waits and reads it
    CPU updates the running range

Keeping the range on the device
    for each batch:
        low  = device_min(low,  batch_min)
        high = device_max(high, batch_max)

    when evaluation or export needs the format:
        finalize_range_once(low, high)
```

With roughly 1,500 quantizers, the profile showed around 79,000 synchronization events in one calibration pass. After the change, the measured accumulation pass had no device-to-host reads and took **2.8 seconds instead of 9.8**. The consumer still needs the final range. We moved that dependency to the point where the value is actually used.

## Why would ReLU6 need a trip to the GPU?

ReLU6 clips a value to the interval from zero to six. Six is constant, but the integer code that represents it depends on the activation format. At four codes per unit the upper bound is 24. At eight it becomes 48.

The old path constructed a device scalar for six, quantized it, then asked the host to read the result for a clamp. The host already knew the format. It could compute and cache the bound itself.

```text
key = snapshot_of_current_quantization_parameters()
if key != cached_key:
    cached_bound = quantize_scalar(6.0, key)
    cached_key = key

return clamp(activation_codes, 0, cached_bound)
```

The word **snapshot** matters. A tuner can change the scale in place. A cache keyed only by the identity of the quantizer would keep returning 24 after the scale doubled. A useful test is to warm the cache, change the scale on the same object, and check the next output against a fresh calculation.

Pinned device-to-host transfers fell from 5,690 to 318 per pass in this experiment. Keeping scale and zero point as host scalars also helped export. At the quantizer boundary, scalar inputs still needed conversion to tensors so that downstream integer operations received the type they expected.

## Where did the other 736 copies come from?

The training code used a straight-through estimator to propagate gradients through rounding. Its forward path cloned the input and copied the quantized result into the clone. In evaluation we already had a fresh tensor containing the desired values.

```text
rounded = fake_quantize(input)
if running_inference_without_gradients:
    return rounded
return original_training_path(input, rounded)
```

The event count dropped from 4,166 to 3,430. The difference is exactly **736**. Checking the event types confirmed that the missing events were the expected device copies. Forward wall time fell by 17.6% in that test.

Two other changes came from asking who would use a result next. A dictionary retained about 204 cloned layer outputs per forward with no reader. I removed those writes. Batch normalization had the opposite pattern. Every evaluation reused the same running statistics and parameters, so I cached the derived coefficients while that state stayed fixed.

## Did one faster forward make tuning faster?

I ran the original implementation, the modified version, and the original again on the same host, starting a fresh process each time. These measurements cover separate experiments. Each row has its own baseline.

| Change | Measurement | Result |
|---|---|---:|
| Fuse Q/DQ | Validation pass | 2.42 s → 1.13 s |
| Fuse Q/DQ | Full tuning run | 285.7 s → 208.4 s |
| Keep calibration ranges on device | Calibration pass | 9.8 s → 2.8 s |
| Remove unused buffers and reuse BatchNorm coefficients | Validation pass | ~25% less time |
| Return the evaluation tensor directly | Validation pass | 16.5% less time |

Fusion more than doubled validation throughput in this test. The full run took about 27% less time because calibration, search decisions and other work still had to run. The detector in the companion post has a different timing breakdown.

For correctness, I compared tensors across shapes and quantizer configurations with `torch.equal`, checked validation loss and accuracy, and compared the final tuned model. The measured runs agreed. Fusion remained opt-in.

When a future implementation disagrees, I'd start with the four half-step inputs above. A single value like `0.625` can tell you which rounding rule changed before you have to debug a whole detector.
