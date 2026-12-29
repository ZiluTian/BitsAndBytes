---
title: "Fusing Q/DQ Kernels Cut Validation Time by 53% Without Changing Outputs"
date: 2026-11-01 10:00:00 +0100
permalink: /qdq-fusion-and-codesign/
tags: [quantization, triton, compiler]
description: "I profiled a quantized model, found thousands of tiny GPU launches, and tested whether fusing them could speed up the entire tuning run without changing its decisions."
---

# Fusing Q/DQ Kernels Cut Validation Time by 53% Without Changing Outputs

I wanted to shorten a mixed-precision tuning run that took **285.7 seconds**. The [tuner]({{ site.baseurl }}/making-the-tuner-faster/) kept changing which layers used eight bits, then running the same validation set to see how much accuracy each change cost. A single pass took 2.42 seconds. Every fraction of a second I could save there would pay off repeatedly.

I had one constraint. The tuner uses small differences in accuracy to decide which changes to keep. If my optimization changed the values reaching the next layer, I could end up measuring the accuracy of a different model.

## I started with one forward pass

I needed to find out where the GPU spent its time and whether the CPU could keep it supplied with work. I recorded the GPU events for one forward pass and grouped them by operation.

| What ran | Count |
|---|---:|
| Compute kernels | 3,083 |
| Of those, Q/DQ elementwise kernels | ~2,600 |
| Device copies from the evaluation clone and copy path | 736 |
| Other copies and memory fills | ~347 |
| Total device events | 4,166 |

Two numbers stood out. I saw roughly **26 ms of CPU dispatch and launch activity** alongside **11.2 ms of GPU work**. Those intervals can overlap. What caught my attention was how much work the CPU did to issue such a short burst of GPU computation.

Then I looked at the kernel names. Roughly **84% of the compute launches** came from quantization and dequantization (Q/DQ). The reference model uses these operations to simulate the precision of the target hardware. They appeared hundreds of times per forward pass.

Launch count alone couldn't tell me how much time I'd save. It did give me a specific experiment. Could I give the GPU the same arithmetic in fewer pieces?

## Why did one Q/DQ pair take seven launches?

The eager implementation took about seven launches per Q/DQ pair. Each intermediate tensor was written by one kernel and read by the next. I followed one value through a simplified case with a zero point of zero.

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

The next layer only consumed the final result. That gave me two costs I could remove together. The CPU could issue one launch per pair, and the GPU could carry the intermediate values through the calculation without writing a temporary tensor after every step.

## Testing one launch per pair

I wrote a Triton kernel that processes a tile of the tensor at a time. Here is the same zero-point-zero case in pseudocode.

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

The mask protects the last partial tile. I limited the first version to contiguous float32 CUDA tensors and quantizers that matched this formula. I left codebook quantizers, unsupported inputs and installations without Triton on the existing path. A switch let me run the same model with fusion enabled or disabled.

## Checking that fusion preserved the rounding rule

It would have been easy to replace the addition and floor with a single call to a rounding function. I needed to preserve the reference rule, even when two codes were equally close. Here's a small input that exposes the difference.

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

With nearest-even rounding, 2.5 becomes 2. The next layer receives **0.5** instead of **0.75**. That discrepancy survives dequantization. Testing a few other half steps shows why one passing example tells us very little.

| Input | Scaled | Reference code | Nearest-even code |
|---:|---:|---:|---:|
| 0.625 | 2.5 | 3 | 2 |
| 0.875 | 3.5 | 4 | 4 |
| −0.375 | −1.5 | −1 | −2 |
| −0.625 | −2.5 | −2 | −2 |

I kept the operation order and float32 arithmetic intact. I compared the two paths with `torch.equal` across tensor shapes and quantizer configurations, then checked validation loss, accuracy and the final tuned model. The tested outputs matched.

## Did removing launches save time?

I ran the original implementation, enabled fusion, then ran the original again. I used a fresh process each time on the same host. Repeating the baseline gave me a check on whether the machine's load had changed during the experiment.

| Measurement | Original | Fused | Time saved |
|---|---:|---:|---:|
| One validation pass | 2.42 s | 1.13 s | 1.29 s (53%) |
| Complete tuning run | 285.7 s | 208.4 s | 77.3 s (27%) |

Fusion reduced both launch overhead and intermediate memory traffic. The timing measures their combined effect. The smaller percentage for the whole run raised the next question. Which parts of tuning were still making the CPU or GPU wait?

## I followed the waits outside the fused kernel

I looked for places where the CPU needed a GPU result before it could issue more work. Two of them involved reading only a few bytes.

### Calibration read every batch too early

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

### ReLU6 rebuilt the same limit on every call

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

### I accounted for the 736 copies in the original profile

The training code used a straight-through estimator to propagate gradients through rounding. Its forward path cloned the input and copied the quantized result into the clone. In evaluation we already had a fresh tensor containing the desired values.

```text
rounded = fake_quantize(input)
if running_inference_without_gradients:
    return rounded
return original_training_path(input, rounded)
```

The event count dropped from 4,166 to 3,430. The difference is exactly **736**. Checking the event types confirmed that the missing events were the expected device copies. Forward wall time fell by 17.6% in that test.

Two other changes came from asking who would use a result next. A dictionary retained about 204 cloned layer outputs per forward with no reader. I removed those writes. Batch normalization had the opposite pattern. Every evaluation reused the same running statistics and parameters, so I cached the derived coefficients while that state stayed fixed.

## How I decided which changes to keep

I measured each change against its own baseline. That distinction matters because the same validation pass can benefit from several optimizations, and removing one bottleneck changes how much the next one costs.

| Experiment | What I checked | Measured change |
|---|---|---|
| Keep calibration ranges on the GPU | Device-to-host reads during accumulation | Calibration fell from 9.8 s to 2.8 s |
| Cache the ReLU6 limit | Pinned device-to-host transfers | 5,690 to 318 per pass |
| Reuse BatchNorm coefficients and drop unused buffers | Validation time | About 25% less time |
| Return the evaluation tensor directly | Device copies | 736 fewer copies, 17.6% less forward time |

One question helped me decide what to optimize. **Who needs this result next?** For Q/DQ, the next operation needed the intermediate value immediately, so I kept it inside the kernel. For calibration, the host needed the range only after the last batch, so I deferred the read. For the saved layer outputs, I couldn't find a reader at all.

I kept fusion opt-in for the formats I had verified. The number I used to judge that change was the time to reach the same tuned model. On this workload, that was **77.3 seconds sooner**.
