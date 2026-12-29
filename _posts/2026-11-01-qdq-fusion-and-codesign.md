---
title: "Fusing Q/DQ Kernels Cut Validation Time by 53% Without Changing Outputs"
date: 2026-11-01 10:00:00 +0100
permalink: /qdq-fusion-and-codesign/
tags: [quantization, triton, compiler]
description: "A GPU profile revealed that quantization accounted for most kernel launches in a reference model. Combining those operations cut validation time by 53% and the full tuning run by 27%."
---

# Fusing Q/DQ Kernels Cut Validation Time by 53% Without Changing Outputs

Evaluating a single version of a model took 2.42 seconds. That was fast enough when I wanted to check one configuration. It became expensive when I needed to compare dozens of them.

The task was to reduce the memory required to run a model on an accelerator. Some layers could use eight bits to represent a value without affecting accuracy. Others needed more precision. To find a suitable combination, the [mixed-precision tuner]({{ site.baseurl }}/making-the-tuner-faster/) changed the precision of selected layers, ran the model on a validation dataset, and used the resulting accuracy to guide its next decision.

Each evaluation repeated much of the same work. I wanted to know how much of that work I could eliminate while keeping the search and its results unchanged.

One opportunity I found was in the code that simulated lower precision. Combining several small GPU operations into one reduced **validation time from 2.42 seconds to 1.13 seconds**. The full tuning run finished **77.3 seconds sooner** and produced the same model.

## What the GPU profile revealed

I started by recording a forward pass, the computation that takes one batch of inputs through the model to produce predictions. The profile showed 3,083 GPU kernel launches. A kernel is a function that runs in parallel on the GPU. Each launch requires the CPU to prepare and submit work.

Roughly 2,600 of those launches came from two operations that often appear together in a quantized reference model.

- **Quantization (Q)** maps a floating-point value to one of a limited set of integer codes.
- **Dequantization (DQ)** converts that code back to a floating-point value the next layer can use.

The second step might seem to undo the first. In fact, the rounding that occurs during quantization is precisely what the tuner needs to measure. If a layer can represent values only in increments of 0.25, an input of 0.60 becomes 0.50. The next layer receives 0.50, and the effect of that loss of precision carries through to the final prediction.

The reference model repeated this calculation at hundreds of points in a single forward pass. The arithmetic was simple. The way it was scheduled made it expensive.

## From seven launches to one

In the GPU profile, a typical Q/DQ pair took about seven kernel launches. To understand why, I traced the operations the framework executed before fusion.

The original implementation supported a configurable *zero point*, the integer code that represents the real value zero. It added this offset during quantization and subtracted it during dequantization. In the format I was optimizing, the offset was always zero. The general implementation still performed both operations.

```text
Original implementation                  Operation

    a = input * scale                    1. Scale the input
    b = a + zero_point                   2. Add the offset
    c = b + 0.5                          3. Add the rounding bias
    d = floor(c)                         4. Round down
    q = clamp(d, lowest, highest)        5. Limit the integer range
    e = q - zero_point                   6. Remove the offset
    output = e / scale                   7. Restore the original units
```

A single line of source code can trigger several launches. For example, the original expression `input * scale + zero_point` combines steps 1 and 2 on one line. In eager execution, the framework can dispatch the multiplication and addition separately. The launch count comes from the GPU profile and can vary with the execution mode.

The key observation was that each intermediate value had exactly one use. Once the next operation consumed it, the rest of the model had no need for it. That made the sequence a good candidate for **kernel fusion**, a technique that combines operations so they can share intermediate results within a single GPU kernel.

There were two potential benefits. The CPU would have fewer launches to submit, and the GPU would move less data through memory. The profile showed about 26 milliseconds of CPU dispatch and launch activity alongside 11.2 milliseconds of GPU work. Those intervals can overlap, and the launch count alone tells us little about elapsed time. I needed a controlled comparison to find out how much fusion would save.

## Preserving the calculation

I implemented the fused operation in Triton, a language for writing GPU kernels. Each group of parallel workers handles a small block of values. With the zero point fixed at zero, I could omit steps 2 and 6 and run the five remaining operations in a single launch.

```text
for each block of input values in parallel:
    x = load_valid_elements(block)

    scaled = x * scale
    code = floor(scaled + 0.5)
    code = clamp(code, lowest_code, highest_code)

    store_valid_elements(block, code / scale)
```

The most consequential line is the rounding step. A small change there can alter which configuration the tuner selects, even if the overall validation score looks nearly identical.

Consider a scale of four integer codes per unit. The value 0.625 falls exactly halfway between 0.50 and 0.75. Two common rounding rules resolve that tie differently.

| Step | Reference calculation | Round to nearest even |
|---|---:|---:|
| Multiply 0.625 by 4 | 2.5 | 2.5 |
| Choose an integer code | 3 | 2 |
| Divide the code by 4 | 0.75 | 0.50 |

The reference adds 0.5 and rounds down. A function that rounds ties to the nearest even integer would choose 2 instead. That single substitution would change the input to the next layer by a full quantization step.

I kept the original sequence of operations and used 32-bit floating-point arithmetic throughout. I also limited fusion to contiguous CUDA tensors and quantizers that followed the supported formula. A quantizer that looks up values in a table, for example, can have uneven spacing between adjacent values. The original implementation continues to handle those cases.

Keeping both implementations available made it possible to test the change at three levels. I compared output tensors with `torch.equal` across input shapes and quantizer configurations, checked loss and accuracy on the full validation dataset, and compared the models selected at the end of tuning. All three checks agreed in the runs I tested.

## Measuring the effect on the full workload

I ran the original implementation, repeated the experiment with fusion enabled, and then ran the original again. Each run started in a fresh process on the same host. Repeating the baseline helped me check whether changes in system load could explain the result.

| Workload | Original | With fusion | Reduction in elapsed time |
|---|---:|---:|---:|
| One validation pass | 2.42 s | 1.13 s | 53% |
| Complete tuning run | 285.7 s | 208.4 s | 27% |

The difference between the two percentages is important. Fusion saved 1.29 seconds each time the model went through validation. The tuner also spent time collecting statistics, choosing configurations and processing results. Those costs remained even as validation became faster.

For someone waiting for a tuned model, the second row is the more useful measure. The first row explains where the improvement came from. The experiment measures the combined benefit of fewer launches and less intermediate memory traffic. It does not establish how much each contributed individually.

## Applying the same approach beyond fusion

The original profile also showed frequent transfers between the CPU and GPU, along with hundreds of copies within GPU memory. To decide which were necessary, I traced where each value was produced and when another part of the program first used it.

### Delaying a read until calibration finishes

Before tuning begins, the model processes representative inputs to estimate the range of values each layer produces. This step is called *calibration*. The original implementation asked the GPU for the minimum and maximum after every batch so the CPU could update a running range.

Each transfer involved only a few bytes. The cost came from waiting. Before the CPU could read the result, the GPU had to finish the work that produced it. With roughly 1,500 quantizers, a single calibration pass recorded about 79,000 synchronization events.

Only the final range was needed to choose the quantization format. I moved the running minimum and maximum to the GPU and deferred the read until the format was needed. Calibration time fell from **9.8 seconds to 2.8 seconds** in that experiment.

### Reusing a value while its inputs remain unchanged

Another repeated transfer involved ReLU6, an operation that limits values to the range from zero to six. The upper limit is fixed, but its integer representation depends on the current scale. At four codes per unit, six is represented by 24. At eight codes per unit, it becomes 48.

The implementation recalculated that limit on the GPU and read it back on every call. The CPU already had the information required to compute it. I cached the result on the CPU and recalculated it whenever the quantization parameters changed.

That last condition was essential. The tuner can change a layer's precision without replacing the layer itself. Reusing a cached limit based on the layer's identity alone could silently apply the previous configuration to the next trial.

### Removing copies used only during training

I also traced 736 GPU memory copies per forward pass to a routine shared by training and evaluation. During training, the routine used a copy of the input to control how gradients passed through rounding. Evaluation required only the computed values, which were already available in a separate tensor.

Returning that tensor directly during evaluation left training unchanged. The number of GPU events fell from 4,166 to 3,430 per forward pass. The 736 events that disappeared were the copies identified in the profile. Forward-pass time fell by **17.6%** in this separate test.

These experiments each used their own baseline. Their percentages cannot be added to the 53% validation improvement measured for fusion.

## Where I would start on another model

The most useful clue in this investigation was the gap between the work the model required and the work the runtime performed. The model needed the rounding error introduced by quantization. It had no use for a separate tensor after every arithmetic operation. Calibration needed a final range, yet the CPU was waiting for every intermediate update.

On another model, I would start by measuring a complete run and identifying the operation that repeats often enough to affect that total. Then I would trace one instance in detail. Which values cross a device boundary? Which results survive only until the next operation? Which calculations depend on settings that rarely change?

The answers determine whether fusion, caching or a change in when data is read is worth testing. For this model, fusion was worth keeping as an option because it passed both tests that mattered for tuning. The tuner selected the same model, and the time to reach that decision fell from nearly five minutes to under three and a half.
