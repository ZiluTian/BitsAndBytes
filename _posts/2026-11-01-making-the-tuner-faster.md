---
title: "CPU Postprocessing and File I/O Dominated a 53-Second Quantization Trial"
date: 2026-11-01 11:00:00 +0100
permalink: /making-the-tuner-faster/
tags: [quantization, tuner, performance]
description: "Follow one detector evaluation from a proposed bit width to an accuracy verdict. Only one second of a 53-second evaluation went to GPU inference."
---

# CPU Postprocessing and File I/O Dominated a 53-Second Quantization Trial

Suppose a tuning run takes two hours and fifteen minutes. You have a second GPU available. How much time could you save by making inference twice as fast?

I timed one evaluation of an object detector. It took about **53 seconds**. GPU inference accounted for **one second**. Even if inference took no time at all, I would still be waiting about 52 seconds for the answer.

What happens between the last convolution and the tuner's decision?

## One decision at a glance

```text
Tuner        Pick a candidate set of 8-bit layers
                │
Validator    Run the detector on validation images
                │
GPU             └─► boxes and confidence scores
                       │
CPU          Decode boxes and remove duplicates
                │
Disk         Write predictions, then read them back
                │
Evaluator    Match detections to labeled objects
                │
             Compute average precision (AP)
                │
Tuner        Is AP at least 0.69?
                ├─ yes → keep this candidate
                └─ no  → revert the change
```

The file in the middle is worth a second look. It had exactly one reader, the next step in the same evaluation. Each time the tuner asked a question about precision, it wrote and parsed another **170 MB** of predictions.

## What does the tuner change?

Mixed-precision post-training quantization lets different parts of a trained model use different bit widths. A layer has two choices we can vary independently. How many bits should store its weights? How many should represent its output activations?

Imagine three layers ranked by the measured effect of reducing their weight precision. We start with the least sensitive one.

```text
                 Layer A    Layer B    Layer C
Reference          16         16         16
First trial         8         16         16
Second trial        8          8         16
Third trial         8          8          8
```

Each row represents a complete model. A layer that looked harmless in isolation may behave differently once its inputs have already been rounded by another layer. That's why the tuner evaluates combinations.

For this detector the decision metric was AP at an intersection-over-union threshold of 0.5. The **0.5** governs whether a predicted box overlaps a labeled object enough to count as a match. The **0.69** is the minimum acceptable AP across the validation set.

## Where did the 53 seconds go?

The detector processed a few thousand images and produced roughly a million candidate boxes per evaluation. Here are the approximate stage timings from one profile.

| Stage | Time |
|---|---:|
| Per-image postprocessing | 19.9 s |
| Python non-maximum suppression | 16.4 s |
| Write and parse predictions | 11.0 s |
| Match predictions to labels | 3.0 s |
| Reload ground truth | 1.5 s |
| GPU inference | ~1 s |

The two largest entries both involve boxes. Consider a detector that predicts three boxes around the same car. Non-maximum suppression (NMS) keeps the highest-scoring box and discards sufficiently overlapping alternatives. It repeats that process for the remaining boxes.

```text
for each class:
    pending = boxes_in_score_order_with_fixed_ties()
    while pending is not empty:
        winner = remove_first(pending)
        keep(winner)
        remove boxes whose overlap with winner exceeds the limit
```

Moving this loop into compiled code cut NMS from **16.4 to 2.4 seconds**. Two details mattered. Equal scores had to select the same winner, and overlap calculations had to keep the same float32 arithmetic. A different winner can suppress a different set of neighbors. One tie can change several detections.

I also batched the transfers into two bulk copies, which sped up postprocessing by about 2.5×. The evaluator could accept predictions directly and reuse the same ground-truth object.

```text
labels = load_ground_truth_once()

evaluate(candidate):
    predictions = []
    for batch in validation_data:
        outputs = run_detector(candidate, batch)
        predictions.extend(decode_and_suppress_in_bulk(outputs))
    return average_precision(predictions, labels)
```

The best way to speed up that 170 MB file was to stop creating it.

## Where the second GPU helped

There are two different opportunities for parallel work. During **calibration**, the runtime observes the range of values reaching each quantizer. Each GPU can process a different shard of the calibration data. For one quantizer, the merge might look like this.

```text
GPU 0 observes   [-3.5,  1.0] ─┐
                              ├─► combined range [-3.5, 4.0]
GPU 1 observes   [-2.0,  4.0] ─┘
```

For ordinary finite values, taking the smallest minimum and largest maximum gives the same range as scanning both shards together. Averaging the two maxima would give 2.5 and lose the observed value 4.0. This merge rule depends on the statistic being collected.

During **sensitivity testing**, both GPUs can evaluate different candidates built from the same reference. A trial that depends on an earlier verdict has to wait. The distinction is easiest to see in the inputs.

```text
Independent probes
    GPU 0    reference with A changed
    GPU 1    reference with B changed

Dependent trial
    wait for verdict on A
    build next candidate from the accepted configuration
```

Calibration also had a separate cost. Roughly 1,500 quantizers repeatedly asked the CPU to read small values from the GPU. Keeping running ranges on the device let the CPU queue the next batch sooner. The [companion walkthrough]({{ site.baseurl }}/qdq-fusion-and-codesign/) follows one of those reads and the kernels around it.

## Did the faster run make the same decisions?

I compared every keep or revert decision, the verdicts for the ranked combinations, the final configuration and the AP. All matched exactly across these runs. The final model used 8 bits for all 60 output activation quantizers and 37 of 49 weight quantizers.

| Run | Elapsed time | Median sensitivity iteration |
|---|---:|---:|
| Original single-GPU run | 2 h 15 min | 117 s |
| Updated serial control | ~52 min | ~46 s |
| Two GPUs | 16 min 09 s | 8 s |
| Two GPUs with optional Q/DQ fusion | 14 min 12 s | 8 s |

The original and updated serial rows show how much had already changed before adding parallelism. The two-GPU run took about a third of the updated serial time. The **8.4×** overall improvement compares 16 min 09 s with the original 135 minutes and includes all the intervening changes.

These are elapsed times for whole runs from the tuning logs. The 53-second profile above covers one evaluation. A sensitivity iteration can include additional work, so multiplying that profile by the number of iterations won't reconstruct the total.

## Could we skip most evaluations?

I tried estimating the distortion introduced by each layer in one reference pass. A solver could then choose weight and activation widths together using the estimates. That reduced the number of full evaluations from **67 to 14** and ran about 5.4× faster than the updated serial control.

The returned configuration missed the AP floor by about **0.004**. To see how this can happen, imagine a reference AP of 0.700 and two changes that each cost 0.004 in isolation.

```text
Estimated AP together    0.700 − 0.004 − 0.004 = 0.692
Acceptance floor                                  0.690
```

The estimate leaves room for only 0.002 of additional loss. If the changes amplify one another, the combined model can fall below the floor. The solver can find the best answer to the estimated problem and still pick a model that fails validation.

One of the measured probes actually cleared the floor. The search returned only its designated final candidate, so that passing probe never became the answer. That's a useful distinction when debugging a search. Log both the best feasible configuration visited and the one the algorithm returns.

I kept the shortcut optional. For the default run, the most useful comparison was the sequence of decisions. If two runs disagree, the first differing verdict tells me exactly which candidate to replay.
