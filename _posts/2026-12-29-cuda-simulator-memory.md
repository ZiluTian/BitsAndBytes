---
title: "[CUDA Simulator - Series 2/2] Speeding Up CUDA Simulation with Reusable Scratchpads and 2D Copies"
date: 2026-12-29 03:01:00 +0000
permalink: /cuda-simulator-memory/
tags: [cuda, simulation, performance]
description: "How reusing GPU workspaces and copying padded tensors one channel at a time reduced allocation and transfer overhead in a neural network simulator."
---

# Speeding Up CUDA Simulation with Reusable Scratchpads and 2D Copies

*Accelerating a neural network simulator · Part 2 of 2*

The first CUDA version of the simulator took about 20 seconds to process ten small images. The CPU version finished the same work in roughly eight seconds.

In [Part 1]({{ site.baseurl }}/cuda-simulator-backend/), I described a reference-counted mirror mechanism that keeps intermediate results on the GPU and the two copies coherent: a single record shared by every view of a host allocation tracks which copy holds the latest data, and the reference count keeps the GPU allocation alive after the last Python view disappears. That still left the simulator allocating temporary memory and copying data **within** the GPU every time a layer ran.

I investigated those costs separately, and each fix became a small rule: hand a finished workspace to the next caller, describe a padded tensor as one rectangle per channel, and give a long-lived result an owner. The first change reduced the ten-image run to about 4.5 seconds. A later profile revealed a different problem: the simulator was making millions of copy requests, each moving an average of just 26 bytes.

## Why small images exposed the problem

Convolution and pooling use temporary storage while computing their outputs. A convolution might rearrange input values into columns for a matrix multiplication, accumulate partial results and then convert those results to a lower precision. Each step needs somewhere to put its data.

The implementation allocated those workspaces when a layer began and released them when it finished. That kept ownership simple. It also meant that two consecutive calls with identical requirements paid the same allocation cost twice.

On the shared GPU I was using, an allocation and release could take 3–4 milliseconds under load. A small image reduces the amount of arithmetic a layer performs. It does little to reduce the number of times the layer asks for memory. As the computation gets shorter, those requests account for a larger share of elapsed time. If the request count is fixed by the model, the lever is no longer the requests but the storage: an allocation that outlives the call that asked for it can satisfy the next request without returning to the allocator.

## Reuse storage when the previous contents no longer matter

I started with buffers whose contents were useful only during a single operation. For these buffers, the next call could reuse the storage as long as it wrote every value it would later read. I used a *scratchpad* for each such workspace, a reusable allocation that grows when a larger request arrives. Here the scratchpad is ordinary GPU device memory managed by the simulator. It is separate from the on-chip shared memory available inside a CUDA kernel.

```text
Workspace requested      Action                    Capacity afterward
       64 KiB             Allocate                         64 KiB
       32 KiB             Reuse                            64 KiB
       96 KiB             Grow                             96 KiB
       48 KiB             Reuse                            96 KiB
```

Once the simulator had encountered the largest shape, later calls could use the same workspace without returning to the allocator. The following pseudocode assumes that earlier uses of the slot have finished or are ordered before the next use.

```text
reserve(slot, required_bytes):
    if required_bytes > slot.capacity:
        replacement = allocate_or_fail(required_bytes)
        release_previous_storage_if_present(slot)
        slot.storage = replacement
        slot.capacity = required_bytes
    return slot.storage
```

There is no copy from the old allocation to the new one. The next operation produces its own values. If an operation reads an accumulator before initializing it, this design can turn a previous image's data into part of the next result.

The trade-off is memory use. Each slot retains its largest allocation until cleanup. If two operations can run concurrently, they also need separate slots or explicit ordering so they cannot overwrite each other's work.

### Measuring the first change

I compared the original convolution and pooling implementation with a version that reused its workspaces. The figures below are approximate averages from two rounds on a shared GPU.

| Workload | Allocate on every call | Reuse workspaces |
|---|---:|---:|
| Small model, 10 images | 20.0 s | 4.5 s |
| Larger model, 128 images | 271.8 s | 89 s |
| Full tuning task, 1,024 images | 481.5 s | 407 s |

The small validation run finished about **4.4 times as fast**. The full tuning task saved about 75 seconds, a smaller proportional improvement because much of its work happened outside these operators.

I then moved the workspace logic into a shared facility and extended it to operations such as finding the minimum and maximum of a tensor. Back-to-back tests showed little additional change in elapsed time. The benefit of that refactoring was a consistent way to manage temporary storage across operators. The null result was informative. Extending the scratchpads changed how storage was managed but not how fast the run finished, which meant the remaining time was being spent somewhere the scratchpads did not reach. The profile that followed looked for it.

## The next profile pointed to tiny copies

With the workspaces in place, I profiled five repetitions of the smaller workload after warm-up. Two CUDA runtime calls accounted for most of the time recorded in the API trace.

| Runtime activity | Share of CUDA API time | What the trace showed |
|---|---:|---|
| Memory copies | 53% | About 2.03 million calls averaging 26 bytes |
| Releasing device memory | 17% | Occasional delays of up to 146 ms |

These percentages describe time in CUDA API calls. They cannot be read as percentages of the complete application runtime.

The average copy size was the clue. A whole image, or even a complete feature map, would usually be much larger. I traced the requests to a routine that placed a smaller tensor inside a larger, padded tensor. It copied **one row per call**.

## Copying a rectangle in one request

Imagine two channels, each containing three rows of four one-byte values. The destination adds a border one element wide. Dots mark padding that the copy must leave untouched.

```text
Source channel 0       Destination channel 0

                         . . . . . .
    A B C D              . A B C D .
    E F G H              . E F G H .
    I J K L              . I J K L .
                         . . . . . .

Source channel 1       Destination channel 1

                         . . . . . .
    M N O P              . M N O P .
    Q R S T              . Q R S T .
    U V W X              . U V W X .
                         . . . . . .
```

The original loop issued six requests. A single contiguous copy of 12 bytes per channel would overwrite the border because the destination rows are farther apart than the source rows.

CUDA provides a two-dimensional copy for exactly this layout. It takes the width in bytes, the number of rows and a separate *pitch* for each side. Pitch is the distance in bytes from the start of one row to the start of the next.

| Parameter | Value in this example |
|---|---:|
| Bytes copied per row | 4 |
| Source pitch | 4 bytes |
| Destination pitch | 6 bytes |
| Rows per channel | 3 |
| Offset to first destination value | 7 bytes |

Starting at the first interior element, the copy writes four bytes, advances six bytes to the next row start and repeats. One request describes the entire rectangle.

```text
if source_and_destination_regions_may_overlap:
    use_existing_row_copy_path()
else:
    for channel in channels:
        copy_rectangle(
            source = first_source_value(channel),
            destination = first_interior_value(channel),
            width_bytes = input_width * bytes_per_element,
            rows = input_height,
            source_pitch = input_width * bytes_per_element,
            destination_pitch = output_width * bytes_per_element
        )
```

The overlap check preserves the existing behavior for placements that do not meet the rectangular copy's disjoint-memory requirement.

### Why stop at one copy per channel?

I initially tried to describe all channels with one tall rectangle. The output comparison caught an error at the channel boundary.

In the example above, the first interior row starts at byte 7. The next two start at 13 and 19. Each destination channel occupies 30 bytes, so the first interior row of the second channel starts at byte 37.

```text
Correct row starts      7   13   19  │  37   43   49
One fixed pitch of 6    7   13   19  │  25   31   37
```

The gap from 19 to 37 includes the bottom border of the first channel and the top border of the second. A single pitch cannot describe both the six-byte steps within a channel and the 18-byte step between channels.

Issuing one 2D copy per channel preserves both borders. For a tensor with 64 channels and 32 input rows, that reduces **2,048 requests to 64** while moving exactly the same number of useful bytes.

## Some buffers need an owner beyond the current layer

The remaining allocation traffic came from operations that handed a newly allocated result to another part of the simulator. A scratchpad would be unsafe here. The producer might run again while the previous consumer still needs the data.

I used a bounded pool for these allocations. An owner keeps its block until it explicitly releases it. Only then can the pool offer that block to another request. Grouping blocks by capacity makes it inexpensive to find a suitable one.

One bug in the first version illustrates why the distinction between *requested size* and *capacity* matters. Suppose requests from 65 through 128 bytes share a bucket.

```text
First request      80 bytes → allocate 80 bytes → return to bucket
Next request      120 bytes → reuse that block → 40 bytes too small
```

The fix was to allocate the full 128 bytes when creating a block in that bucket. Every subsequent request assigned to it then fits. I also limited the total memory held by the pool and released its idle blocks along with the scratchpads when the simulator library unloaded.

The pool also closes the profile's open question about releasing device memory. A block held by its owner is never returned to the allocator, and a block its owner releases goes back to the pool's free list instead. The occasional delays of up to 146 ms therefore had far fewer opportunities to occur. The releases that remain are the idle blocks freed when the simulator library unloads — the same teardown point where Part 1 frees the mirror registry.

## Verifying the result

I compared the output bytes with saved references for both a short run and a 128-image run. The checks matched after the channel-boundary and allocation-size fixes. I also repeated the simulator lifecycle tests to check that releasing cached memory and running the model again remained safe.

The later benchmark compared the **combined** allocation pool and per-channel copy changes against the preceding implementation. The smaller workload ran about twice as fast in steady state. The larger 128-image run fell from roughly 87 seconds to 58 seconds. Both measurements came from a shared GPU under contention, so I would use them as workload-specific estimates. The experiment cannot tell us how much of the improvement came from each change individually.

The most useful distinction in this work was how long a value had to survive. A temporary result could reuse a scratchpad as soon as its operation finished. A result passed to another layer needed an owner until that layer released it. A padded image needed every byte preserved in the right place, but it needed only one transfer request for each region with a consistent row spacing.

Those requirements were already present in the simulator. Making them explicit let me reduce the work the runtime performed without changing what the model computed.
