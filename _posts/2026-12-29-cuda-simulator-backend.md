---
title: "Adding CUDA to a CPU Simulator Without Copying Every Layer Back"
date: 2026-12-29 03:00:00 +0000
permalink: /cuda-simulator-backend/
tags: [cuda, simulation, systems]
description: "How I connected an existing CUDA implementation to a simulator, kept shared buffers consistent and tested the transition between CPU and GPU execution."
---

# Adding CUDA to a CPU Simulator Without Copying Every Layer Back

*Accelerating a neural network simulator · Part 1 of 2*

Consider two consecutive layers in a neural network. A convolution produces an image, and a pooling operation reduces its resolution. If both run on the GPU, the output of the first layer is already where the second layer needs it. Why send that image back to the CPU?

That question shaped how I added CUDA support to a simulator for a neural network accelerator. The simulator lets engineers check how a model will behave on the target hardware. A native library already provided CUDA implementations of the operations. My task was to make them available to a Python runtime that had always managed its data in CPU memory.

The runtime had to keep working for users without a GPU. For users who selected CUDA, it had to produce the same results even when Python inspected an intermediate value, changed an input or reused a buffer for a different layer.

## Where the data needs to move

On the CPU, the runtime and the native library could both access the same memory. The runtime passed a description of a buffer to the library, and the library wrote its result there. Python could read the new values as soon as the call returned.

A direct adaptation of that interface would download the result of every GPU operation. For our two layers, that would introduce a round trip for an image the CPU never uses.

```text
Copy after every operation

    CPU input → GPU convolution → CPU intermediate
                                         │
    CPU result ← GPU pooling ←───────────┘

Keep the intermediate on the GPU

    CPU input ──► GPU convolution
                        │
                        ▼
    CPU result ◄── GPU pooling
```

I kept the CPU buffer and associated it with an allocation in GPU memory. I'll call that allocation a *device mirror*. The two copies can temporarily differ. The runtime needs to know which one has the latest data before it lets a reader use it.

## Selecting the execution path

I made CUDA an explicit choice for simulation. The CPU implementation remained the default, and the path used to run on the physical accelerator continued to load its own library.

```text
select_backend(target, requested_backend):
    if target is physical_hardware:
        return load_hardware_library()

    if requested_backend is CPU:
        return load_cpu_simulator()

    library = load_cuda_simulator()
    verify_required_memory_functions(library)
    initialize_gpu_or_report_error(library)
    return library
```

The last two checks protect the meaning of a test result. If a machine has a CPU-only library or an unusable GPU, a successful CPU run would tell us nothing about CUDA support. An explicit CUDA request therefore fails at startup when the required backend is unavailable.

The Python bindings exposed a small set of memory operations, including allocation, release and copies in each direction. I put the synchronization decisions in the runtime's buffer handling so that individual layers could continue to use the existing operator interface.

## Two views can describe the same memory

The most important design decision was how to identify a buffer. The runtime could create several *views* of one allocation. A view describes how a particular operation uses the bytes. Different views can have different sizes and still start at the same address.

Imagine that a convolution writes eight values and the next operation reads only the first four. These are illustrative values.

```text
Underlying allocation       [ 4  8  2  6  1  5  3  7 ]
Convolution output view      └───────────┬───────────┘
Pooling input view           └─────┬─────┘
                                   │
                             reads 4, 8, 2, 6
```

If the runtime allocated a mirror for each view, the convolution would update one GPU allocation while pooling read another. Both pointers could be valid, every CUDA call could succeed, and the model could still produce the wrong answer.

I therefore associated each mirror with the underlying host allocation. Views of the same block share the device pointer and the record of which copy is current.

```text
    output view ───┐
                   ├──► shared record ──► one GPU allocation
    input view ────┘         │
                             └──► which copy is current?
```

Sharing the record is just as important as sharing the pointer. Otherwise, a write through the output view could leave the input view believing it should upload an older CPU copy over the new result.

## Following one buffer through a run

I used two flags to track changes on the host and device. The following table describes the decisions they support. In this example Python replaces the entire input when it writes new data.

| Event | Where the latest data is | Transfer required |
|---|---|---|
| Python fills an input | CPU | None yet |
| A GPU operation first needs it | Both after upload | CPU to GPU |
| Convolution writes an intermediate | GPU | None |
| Pooling reads the same intermediate | GPU | None |
| Python inspects the intermediate | Both after download | GPU to CPU |
| Python inspects it again | Both | None |
| Python replaces the input | CPU | Upload on the next GPU use |

The native interface did not always distinguish inputs from outputs. After a call, I conservatively treated the buffers it touched as potentially modified on the GPU. This can cause an extra download if Python later inspects a read-only input. It still lets consecutive GPU operations share data without a round trip.

Here is the central logic in pseudocode. The checks run when a buffer crosses the interface, including for buffers that were created before the CUDA library was loaded.

```text
before_gpu_use(view):
    record = find_or_attach_mirror(view.backing_block)
    ensure_capacity_for_view(record, view)
    if host_has_newer_data(record):
        upload_valid_host_bytes(record)
        mark_copies_current(record)
    return record.device_pointer

after_gpu_call(touched_records):
    for record in touched_records:
        mark_device_as_potentially_newer(record)

before_cpu_read(view):
    record = lookup_mirror(view.backing_block)
    if device_has_newer_data(record):
        download_within_host_allocation(record)
        mark_copies_current(record)
```

Two details are easy to miss in a shorter version of this code.

**The size of a GPU allocation is not a safe download length.** A mirror can grow to accommodate the largest view. A download must also respect the actual capacity of the destination on the CPU. Writing past that boundary can corrupt an adjacent buffer and produce a failure several layers later.

**A new host write takes precedence over an older GPU result.** If Python has already supplied the next input, downloading the previous result into that block would discard the new data. The runtime checks for pending host changes before it downloads anything.

## What happens when the simulator reloads?

A short test that starts a process, runs a model and exits can hide a memory leak. In a longer session, the runtime may unload one simulator library and load another while the GPU context remains alive. Unloading the library can remove the only record of a device allocation without freeing the allocation itself.

I added an explicit cleanup step before unloading the library. It releases the mirrors and the library's temporary allocations, then invalidates the stored device pointers. A surviving view can attach to a new mirror the next time it is used.

The regression test runs a model, releases the device resources, repeats the release and runs the model again. The second release checks that cleanup is safe to repeat. The second run checks that the runtime can rebuild the state it just discarded.

## Correct results were the first milestone

I checked CPU and CUDA execution on the same model and compared output bytes against reference runs. I also checked that the packaged libraries exposed the expected functions. A passing test against a local build offers little assurance if users load a different binary.

The first performance measurements were less encouraging. On one small-image workload, the CUDA simulator took about **2.5 times as long as the CPU simulator**. Keeping intermediates on the GPU had removed one source of unnecessary work. It had left two others inside the native implementation.

[Part 2 follows the allocations and copies that made the GPU wait.]({{ site.baseurl }}/cuda-simulator-memory/)
