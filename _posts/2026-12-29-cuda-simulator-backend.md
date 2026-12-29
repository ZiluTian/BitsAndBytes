---
title: "Adding CUDA to a CPU Simulator Without Copying Every Layer Back"
date: 2026-12-29 03:00:00 +0000
permalink: /cuda-simulator-backend/
tags: [cuda, simulation, systems]
description: "Why a GPU pointer remained in use after the last Python view closed, and how a shared registry manages device memory across Python and C."
---

# Adding CUDA to a CPU Simulator Without Copying Every Layer Back

*Accelerating a neural network simulator · Part 1 of 2*

Consider two consecutive layers in a neural network. A convolution produces an image, and a pooling operation reduces its resolution. If both run on the GPU, the output of the first layer is already where the second layer needs it. Why send that image back to the CPU?

That question shaped how I added CUDA support to a simulator for a neural network accelerator. The simulator lets engineers check how a model will behave on the target hardware. A native library already provided CUDA implementations of the operations. My task was to make them available to a Python runtime that had always managed its data in CPU memory.

The hardest bug surfaced when the last Python object referring to a GPU buffer disappeared. The reference count reached zero, yet the simulator was about to use the buffer. Understanding how that could happen required following the same address through Python and C.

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

## What the reference counter measures

I kept a registry keyed by the starting address of each host block. Each entry holds a device pointer, its capacity, two flags that track changes to the data, and a reference counter called `refs`.

The counter answers a narrow question. **How many Python buffer views are attached to this entry?** Assigning a second Python variable to the same view leaves the count unchanged. Creating another view of the block increments it. Passing an existing view to ten operations also leaves the count unchanged.

Here is how two views share a single entry. The addresses are symbolic.

| Event | Attached views | `refs` | Device pointer in the registry |
|---|---|---:|---|
| Create output view A for host block H | A | 1 | P |
| Attach input view B to H | A, B | 2 | P |
| Use B in another operation | A, B | 2 | P |
| Close A | B | 1 | P |
| Close B | None | 0 | P |
| Attach a new view C to H | C | 1 | P |

The last two rows describe the decision that fixed the bug. To see why the registry retains P at zero, we need to look at what happened during a native call.

## How a C pointer outlived its Python wrapper

Python prepared an operation by filling a descriptor, a small structure containing the buffer address and information about its layout. The native C code copied the device address from that descriptor into the simulator's operation state. It used that address later, when the operation ran.

Copying a pointer in C copies a number. It creates no Python reference to the object that supplied the number. Python can therefore reclaim a temporary wrapper as soon as the last Python reference disappears, even while the C code still needs the address.

The failure occurred between setup and execution. The following trace isolates the case where a temporary view is the only attachment.

```text
Time    Python runtime                    Native C simulator

  1     Create temporary view
        Attach mirror P, refs = 1

  2     Pass descriptor to C  ──────────► Save P in operation state
                                          Return from setup

  3     Last Python reference disappears
        Finalizer closes the view
        refs = 0

  4                                       Read saved P
                                          Execute operation using P
```

In the original implementation, step 3 freed P. At step 4, the native runtime encountered a freed pointer while checking whether the address referred to device memory. This is a *use-after-free*. It can occur even on a single thread, before the GPU starts executing the operation.

Clearing the address in the Python descriptor could prevent that descriptor from being reused accidentally. It could do nothing to the copy C had already saved. Even keeping the wrapper alive until the setup function returned would leave the same gap between steps 2 and 4.

### Separating view lifetime from allocation lifetime

I gave the backend registry responsibility for retaining the device allocation. A view acquires an attachment when it binds to a block and gives up that attachment when it closes. The backend keeps the allocation available across calls, including the interval when no views are attached.

```text
attach(view, host_block):
    entry = registry.lookup(host_block.address)
    if entry is absent:
        entry = create_mirror(host_block, refs=0)
        registry.insert(host_block.address, entry)

    grow_if_needed(entry, view.byte_count)
    entry.refs += 1
    view.entry = entry
    view.descriptor.device_address = entry.pointer

close(view):
    if view.entry is absent:
        return
    view.entry.refs -= 1
    view.entry = empty
    view.descriptor.device_address = null
```

The view's finalizer calls the same close routine as an explicit release. Detaching the entry makes a second close harmless. When a view moves from host block H to block J, it closes its attachment to H before attaching to J. That keeps both counts accurate even if the Python object itself survives the change.

This approach trades memory for a simpler lifetime rule. The registry can retain an allocation long after its last Python view has gone away. Reclaiming it earlier would require evidence that every native consumer had finished with the address. For asynchronous GPU work, that would also mean establishing that the relevant operations had completed. The view count provides neither guarantee.

## When a larger view changes the device address

A shared record can stay alive while its device pointer changes. Suppose A attaches to a 4 KiB mirror at P. Later, B requests 8 KiB for the same host block. The backend allocates Q, copies the existing 4 KiB from P to Q on the GPU, then updates the shared entry.

```text
                         Before growth       After growth
    Shared entry              P                   Q
    A's cached address        P                   P
    B's cached address        —                   Q
```

A still holds P in its descriptor. Before passing A to the next operator, the runtime reloads the address from the shared entry. The next call therefore sees Q. A pointer already copied into C remains P, which is why the growth path also avoids freeing the previous allocation immediately.

This distinction matters for memory accounting. The registry tracks the current pointer Q. Counting registry entries cannot tell us how much memory earlier allocations such as P still occupy. I return to that limitation below.

## Keeping the two copies consistent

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
    if view has no entry or its device pointer was invalidated:
        attach(view, view.backing_block)
    record = view.entry
    if host_has_newer_data(record):
        upload_valid_host_bytes(record)
        mark_copies_current(record)
    view.descriptor.device_address = record.pointer
    return view.descriptor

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

**A new host write takes precedence over an older GPU result.** If Python has already supplied the next input, downloading the previous result into that block would discard the new data. This is especially important when the CPU allocator reuses a block at the same address. The registry may find the old mirror even though the block now contains a different input. The host write marks the CPU copy as newer and clears the flag that would otherwise trigger a download. The next GPU operation uploads the new bytes.

The reference count alone cannot distinguish these cases. A new view at the same address might be reading a result just produced by the GPU, or it might be supplying a new input. The write notification tells the runtime which case it is.

## What happens when the simulator reloads?

A short test that starts a process, runs a model and exits can hide a memory leak. In a longer session, the runtime may unload one simulator library and load another while the GPU context remains alive. Unloading the library can remove the only record of a device allocation without freeing the allocation itself.

I moved reclamation of the registered mirrors to library teardown. This is a point at which the caller must have finished using the native operation state. Any results needed on the CPU must already have been downloaded. Cleanup discards device-only data.

```text
unload_backend():
    for entry in registry:
        release_device_block(entry.pointer)
        entry.pointer = null
        clear_data_flags(entry)
    registry.clear()
    release_scratchpads_and_idle_pool_blocks()
    unload_native_library()
```

A Python view can also outlive the C library. Clearing the pointer in the shared entry lets surviving views detect that their old attachment is unusable. On the next run, they attach to the newly loaded backend before passing a descriptor to C.

The regression test runs a model, releases the device resources, repeats the release and runs the model again. This checks that cleanup can run twice and that a subsequent run can rebuild the required state.

**One limitation remains in the growth path.** When a mirror grows from P to Q, the registry replaces P without keeping a separate list of superseded addresses. The teardown loop can release Q, but it cannot recover P from that entry. The allocation pool also leaves blocks that it regards as still in use alone. An empty registry therefore does not prove that every allocation has been reclaimed. A more complete design would track superseded blocks until a point where native and GPU work using them is known to have finished.

## Correct results were the first milestone

I checked CPU and CUDA execution on the same model and compared output bytes against reference runs. I also checked that the packaged libraries exposed the expected functions. A passing test against a local build offers little assurance if users load a different binary.

The first performance measurements were less encouraging. On one small-image workload, the CUDA simulator took about **2.5 times as long as the CPU simulator**. Keeping intermediates on the GPU had removed one source of unnecessary work. It had left two others inside the native implementation.

[Part 2 follows the allocations and copies that made the GPU wait.]({{ site.baseurl }}/cuda-simulator-memory/)
