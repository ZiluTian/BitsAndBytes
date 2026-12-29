---
title: "From ecall to mret — Tracing a RISC-V Heap Request"
date: 2026-12-29 00:00:00 +0000
permalink: /riscv-ecall/
tags: [riscv, bare-metal, memory]
description: "Follow a heap request through ecall, the machine-mode trap handler and mret, and see why restoring one register can lose the result."
---

# From ecall to mret — Tracing a RISC-V Heap Request

Imagine stepping through `malloc(1024)` on a bare-metal board. The debugger lands in the exception handler. The cause register reads **11**. Did the allocator just crash?

On RISC-V, 11 means the CPU executed an **environment call** (`ecall`) in machine mode. The program deliberately triggered a synchronous exception to ask its execution environment for a service. On this board, firmware provides the service. The whole round trip stays in machine mode.

Let's trace one possible runtime design. All addresses are illustrative. The easiest way to see how the return path works is to ask for **zero bytes of growth** first.

## Where the allocator gets memory

An allocator can often satisfy a request from a free block it already manages. When it needs more space, a runtime that uses a contiguous heap can move the **program break**, the first address past the heap.

Suppose the linker places the start of the heap just after the zero-initialized data section (`.bss`). The runtime starts with the break at `0x20002000`. For this example, it uses a grow-only service with two operations.

| Request in `a0` | Action | Result in `a0` |
|---|---|---|
| `0` | Query the break | `0x20002000` |
| `0x20002400` | Grow by 1024 bytes | `0x20002400` |
| `0x20002200` | Ignore a request to shrink | `0x20002400` |

This distinction matters when reading a C library. A conventional `sbrk(increment)` takes a byte count and returns the **old** break on success. The raw `brk` service here takes an absolute address and returns the **resulting** break. A library wrapper can translate between them. Other bare-metal libraries call a local heap routine directly and skip the trap entirely.

## One instruction, two numbers

Here is the query in illustrative assembly.

```asm
li   a0, 0          # Query the current break
li   a7, 214        # Select brk in this runtime
ecall               # Suppose this is at 0x1008
mv   s1, a0         # Resume at 0x100c and keep the result
```

Notice that `ecall` has no operands. How does the CPU know we want memory?

It doesn't. **Hardware records why control transferred. Software decides what to do.** The CPU puts 11 in `mcause` because the call came from machine mode. The handler finds 214 in `a7` because the caller put it there. That service number is a software convention. A different runtime could use the same instruction with a different numbering scheme.

## Into the handler

When the CPU executes `ecall`, it records the address of the instruction itself (`0x1008`) in `mepc`, sets `mcause`, updates the trap state in `mstatus`, and transfers control to the base address configured in `mtvec`. Even in vectored mode, synchronous exceptions enter at the base.

The handler saves the registers it needs to preserve in a stack frame. It checks the cause, then dispatches on the service number. Here's the relevant path in pseudocode.

```text
if cause is an environment call from machine mode
    if saved.a7 == 214
        saved.a0 = request_break(saved.a0)
    else
        saved.a0 = -1
    mepc = mepc + 4
```

Other traps need their own handling. Advancing the return address by four works here because `ecall` is a 32-bit instruction, even on a CPU that supports compressed instructions.

## The register restore that can erase the answer

The handler can call an ordinary C function to look up the break. The RISC-V calling convention makes this convenient. The first argument arrives in `a0`, and the function returns its result in that same register.

Watch what happens to the query.

| Moment | Live `a0` | Saved `a0` on the stack |
|---|---|---|
| Just after saving registers | `0` | `0` |
| C helper returns | `0x20002000` | `0` |
| Handler writes the result into the frame | `0x20002000` | `0x20002000` |
| Handler restores registers | `0x20002000` | Frame released |

Skip the write into the frame and the restore puts zero right back into `a0`. The helper computed the correct answer, yet the caller sees zero.

A successful growth request can hide this bug. Ask for `0x20002400` and get exactly that address back. The input and output happen to match, so restoring the original argument looks correct. **A query makes a better first test of the return path.**

## Back to malloc

The C helper returns to the handler with an ordinary `ret`. The handler uses `mret` to restore the machine trap state and resume at the updated `mepc`. Leaving `mepc` at `0x1008` would execute the same `ecall` again.

At `0x100c`, the caller now has the current break. It can add `0x400` and issue a second call to request growth. If granted, the allocator gains the range `[0x20002000, 0x20002400)`. The returned break points just past that range. Handing it straight to the application would put the first write outside the new space.

The allocator chooses a block inside the memory it manages, accounts for alignment and metadata, and returns a usable pointer. In practice it may request more than 1024 bytes to accommodate those costs or future allocations.

One last debugging check is worth making. A helper that only advances a pointer can report success all the way into the stack. A bounded implementation needs to check address arithmetic and the usable RAM limit, reserve space for the stack and other regions, and let the allocator detect failed growth. A successful round trip through `ecall` tells you the handler answered. Whether the memory is safe to use depends on those checks.
