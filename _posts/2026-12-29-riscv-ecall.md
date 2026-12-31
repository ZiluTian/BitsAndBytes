---
title: "From ecall to mret — Tracing a RISC-V Heap Request"
date: 2026-12-29 00:00:00 +0000
permalink: /riscv-ecall/
tags: [riscv, bare-metal, memory]
description: "Follow a heap request through ecall, the machine-mode trap handler and mret, and see why restoring one register can lose the result."
---

# From ecall to mret — Tracing a RISC-V Heap Request
{:.no_toc}

**On this page**

* placeholder
{:toc}

Imagine stepping through `malloc(1024)` on a bare-metal board. The debugger lands in the exception handler. The cause register reads **11**. Did the allocator just crash?

On RISC-V, 11 means the CPU executed an **environment call** (`ecall`) in machine mode. The program deliberately triggered a synchronous exception to ask its execution environment for a service. On an SoC board running bare-metal code, firmware can provide that service. The whole round trip stays in machine mode.

Let's trace one possible runtime design. All addresses are illustrative. The easiest way to see how the return path works is to ask for **zero bytes of growth** first.

## The whole trip at a glance

Read down the diagram. The left column shows who controls each step. The indented branch is the fast path that skips the exception handler entirely.

```text
Application    p = malloc(1024)
                  │
Allocator      Is there a free block that fits?
                  ├─ yes ──► split or reuse it, return p
                  │ no
                  ▼
C library      Ask for more heap space
                  │
               Query the current end, then request
               a new end. Each call takes this path.
                  │
               a0 = 0 or desired end
               a7 = 214 (brk)
               ecall
                  │
                  ▼
CPU            mcause ← 11
               mepc   ← address of ecall
               PC     ← trap vector base
                  │
                  ▼
Firmware       Save registers on the stack
               Check mcause, then a7
                  │
                  ├─► Call heap helper with a0
                  │   Read or advance the heap end
                  ◄── ret with resulting end in a0
                  │
               Replace saved a0 with the result
               Advance mepc by 4
               Restore registers and execute mret
                  │
                  ▼
C library      Resume just after ecall
               Read the resulting end from a0
                  │
Allocator      After growth, carve out a block
                  │
Application    p now points to usable memory
```

There are two returns inside each trip. The helper returns **to firmware**. Firmware returns **to the interrupted library code**. Keeping those destinations separate explains why we need both `ret` and `mret`.

## Where the allocator gets memory

An allocator can often satisfy a request from a free block it already manages. When it needs more space, a runtime that uses a contiguous heap can move the **program break**, the first address past the heap.

Suppose the linker places the start of the heap just after the zero-initialized data section (`.bss`). The runtime starts with the break at `0x20002000`. For this example, it uses a grow-only service with two operations.

| Request in `a0` | Action | Result in `a0` |
|---|---|---|
| `0` | Query the break | `0x20002000` |
| `0x20002400` | Grow by 1024 bytes | `0x20002400` |
| `0x20002200` | Ignore a request to shrink | `0x20002400` |

This distinction matters when reading a C library. A conventional `sbrk(increment)` takes a byte count and returns the **old** break on success. The raw `brk` service here takes an absolute address and returns the **resulting** break. A library wrapper can translate between them. Other bare-metal libraries call a local heap routine directly and skip the trap entirely.

### Translating a size into an address

Here is a simplified wrapper for a single-threaded runtime. Each `raw_brk` below executes one `ecall`. A runtime that caches the break may skip the query.

```text
grow_heap(byte_count):
    old_end = raw_brk(0)
    if byte_count > MAX_ADDRESS - old_end:
        return FAILURE

    target = old_end + byte_count
    actual = raw_brk(target)
    if actual != target:
        return FAILURE

    return old_end
```

For a growth request of 1024 bytes, the wrapper adds `0x400` to the address it got from the query.

```text
                     newly acquired bytes
                    ┌────────────────────┐
    existing heap   │                    │   unused RAM
────────────────────┴────────────────────┴──────────────
               0x20002000           0x20002400
                 old_end               target
                wrapper returns       service returns
```

The last byte acquired is at `0x200023ff`. This is why the two layers return different pointers. The allocator needs the start of the added space, while the service reports where the heap now ends.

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

| Register | Who sets it on this path? | What it tells us |
|---|---|---|
| `a0` | Caller, then helper | Argument on entry and result on return |
| `a7` | Caller | Which service the caller wants |
| `mcause` | CPU | What triggered the trap |
| `mepc` | CPU, then handler | Where the trap occurred and where to resume |
| `mtvec` | Startup firmware | Where the CPU should enter the machine trap handler |
| `ra` | Ordinary call instruction | Where the helper should return inside the handler |

The cause also tells us where the call originated. An environment call from user mode has cause 8, from supervisor mode 9, and from machine mode 11. A handler that checks specifically for 11 assumes the caller already runs in machine mode.

## Into the handler

When the CPU executes `ecall`, it records the address of the instruction itself (`0x1008`) in `mepc`, sets `mcause`, updates the trap state in `mstatus`, and transfers control to the base address configured in `mtvec`. Even in vectored mode, synchronous exceptions enter at the base.

### Who saves the registers?

The CPU records the trap state in special registers. Firmware still has to protect the general-purpose registers it will overwrite. For example, calling a C helper overwrites `ra`, which may still hold the library routine's own return address. Losing that address can cause a crash long after the heap request appears to succeed.

In this example the trap vector branches to a common entry point. It moves the stack pointer down, stores registers in the newly reserved space, and treats those slots as a **trap frame**.

```text
higher addresses
    library stack
    ─────────────────────  sp before trap entry code
    saved ra
    saved temporary registers
    saved a0               ← result goes here
    saved a1 through a7
    other saved state
    ─────────────────────  sp after reserving frame
    space for helper calls
lower addresses
```

### Dispatching the request

The handler first distinguishes an asynchronous interrupt from a synchronous exception. For a synchronous exception, it checks the cause before interpreting any argument registers. An illegal instruction could also occur while `a7` happens to contain 214.

```text
trap_entry():
    frame = save_registers()
    cause = read(mcause)

    if cause.interrupt:
        dispatch_interrupt_and_return(frame)
    else if cause.code != MACHINE_ECALL:
        report_fault_and_halt(cause, read(mepc))
    else:
        if frame.a7 == BRK:
            frame.a0 = request_break(frame.a0)
        else:
            frame.a0 = -1       # unsupported service here

        write(mepc, read(mepc) + 4)
        restore_registers(frame)
        mret
```

The unsupported-service result and fault policy are choices made by this example firmware. The instruction set defines how to enter the trap. It leaves service dispatch and error reporting to software.

### What the heap helper actually changes

The firmware needs one persistent address. A linker symbol marks the first available byte after static storage. Taking the symbol's address gives the initial break without reading the contents of that byte.

```text
persistent current_end = UNINITIALIZED

request_break(desired_end):
    if current_end is UNINITIALIZED:
        current_end = address_of(heap_start_symbol)

    if desired_end != 0 and desired_end > current_end:
        current_end = desired_end

    return current_end
```

On the first query, initialization runs and the growth condition fails. On the next request, the larger address replaces the saved boundary. No buffer is cleared or copied. A later `free(p)` can still make a block available for reuse inside the allocator even though this helper never moves the break backward.

This minimal example deliberately leaves out a capacity check. A bounded service would reject a target above its heap limit before changing `current_end`. Returning the unchanged break on failure lets the wrapper detect the mismatch.

## The same design in real firmware

The pseudocode above mirrors a real trap handler from a bare-metal NPU firmware: an assembly entry (`exception_hdlr.S`) plus two C helpers (`exception.c`). Its dispatch is terser than the pseudocode, because the firmware refuses to do anything it cannot handle:

```asm
    csrr    a5, mcause
    bltz    a5, _halt_riscv             /* interrupt: stop */
    li      a6, 11
    bne     a5, a6, _print_exception    /* not an M-mode ecall: report, then stop */
    li      a4, SYS_brk                 /* 214 */
    bne     a4, a7, _unhandle_ecall     /* ecall, but not brk: return -1 */
    jal     lc_sbrk
    sw      a0, 164(sp)                 /* result into the saved a0 slot */
    j       _mse_exit
```

The register saves that precede this are the 192-byte trap frame from above. Each branch is one of the pseudocode's exits, with the firmware's own policy choices:

| Condition | What the real handler does |
|---|---|
| Interrupt (top bit of `mcause`) | Stops in an `ebreak` loop. This entry does not dispatch interrupts |
| Synchronous exception other than an M-mode `ecall` | Calls `mse_print`, then stops |
| `ecall` with `a7` other than 214 | Stores `-1` into the saved `a0` slot and resumes after the `ecall` |
| `ecall` with `a7` equal to 214 | Calls `lc_sbrk` and stores its return value into the saved `a0` slot |

The last two rows are the write-the-result-into-the-frame step. The next section shows why that one store is load-bearing. On the way out, the handler advances `mepc` by inspecting the trapped instruction instead of blindly adding four — that rule gets its own section below.

### The heap helper, verbatim

```c
extern char _end[];    /* _end is set in the linker script */
static char *heap_ptr;

char *lc_sbrk(char *heap_end)
{
    if (!heap_ptr)
        heap_ptr = (char *)&_end;

    if (heap_end && (heap_end > heap_ptr))
        heap_ptr = heap_end;

    return heap_ptr;
}
```

This is `request_break` line for line: one persistent address, initialized on first use, grown only when the request is larger — and, like the pseudocode, no check against the end of RAM. Two declarations in these few lines deserve a closer look.

**`_end` is declared as an array because it is an address, not a pointer.** In the linker script, `_end` is a bare assignment:

```text
_end = .;
```

`.` is the linker's location counter, so `_end` is an absolute symbol whose value is the address of the first free byte after `.bss`. No storage is allocated for the symbol, and nothing lives at that address. The C declaration has to say the same thing: `extern char _end[]` declares an array object *starting at* that address, so the symbol's value is the array's address. Using `_end` — or taking `&_end` — yields the address itself, with no memory access. The cast to `char *` just renames the pointer-to-array type `char (*)[]` as a plain `char *`. Same value, different type name.

`extern char *_end;` would assert something else: that a `char *` is *stored at* that address. Every use of `_end` would then emit a load from the first heap byte — uninitialized, possibly unmapped — and the garbage (or fault) would become the start of the heap. The array form is the standard idiom for linker symbols (`_end`, `_stack`, `_etext`): declare an object, take its address.

**`heap_ptr` is `char *`, not `int *`, because the heap is byte-addressed.** `brk` arguments and results are byte addresses, and `char` is the only C type guaranteed to be exactly one byte. A `char *` therefore moves and compares in bytes: `heap_ptr + 1` advances one byte, where an `int *` would advance four on a 32-bit target, and `heap_end > heap_ptr` compares addresses directly. It also implies no alignment: heap blocks can start at any offset and hold any type, so the heap cursor needs the same assumption-free view `malloc` gives with `void *`. A sized pointer type would force casts at every step and imply an alignment the heap end does not have.

### The printer for everything else

The report-then-stop branch is not silent. The handler loads `mcause` into `a0` and `mepc` into `a1` and calls one more C helper:

```c
void mse_print(uint_xlen_t m_cause, uint_xlen_t m_epc)
{
    if ((m_cause & MCAUSE_INTERRUPT_BIT_MASK) == 0) {
        uaprint("Exception: code = %u, location = 0x%lx\n", m_cause, m_epc);
    }
}
```

That is the whole function. `MCAUSE_INTERRUPT_BIT_MASK` is the top bit of `mcause` — the same bit the handler already tested with `bltz`. The test inside `mse_print` is defensive: on this path the bit is always clear, but the function refuses to label an interrupt as an exception. The two print macros are build variants: `uaprint` writes to the board's UART, and emulator builds route the same message to the host console instead.

When this firmware hits something unhandled — an illegal instruction, a misaligned load — the last line on the serial port is:

```text
Exception: code = 2, location = 0x8001234
```

Cause code and faulting address: two numbers, no registers, no stack trace, and then the `ebreak` stop loop. For firmware this small, that is enough to find the faulting instruction in a disassembly.

### Why the helpers carry a section attribute

Both C helpers are declared with a suffix the pseudocode never mentioned:

```c
char *lc_sbrk(char *heap_end) __attribute__ ((section (".text.excep")));
void mse_print(uint_xlen_t m_cause, uint_xlen_t m_epc) __attribute__ ((section (".text.excep")));
```

`__attribute__` attaches metadata to a declaration for the compiler. The `section` attribute says: emit this function's code into a named linker section instead of the default `.text`. The assembly file does the same for itself — its first line is `.section .text.excep` — and the linker script collects the section in one piece:

```text
.text :
{
    *(.text.ivec)     /* trap vector       */
    *(.text.start)    /* startup code      */
    *(.text.excep)    /* handler + helpers */
    ...
}
```

The effect is layout, not behavior: the trap vector, the handler, and every C function it can reach land contiguously at the front of the code region, in an order the linker script fixes. The exception path is the one piece of firmware that has to work no matter what state the rest of the system is in. Giving it a fixed, contiguous home is cheap insurance.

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

## Why the handler adds four

Suppose the helper has finished and the saved result is correct. There is still one way to get stuck.

```text
0x1008    ecall          ◄── mepc on trap entry
0x100c    mv s1, a0      ◄── where we want to resume
```

An ordinary call records the address *after* the call in `ra`. A synchronous environment call records the address *of* the trapping instruction in `mepc`. If the handler leaves that value alone, `mret` lands on the same `ecall` and the debugger keeps visiting the handler.

RISC-V code can mix 16-bit compressed instructions and 32-bit instructions. A handler that needs to skip either width can inspect the low two bits of the instruction at `mepc`. For those two widths, a low pair of `11` selects four bytes and any other pair selects two. Here we already know the instruction is `ecall`, which always occupies four bytes. We can advance directly to `0x100c`. Applying that rule to every trap would be a mistake. An interrupt, for instance, needs to resume without skipping the interrupted program's next instruction.

## Back to malloc

The handler reloads the saved registers, releases the trap frame by moving the stack pointer back up, and executes `mret`. The CPU restores the previous privilege level and interrupt-enable state from `mstatus` and resumes at the updated `mepc`.

At `0x100c`, the caller now has the current break. It can add `0x400` and issue a second call to request growth. If granted, the allocator gains the range `[0x20002000, 0x20002400)`. The returned break points just past that range. Handing it straight to the application would put the first write outside the new space.

The allocator chooses a block inside the memory it manages, accounts for alignment and metadata, and returns a usable pointer. In practice it may request more than 1024 bytes to accommodate those costs or future allocations.

One last debugging check is worth making. A helper that only advances a pointer can report success all the way into the stack. A bounded implementation needs to check address arithmetic and the usable RAM limit, reserve space for the stack and other regions, and let the allocator detect failed growth. A successful round trip through `ecall` tells you the handler answered. Whether the memory is safe to use depends on those checks.
