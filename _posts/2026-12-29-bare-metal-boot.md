---
title: "Where Did fence.i Go? From Source Code to main on Bare Metal"
date: 2026-12-29 00:00:00 +0000
author: zilu.tian@uzh.ch
permalink: /bare-metal-boot/
tags: [riscv, bare-metal, firmware]
description: "Trace a missing instruction through the linker, a download tool, a four-instruction boot stub, the trap table and the clock circuit that gets the CPU up to speed."
---

# Where Did fence.i Go? From Source Code to main on Bare Metal

*By zilu.tian@uzh.ch*

The CPU is supposed to execute `fence.i` before it enters my freshly downloaded firmware. I disassemble the entire executable and search for the instruction. Nothing. Did the linker throw it away?

Here's a clue. I can change the first instruction the CPU executes **without rebuilding the firmware**. The download tool gets a turn after the linker finishes.

Let's follow one boot from source files to `main()`. We'll use a fictional 32-bit RISC-V system with executable RAM, a host that can set the initial program counter, and a CPU that supports instruction fences and vectored machine traps. All memory locations are symbolic. The assembly illustrates the instructions involved, and the build, loader and clock routines are pseudocode.

## Two programs arrive in RAM

Read the left column first. Then follow the arrow from the firmware's entry symbol over to the right.

```text
Build host                                  Download host

vectors.S  startup.S  traps.S  app.c
    │          │         │       │
    └──── assemble and compile ──┘
                  │
              object files
                  │
layout.ld ───► linker
                  │
             firmware.elf ── reset symbol ──► generate jump stub
                  │                                  │
           extract load image                        │
                  │                                  │
             firmware.bin                       stub bytes
                  │                                  │
                  └────────── write both to RAM ─────┘
                                      │
                           start CPU at the stub
                                      │
                     fence.i → reset vector → _start
                                      │
                     runtime → traps → clocks → main
```

The stub is a tiny second program. It can live after the firmware in memory and execute first. To see why the loader needs a symbol from the build, let's work out what “the start” means.

## What the linker knows

Suppose the assembler sees `j _start` in one file and the label `_start:` in another. It can identify the destination by name, but the distance between those instructions depends on where the linker puts the files' code.

```asm
# vectors.S
.section .text.reset, "ax"
.global reset_vector
reset_vector:
    j _start

# startup.S
.section .text.start, "ax"
.global _start
_start:
    la sp, stack_top
```

`.section` groups bytes for the linker. `.global` makes a symbol visible across object files. Here startup defines and exports `_start`. The reference in vectors can remain undefined until link time. Writing `.global _start` there too is optional. You can see the difference with `nm` — look for `U` in the referring object and `T` in the object defining the code.

Here's a simplified linker script for a program that runs entirely in RAM.

```text
ENTRY(_start)
MEMORY { ram (rwx) : ORIGIN = APP_BASE, LENGTH = APP_CAPACITY }

SECTIONS {
    .text : {
        KEEP(*(.text.reset))
        *(.text.start)
        KEEP(*(.text.vectors))
        *(.text .text.*)
    } > ram
    .rodata : { *(.rodata .rodata.*) } > ram
    .data   : { *(.data .data.*) } > ram
    .bss (NOLOAD) : {
        bss_begin = .;
        *(.bss .bss.*) *(COMMON)
        bss_end = .;
    } > ram
    stack_top = ORIGIN(ram) + LENGTH(ram);
    ASSERT(bss_end <= stack_top - STACK_RESERVE, "RAM overflow")
}
```

The first star in `*(.text.reset)` means “from any input object.” The order puts the reset jump ahead of startup code. `KEEP` preserves sections that hardware can enter even if the linker finds no ordinary call to them. The dot in `bss_begin = .` records the current address.

The build might look like this, with the memory constants supplied by the build configuration.

```python
objects = assemble(["vectors.S", "startup.S", "traps.S"])
objects += compile(["clock.c", "app.c"])
elf = link(objects, script="layout.ld", defines=memory_constants,
           standard_startup=False, discard_unused_sections=True,
           map_file="firmware.map")
image = extract_flat_binary(elf)
manifest = {
    "load_at": lowest_load_address(elf),
    "jump_to": symbol(elf, "reset_vector"),
    "reserved": runtime_regions(elf, memory_constants)
}
save(image, manifest)
```

An ELF file carries addresses, an entry point and, before stripping, symbols. A flat binary is just bytes. Our loader keeps a small manifest so it can answer three different questions.

| Question | Answer in this example |
|---|---|
| Where does byte zero of the image go? | The lowest address of the extracted loadable contents |
| Where would a loader honoring the ELF entry start? | `_start`, from `ENTRY(_start)` |
| Where does the CPU actually begin this download? | The stub, which jumps to `reset_vector`, which jumps to `_start` |

The reset jump and ELF entry can lead to the same startup code by different routes. A raw download tool has to choose that route explicitly.

## Why the host can't just append 16 bytes

Imagine the file ends immediately after an initialized variable, `int retries = 3`. The next variable is `int results[1024]`. It needs space at runtime, but the file doesn't need to carry thousands of zero bytes. Startup will clear that space in `.bss`.

Now try placing the stub at `align_up(load_at + file_size, alignment)`. You might have just put executable code inside `results`. Alignment tells you where a boundary falls. It says nothing about who owns the bytes.

We'll reserve a separate executable scratch range for the stub. Here's the complete host-side handoff for this design.

```python
hold_cpu()
image, info = read_build_outputs()
stub = make_stub(info.jump_to)
slot = aligned_start(reserved_executable_scratch)
require(fits(slot, stub, reserved_executable_scratch))
require(disjoint(range_of(slot, stub), info.reserved))
require(valid_image_and_entry(image, info))

write_memory(info.load_at, image)
write_memory(slot, stub)
wait_for_transfers_to_finish()
make_external_writes_visible_to_cpu()
ensure_first_fetch_is_fresh(slot)
set_initial_pc(slot)
release_cpu()
```

Those last operations depend on the platform. A download interface may acknowledge a transfer before all writes have reached memory. A CPU may also have cached code at the stub address from a previous run. The boot protocol needs a way to fetch the stub reliably, such as a documented reset guarantee or a coherent loading mechanism. **The stub cannot fix a stale copy of its own first instruction before it runs.**

## Four instructions, including one that sometimes does nothing

For an aligned address that fits in 32 bits, the host can generate the stub directly.

```python
def make_stub(target):
    low = sign_extend(target & 0xfff, bits=12)
    high = ((target - low) >> 12) & 0xfffff
    return encode_four_32_bit_instructions([
        LUI(a0, high),
        ADDI(a0, a0, low),
        FENCE_I(),
        JALR(ra, a0, 0)
    ])
```

`lui` places 20 bits above 12 zero bits. `addi` supplies the signed remainder. Try three offsets from a fictional page boundary `P`, a multiple of 4096.

| Target | Value after `lui` | What `addi` adds |
|---|---|---|
| `P` | `P` | 0 |
| `P + 36` | `P` | 36 |
| `P + 4092` | `P + 4096` | −4 |

That last row explains why simply splitting the address into two unsigned pieces fails. The largest positive 12-bit signed immediate is 2047. To land four bytes before the next page, start at the next page and step back four bytes.

For the first row, `addi a0, a0, 0` changes nothing. We could omit it. Keeping it gives the host a fixed 16-byte template for every entry address.

Now imagine replacing version A of a program with version B at the same address. A debugger reads B from RAM, but the CPU may still have instructions from A ready to execute. Once the new bytes are visible to the executing core, [RISC-V's instruction fence](https://docs.riscv.org/reference/isa/unpriv/zifencei.html) synchronizes subsequent instruction fetches on that core. The implementation decides how much cached or prefetched state to discard. Other cores need their own synchronization.

Finally, `jalr ra, 0(a0)` transfers control and saves the address following the stub in `ra`. There's no useful continuation there. Startup must handle a return from `main` itself. A one-way stub could equally use `jalr zero, 0(a0)` to discard the link.

## Why are there so many breakpoints before main?

Once the reset jump reaches `_start`, the CPU needs a stack and a place to send traps. Here's one possible startup sequence. The early steps run in assembly before ordinary C functions can rely on initialized memory.

```python
disable_interrupts()
sp = stack_top
initialize_abi_registers()
install_early_trap_handler()
# Initialized data already arrived at its runtime address in RAM.
zero_bytes(bss_begin, bss_end)
set_mtvec(trap_table, mode=VECTORED)
configure_clocks()
initialize_devices_and_clear_pending_interrupts()
enable_only_handled_interrupts()
run_constructors()
exit_to_monitor_or_halt(main())
```

The linker supplies `stack_top`, `bss_begin` and `bss_end`. Loading the address of `stack_top` sets the stack pointer. Reading a word from that address would be a very different operation. On a system that stores initialized data in read-only memory, startup would also copy `.data` to RAM.

Now look at the beginning of a separate, suitably aligned machine trap table.

```asm
.section .text.vectors, "ax"
.option push
.option norvc
trap_table:
    j exception_entry       # base, also used by synchronous traps
    ebreak                  # slot 1
    ebreak                  # slot 2
    ebreak                  # slot 3
    ebreak                  # slot 4
    ebreak                  # slot 5
    ebreak                  # slot 6
    j timer_entry           # slot 7
    # Further slots omitted
.option pop
```

Why keep six unused instructions? In [machine vectored mode](https://docs.riscv.org/reference/isa/priv/machine.html), interrupt cause 7 sends the CPU to `base + 4 × 7`. Delete one slot and the timer jump moves four bytes too early. `.option norvc` prevents compressed encodings from shrinking these instructions. `push` saves the assembler settings and `pop` restores them afterward.

An interrupt can arrive while unrelated code is running. A **synchronous exception** arises from the instruction being executed. The distinction changes where the CPU goes, even when the numeric cause is identical.

| Event taken in machine mode | Destination in vectored mode |
|---|---|
| Machine software interrupt, cause 3 | `base + 12` |
| Breakpoint exception, cause 3 | `base` |

Suppose that software interrupt reaches slot 3. The CPU executes `ebreak`. Depending on debug configuration, it may enter debug mode or raise a breakpoint exception. In the second case, the CPU lands at the base and jumps to `exception_entry`. A debugger may now show a breakpoint even though an interrupt started the whole sequence.

There's a cost. The second trap can overwrite the original cause and saved program counter in `mcause` and `mepc`. A jump to a shared diagnostic handler can preserve those clues before anything else traps. And if a slot has a real service routine, jump directly to it. A comment naming an interrupt doesn't define a handler.

You may also see breakpoints **between** the reset jump and the trap table. Check where `mtvec` actually points before counting slots. Bytes before that base can simply be padding. The reset jump skips them.

## How does a slow clock get the CPU this far?

We just called `configure_clocks()` from code that was already executing. The CPU must have a working clock to run that function. In this example it starts on a stable reference source and switches later.

A phase-locked loop (PLL) uses a local oscillator powered by the chip's supply. The reference provides timing. The trick that makes multiplication possible is to **divide the signal on the way back**.

```text
reference → pre-divider → phase detector → filter → oscillator → output divider → CPU
                               ↑                        │
                               └── feedback divider ────┘
```

Take a fictional 10 MHz reference, a unity pre-divider and a feedback divisor of 30. At 240 MHz, the oscillator feeds back 8 MHz. The detector sees the feedback falling behind, and the loop speeds up the oscillator. At 330 MHz the feedback is 11 MHz, so the correction goes the other way.

At lock, the feedback tracks the reference with a stable phase relationship. For this simple integer PLL,

```text
oscillator / 30 = 10 MHz
oscillator      = 300 MHz
CPU clock       = 300 MHz / 5 = 60 MHz
second output   = 300 MHz / 6 = 50 MHz
```

One oscillator can supply several consumers. Changing a post-divider changes one output. Changing the feedback ratio affects them all. These numbers illustrate the arithmetic only. Real oscillators have operating limits, and a divider field may encode a ratio of five as four.

## How does software know the PLL has settled?

A lock detector observes the loop. One possible detector counts consecutive reference cycles with phase error inside a tolerance. The actual test varies. Firmware usually reads a status flag instead of measuring every edge itself.

```python
def configure_clocks():
    select_known_good_reference()
    wait_for_switch_or_fail()
    gate_pll_outputs()
    hold_pll_and_dividers_in_reset()
    program_validated_ratios(pre=1, feedback=30, outputs=[5, 6])
    release_pll()
    wait_required_settling_interval()
    release_detector_and_dividers()

    deadline = independent_timer.now() + lock_timeout
    while not pll_reports_lock():
        if independent_timer.now() >= deadline:
            record_clock_failure()
            halt_on_reference_clock()

    prepare_consumers_for_new_frequency()
    enable_pll_outputs()
    select_cpu_source(first_pll_output)
    wait_for_switch_or_fail()
    update_timekeeping_and_peripheral_dividers()
```

The delay lets the circuit settle. The flag tells us the detector's verdict. A third check confirms the clock selector actually switched. A locked PLL can be running perfectly while the CPU continues on the slow reference.

There's a small trap in the timeout. If the timer runs from the very PLL we're waiting for, a failed PLL can freeze the timeout too. That's why the example uses an independent time source.

## Finding the missing instruction

If I had a debugger and one boot to trace, I'd stop at four places.

1. **Before release**, read the configured initial PC and disassemble four instructions there. Compare the bytes with the host's generated stub.
2. **At the indirect jump**, compare `a0` with `reset_vector` in the link map. Check the ELF entry separately with `readelf -h`.
3. **At startup**, compare `sp` with `stack_top`. After clearing BSS, inspect a zero-initialized variable. Check the trap table address and mode in `mtvec`.
4. **Before main**, read both the PLL lock flag and the selected CPU clock source. If timing is still wrong, check the output divider against an independent time reference.

The first stop resolves the original mystery. The firmware disassembly was complete. The first four instructions came from the download tool.

Once startup hands control to the application, the trap table stays in use. [Tracing a heap request through ecall and mret]({{ '/riscv-ecall/' | relative_url }}) follows what happens when the running program deliberately takes a synchronous exception.
