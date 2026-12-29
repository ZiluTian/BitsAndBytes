---
title: "Firmware programming on RISC-V"
date: 2026-12-29 00:00:00 +0000
permalink: /bare-metal-boot/
tags: [riscv, bare-metal, firmware]
description: "Build a timer-driven RISC-V program from reset to main. Set up RAM, handle interrupts, configure a PLL, link the image and test it after download."
---

# Firmware programming on RISC-V

What has to work before a bare-metal C program can count one second? Let's write a program that increments a counter every millisecond and reports it once a second. It's small enough to follow all the way from the first instruction to the first timer interrupt.

We'll use a fictional single-core, 32-bit RISC-V system running in machine mode. It has executable RAM, a timer, a programmable clock and a host that can set the initial program counter. Memory locations are symbolic. The snippets mix assembly with pseudocode so we can follow the design without a particular board or toolchain.

## Start with the application

```c
volatile uint32_t ticks;                 // .bss
volatile uint32_t report_every = 1000;   // .data

void main(void) {
    uint32_t last = 0;
    for (;;) {
        uint32_t now = ticks;
        if (now - last >= report_every) {
            last = now;
            report(now);
        }
        wait_for_interrupt();
    }
}
```

The timer handler will increment `ticks`. The main loop reads it once per iteration so the comparison and the report use the same sample. Here we assume naturally aligned, single-word accesses and one writer. `volatile` makes the compiler perform the reads. It doesn't make a multi-instruction update atomic.

Before this loop can work, `ticks` must start at zero, `report_every` must contain 1000, and the processor must know where to go when the timer fires. We also need to know how many timer cycles make a millisecond. Let's set up each piece.

## Enter through the reset vector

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

## Prepare the C runtime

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
run_constructors()
configure_periodic_timer(period_us=1000)
clear_pending_timer_interrupt()
enable_machine_timer_and_global_interrupts()
call_main()
halt_if_main_returns()
```

The linker supplies `stack_top`, `bss_begin` and `bss_end`. Loading the address of `stack_top` sets the stack pointer. Reading a word from that address would be a very different operation. On a system that stores initialized data in read-only memory, startup would also copy `.data` to RAM.

In our program the loader supplies the bytes for `report_every`, while the zeroing loop initializes `ticks`. A warm restart is a useful test here. If RAM retains the previous count, skipping that loop can make the first report arrive immediately.

## Route the timer interrupt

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

What goes at `timer_entry`? An interrupt can arrive halfway through a calculation, so the handler has to preserve the registers it changes. A typical assembly wrapper saves the interrupted context before calling C.

```python
timer_entry:
    save_interrupted_registers()
    acknowledge_and_schedule_next_tick()
    ticks = ticks + 1
    restore_interrupted_registers()
    mret()
```

The timer driver must clear the condition that raised the interrupt. Otherwise the CPU can immediately re-enter the handler. For an ordinary timer interrupt, leave the saved return PC alone. `mret` uses it to resume the interrupted program.

## Choose a clock for the timer

How can the CPU run `configure_clocks()` before we have configured its clock? The CPU must have a working clock to run that function. In this example it starts on a stable reference source and switches later.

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

### Wait for PLL lock before switching sources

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

Suppose our timer takes the 60 MHz CPU clock through a divide-by-six prescaler. That gives us 10 million timer cycles per second, or 10,000 per millisecond.

```python
timer_hz = selected_source_hz / prescaler
period_cycles = timer_hz / 1000
require(period_cycles_is_exact_and_representable())
program_periodic_timer(period_cycles)
```

If the CPU switches clocks while the timer stays on its original source, use the timer's actual input frequency in that calculation. A steady stream of interrupts at the wrong rate is a good reason to check the clock selection.

## Link the firmware and produce the download image

We now have code in several files and references to symbols like `stack_top` that none of them define. The linker script assigns addresses to the code and data and supplies those missing symbols.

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

At this point the build and the download meet. In this design the host also generates a short program called a **jump stub**. It synchronizes instruction fetching before jumping to the reset vector.

```text
Build host                                  Download host

vectors.S  startup.S  traps.S  clock.c  app.c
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

## Download the image and set the boot address

The stub takes 16 bytes. Could we just append it to the image? Consider our two globals. The file carries the initial value of `report_every`, but `ticks` occupies RAM even though its zero value needs no space in the file.

Now try placing the stub at `align_up(load_at + file_size, alignment)`. You might have just put executable code over live runtime storage. Alignment tells you where a boundary falls. It says nothing about who owns the bytes.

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

### What the CPU executes first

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

This explains why searching the firmware disassembly for this particular `fence.i` comes up empty. The loader generated it after the link. To see it, disassemble memory at the initial PC before releasing the CPU.

## Verify the first second

If I had a debugger and one boot to trace, I'd stop at four places.

1. **Before release**, read the configured initial PC and disassemble four instructions there. Compare the bytes with the host's generated stub.
2. **At the indirect jump**, compare `a0` with `reset_vector` in the link map. Check the ELF entry separately with `readelf -h`.
3. **At startup**, compare `sp` with `stack_top`. After clearing BSS, inspect a zero-initialized variable. Check the trap table address and mode in `mtvec`.
4. **Before main**, read both the PLL lock flag and the selected CPU clock source. If timing is still wrong, check the output divider against an independent time reference.

Finally, break at `main` and check that `report_every` is 1000. Interrupts are already enabled, so `ticks` may have advanced. To catch its initial zero, stop just after the BSS clear instead.

Resume without single-stepping and compare successive reports against an independent clock. If `ticks` never changes, inspect the timer pending flag, interrupt enables and vector slot 7. If it advances but reports come every two seconds, check whether the timer is receiving half the frequency you assumed. If reports arrive roughly a second apart and the count advances by about 1000, you've exercised the whole path from the loader through the interrupt return to the application.

Once startup hands control to the application, the trap table stays in use. [Tracing a heap request through ecall and mret]({{ '/riscv-ecall/' | relative_url }}) follows what happens when the running program deliberately takes a synchronous exception.
