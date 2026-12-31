---
title: "Firmware programming on RISC-V"
date: 2026-12-29 00:00:00 +0000
permalink: /bare-metal-boot/
tags: [riscv, bare-metal, firmware]
description: "Build a timer-driven RISC-V program from reset to main. Set up RAM, handle interrupts, configure a PLL, link the image and test it after download."
---

# Firmware programming on RISC-V
{:.no_toc}

**On this page**

* placeholder
{:toc}

What has to work before a bare-metal C program can count one second? Let's write a program that increments a counter every millisecond and reports it once a second. It's small enough to follow all the way from the first instruction to the first timer interrupt.

We'll work backwards from the C loop to the first instruction it depends on, then follow the bytes forward through the build and download. We'll use a single RV32 core in machine mode, with executable RAM, a fixed-frequency machine timer and a programmable CPU clock. The host can choose where the core starts fetching instructions. These are assumptions about our example system. RISC-V leaves the boot location and much of the clock hardware to the platform.

We'll run the program on [QEMU's virtual RISC-V machine](https://www.qemu.org/docs/master/system/riscv/virt.html). All numeric addresses in the runnable files belong to this emulator example. The diagrams use symbolic addresses. The optional PLL discussion describes a physical system separately.

## Run the example

[Download all eight source files]({{ '/assets/rv32.zip' | relative_url }}) or copy each block marked **complete file** into one directory. Keep the capital `.S` extensions. The Makefile uses `>` as the recipe prefix so copying it from a browser works without tab characters. The remaining blocks are illustrations, terminal commands or explicitly labeled pseudocode.

**Terminal · Ubuntu 24.04, starting in an empty working directory**

```sh
sudo apt-get update
sudo apt-get install -y clang lld llvm make python3 qemu-system-misc curl unzip
curl -fsSLO https://zilutian.github.io/BitsAndBytes/assets/rv32.zip
unzip rv32.zip
cd rv32
make
make run
```

If you copied the files by hand, run the last two commands in their directory. Expect a line about once a second, typically `1000`, `2000`, `3000`. A delayed handler can make a sample slightly larger. Press **Ctrl+A**, then **X** to exit QEMU. Run the inspection commands later in the article from this same directory.

| File | Role |
|---|---|
| `app.c` | Read the counter and decide when to print. |
| `vectors.S` | Provide the reset jump and interrupt slots. |
| `startup.S` | Initialize RAM and the stack, install the table and call C. |
| `traps.S` | Save registers, call the C timer handler and return from the trap. |
| `platform.c` | Access the virtual timer and serial port. |
| `layout.ld` | Assign addresses to code, data and stack boundaries. |
| `Makefile` | Compile, link and extract a flat binary. |
| `boot.py` | Generate the jump stub, load both binaries and start QEMU. |

## Start with the application

**`app.c` · complete file**

```c
#include <stdint.h>
extern void report(uint32_t value);
extern void wait_for_interrupt(void);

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

The two comments name sections, groups of bytes that the linker arranges in memory. In this build `.data` carries an initial value in the download. The linker reserves space for `.bss` in RAM and startup clears it.

The timer handler will increment `ticks`. The main loop reads it once per iteration so the comparison and the report use the same sample. Here we assume naturally aligned, single-word accesses and one writer. `volatile` makes the compiler perform the reads. It doesn't make a multi-instruction update atomic.

Here `report` writes the sample to a log. `wait_for_interrupt` is a small wrapper around `wfi`, a hint that the core can idle. A wakeup alone proves nothing about elapsed time, so the loop always checks the counter again. If a tick arrives between the read and the wait, the next periodic interrupt wakes the loop. That race alone can delay a report by one tick. Slow logging can delay it further.

## From C to a RISC-V interrupt and back

Suppose `ticks` is 41. The CPU has just loaded it into `now` when the next timer deadline arrives. By the time C evaluates `now - last`, will `now` be 41 or 42?

Read down the diagram. The left column shows who controls each step. We'll use the register names from the test build later in this article. The timer is already armed and interrupts are enabled.

```text
Application C   main() in app.c
                uint32_t now = ticks;       s0 ← 41
                   │
Timer           mtime reaches mtimecmp
                   │ machine timer interrupt pending
                   ▼
RISC-V CPU      Take interrupt between instructions
                mcause ← interrupt flag | 7
                mepc   ← PC of next instruction in main
                PC     ← mtvec base + 4 × 7
                   │
                   ▼
Assembly        trap_table, slot 7 in vectors.S
                j timer_entry
                   │
                   ▼
Assembly        timer_entry in traps.S
                Allocate a trap frame on the stack
                Save registers, including interrupted ra
                   │
                   ├──► call timer_tick
                   │
C handler       │    timer_tick() in platform.c
                │    Check the deadline
                │    Set the next mtimecmp
                │    Update ticks in RAM       41 → 42
                ◄─── ret via ra
                   │
Assembly        Restore interrupted registers and sp
                Leave mepc unchanged
                mret
                   │
                   ▼
RISC-V CPU      PC ← mepc, restore interrupt enable state
                   │
                   ▼
Application C   Resume main at the load of report_every
                if (now - last >= report_every)
                    now is still 41, ticks in RAM is 42
```

There are **two return addresses** in this trip. The assembly instruction `call timer_tick` writes its return address to `ra`. The C handler uses `ret` to get back to the assembly wrapper. The CPU saved a different address in `mepc` when it took the interrupt. The wrapper uses `mret` to get back to `main`.

Here's the logical stack while the C handler is running. In this example the wrapper uses the interrupted program's stack.

```text
Most recent    timer_tick()       C handler, returns into timer_entry
               timer_entry        assembly trap frame, resumes via mepc
               main()             suspended with now = 41
Oldest         _start             startup routine that called main
```

The CPU records trap state in special registers. The assembly wrapper makes room on the stack and saves the integer registers that the call could overwrite. In our build `now` lives in `s0`, which the C calling convention requires the handler to preserve. Updating `ticks` changes memory. It doesn't reach back and change the value `main` already loaded. The next iteration reads the counter again.

If you've followed [the allocator's trip through ecall]({{ '/riscv-ecall/' | relative_url }}), there's one important difference. That handler advanced `mepc` past the instruction that requested the service. Here no instruction requested the interrupt. **Adding four to `mepc` would skip an instruction in the interrupted program.**

## Who set up the interrupt before main?

The trace assumes a working stack, a trap table at the address held in `mtvec` and a timer programmed with a deadline. Look back at `app.c`. It sets up none of them. Who made those conditions true before the first loop iteration?

On a hosted system, runtime startup code normally calls `main`. In this freestanding build we omit the standard startup files, so **we have to write the caller**. We'll call it `_start`.

Why can't the host simply start the CPU at `main`? Even the first instruction of a compiled function can use the stack. The compiler also assumes that `ticks` is already zero and `report_every` already contains 1000. And the loop has no way to count time until someone arms the timer. Establishing those conditions is the job of `_start` and the routines it calls.

There's still one decision to make. How does execution reach `_start`? The CPU fetches an instruction from the address in its program counter (PC). It has no way to look up a C or assembly symbol. For this example, we promise the download tool that the first instruction of the application image will always be a valid entry point. We want to keep that promise even if we later put a trap table or other code ahead of the startup routine.

We reserve the first slot for a jump and name its address `reset_vector`. **We write `j _start` ourselves** in `vectors.S`. It transfers control without saving a return address. If the loader could always enter `_start` directly, we could omit this jump.

In this download path, `reset_vector` is our name for the firmware entry. The platform's actual reset PC can point elsewhere. The first four lines below define the reset jump. The rest of the file defines a second entry path for traps. We'll follow slot 7 after we see how startup installs this table.

**`vectors.S` · complete file**

```asm
.section .text.reset, "ax"
.global reset_vector
reset_vector:
    j _start

.section .text.vectors, "ax"
.global trap_table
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
    .rept 24
    j exception_entry
    .endr
.option pop
```

### What does ebreak do?

`ebreak` is a RISC-V **breakpoint instruction**. A programmer can put it at a point where they want to inspect the CPU's state. When the CPU executes it, normal execution stops at that instruction. Depending on the debug configuration, the CPU enters debug mode or raises a synchronous exception called a *breakpoint*. In the exception case, the processor saves the address of the `ebreak` itself in `mepc`. Simply returning with `mret` would execute the same breakpoint again.

So why write it six times in a row? **Each line is a separate place where the CPU can enter the table.** The interrupt number selects an address. One `ebreak` at the first address would do nothing for a CPU that jumps directly to the third.

Imagine we enabled a machine software interrupt in addition to the timer. Compare where the two events would land.

```text
                          trap_table
                          ┌───────────────────────┐
                          │ 0  j exception_entry  │
                          │ 1  ebreak             │
                          │ 2  ebreak             │
Software interrupt ──────►│ 3  ebreak             │
                          │ 4  ebreak             │
                          │ 5  ebreak             │
                          │ 6  ebreak             │
Timer interrupt ─────────►│ 7  j timer_entry      │
                          └───────────────────────┘
```

The software interrupt skips slots 1 and 2. It executes the **single** breakpoint in slot 3. In our example, with debug interception disabled, the breakpoint sends the CPU back to slot 0. That jump leads to `exception_entry`, where our firmware records the fault in registers and loops. The CPU never reaches slot 4.

The timer takes a different path. It jumps straight to slot 7 and executes **zero** breakpoints. Slots 1 through 6 look consecutive in the file because the corresponding addresses are consecutive in memory. Each gets its own breakpoint so an unexpected entry at any of those addresses is caught immediately.

### What does "ax" mean?

In `.section .text.reset, "ax"`, the assembler switches to a section named `.text.reset`. The two letters inside the quotes set separate flags in the ELF object file.

| Flag | Meaning | Why this section needs it |
|---|---|---|
| `a` | Allocatable | The reset jump needs space in memory when the program runs. Debug information, for example, can stay in the ELF file. |
| `x` | Executable | The bytes are machine instructions the CPU can execute. |

The trap table also uses `"ax"` because its entries are instructions. A table of ordinary writable variables would typically use `"aw"` instead, where `w` means writable. These flags describe the section to the toolchain. They don't configure the processor's memory protection.

**Terminal · inspect the section flags and count the vector slots**

```sh
make firmware.elf
llvm-readelf -SW vectors.o | grep -E 'text[.](reset|vectors) +PROGBITS'
llvm-objdump -d firmware.elf | grep -A8 '<trap_table>:'
```

Look for `AX` in the flags column of both section headers. In the disassembly, check that each breakpoint has its own address four bytes after the preceding instruction.

### Where does the reset jump go?

The label `reset_vector:` defines the address of the jump, and `.global reset_vector` makes that name visible to other object files.

Look at the jump itself. `j _start` **refers to** `_start`, but there's no `_start:` label in this file. The assembler leaves a reference in `vectors.o` for the linker to resolve. Where does the destination come from?

## Prepare the C runtime

The stack is scratch space for function calls, saved registers and local variables. Our stack grows down from the top of RAM. The instruction `la sp, stack_top` loads that starting address into the stack pointer. We'll give `stack_top` a value in the linker script. For clarity we use an integer-only build with no thread-local storage, small-data addressing or linker relaxation. A build that relies on a global pointer must initialize it before code uses it.

Here is the destination of `j _start`. The two calls go to C functions. Watch where the first call occurs relative to the clearing loop.

**`startup.S` · complete file**

```asm
.section .text.start, "ax"
.global _start
_start:
    csrci mstatus, 8       # clear MIE, the global interrupt enable
    csrw  mie, zero        # mask individual machine interrupts
    la    sp, stack_top
    la    t0, bss_begin
    la    t1, bss_end
1:  bgeu  t0, t1, 2f
    sb    zero, 0(t0)
    addi  t0, t0, 1
    j     1b
2:  la    t0, trap_table
    ori   t0, t0, 1        # mtvec mode 1, vectored
    csrw  mtvec, t0
    call  platform_init
    call  main
3:  j     3b               # stop here if main returns
```

The answer is in two adjacent lines of `startup.S`. **`.global _start` exports the name**, and **`_start:` defines its address** at the first instruction, `csrci mstatus, 8`. If we omitted `.global _start` here, the label would be local to `startup.o`. The linker couldn't use it to resolve the jump from `vectors.o`.

You can see both sides before linking. Run these commands in the example directory.

**Terminal · inspect the two object files**

```sh
make vectors.o startup.o
llvm-nm -A vectors.o startup.o | grep ' _start$'
```

**Expected output**

```text
vectors.o:          U _start
startup.o: 00000000 T _start
```

`U` means `vectors.o` needs a definition from elsewhere. Uppercase `T` means `startup.o` supplies a global definition in a code section. The zeros tell us that `_start` begins at offset zero within its input section. The linker will assign its final address when it places that section in RAM.

Now follow the instructions after `_start:`. `1b` means the nearest label 1 going backwards. `2f` means the next label 2 going forwards. The loop stores zero in each byte of the half-open range `[bss_begin, bss_end)`. It also handles an empty range. We assume the early instructions and RAM accesses are valid. Masking interrupts cannot prevent a synchronous fault before we install the trap table.

In the emulator the serial port and timebase are ready at boot. `platform_init` in `platform.c` sets the first timer deadline and enables interrupts. A handler may run before the first instruction of `main`, so both globals must already be usable.

The linker defines the two BSS boundaries around `ticks`. Here the host loads `report_every` directly into RAM. A design with initial values stored in ROM would need a copy step before calling C. A warm restart is a useful test here. If RAM retains the previous count, skipping that loop can make the first report arrive immediately.

## Route the timer interrupt

The reset jump gets us to startup once. The timer needs a second way into our code every millisecond. When a machine interrupt is taken, the CPU saves a resume address in `mepc`, records the reason in `mcause` and uses the machine trap-vector register `mtvec` to choose the next PC.

That's why startup loaded `trap_table` into `t0` and set bit zero before writing `mtvec`. The timer interrupt has cause number 7. We assume vectored mode is supported and the linker aligns the table to the platform's required boundary. Its low two address bits are zero, leaving room for the mode. The table lives in `vectors.S` and exports its address to `startup.S`.

### Why are there six ebreak instructions?

In [machine vectored mode](https://docs.riscv.org/reference/isa/priv/machine.html), the CPU calculates the destination of an interrupt as `base + 4 × cause`. Here `base` is the address of `trap_table`. The reset jump lives in a separate section and doesn't count as a slot.

**`vectors.S` · offsets from `trap_table` in the linked image**

```text
Slot    Offset    Instruction
  0       +0      j exception_entry
  1       +4      ebreak
  2       +8      ebreak
  3      +12      ebreak
  4      +16      ebreak
  5      +20      ebreak
  6      +24      ebreak
  7      +28      j timer_entry         ← timer interrupt lands here
  8      +32      j exception_entry     ← first jump from .rept 24
```

**Why six?** Slot 0 already holds the exception jump. Slots 1 through 6 occupy the 24 bytes between that jump and slot 7. Delete one `ebreak` and the timer jump moves to offset 24. The hardware still enters at offset 28, which now contains the first diagnostic jump. A normal timer tick would stop the program in `exception_entry`.

**Why `ebreak`?** Each unused slot needs a deliberate response. A `nop` in slot 6 would fall through to the timer handler and make an unrelated interrupt look like a timer event. A breakpoint makes the unexpected entry visible. RISC-V leaves that choice to the programmer. This example also shows another option in slots 8 through 31, where `.rept 24` emits 24 jumps to a shared diagnostic handler.

**Why `.option norvc`?** On a build with compressed instructions enabled, a jump or breakpoint could shrink to two bytes. Disabling compression here keeps each entry four bytes wide. `.option push` saves the previous assembler settings and `.option pop` restores them afterward.

### What if the CPU lands on a breakpoint?

An interrupt can arrive while unrelated code is running. A **synchronous exception** arises from the instruction being executed. The distinction changes where the CPU goes, even when the numeric cause is identical.

| Event taken in machine mode | Destination in vectored mode |
|---|---|
| Machine software interrupt, cause 3 | `base + 12` |
| Breakpoint exception, cause 3 | `base` |

In the slot 3 example, there are two traps. The software interrupt first sets the interrupt flag in `mcause` and saves a resume address in `mepc`. The breakpoint then replaces that state. The interrupt flag clears, the cause number is still 3, and `mepc` now points at the breakpoint. This explains why a debugger can show a breakpoint when the original event was an interrupt.

A jump to a shared diagnostic handler can preserve those clues before anything else traps. And if a slot has a real service routine, jump directly to it. A comment naming an interrupt doesn't define a handler.

You may also see breakpoints **between** the reset jump and the trap table. Check where `mtvec` actually points before counting slots. Bytes before that base can simply be padding. The reset jump skips them.

### From slot 7 to the counter

Slot 7 contains a jump, so we still need a destination. In `traps.S` we export `timer_entry` and `exception_entry` with `.global`. Their bodies have different return rules.

**`traps.S` · complete file**

```asm
.section .text.traps, "ax"
.global exception_entry, timer_entry
exception_entry:
    csrr a0, mcause
    csrr a1, mepc
    csrr a2, mtval
1:  j 1b

timer_entry:
    addi sp, sp, -64
    sw ra, 0(sp)
    sw t0, 4(sp)
    sw t1, 8(sp)
    sw t2, 12(sp)
    sw t3, 16(sp)
    sw t4, 20(sp)
    sw t5, 24(sp)
    sw t6, 28(sp)
    sw a0, 32(sp)
    sw a1, 36(sp)
    sw a2, 40(sp)
    sw a3, 44(sp)
    sw a4, 48(sp)
    sw a5, 52(sp)
    sw a6, 56(sp)
    sw a7, 60(sp)
    call timer_tick
    lw ra, 0(sp)
    lw t0, 4(sp)
    lw t1, 8(sp)
    lw t2, 12(sp)
    lw t3, 16(sp)
    lw t4, 20(sp)
    lw t5, 24(sp)
    lw t6, 28(sp)
    lw a0, 32(sp)
    lw a1, 36(sp)
    lw a2, 40(sp)
    lw a3, 44(sp)
    lw a4, 48(sp)
    lw a5, 52(sp)
    lw a6, 56(sp)
    lw a7, 60(sp)
    addi sp, sp, 64
    mret
```

On a fault, the first routine leaves the cause, saved PC and trap value in `a0` through `a2` for a debugger and stops in a loop. For timer interrupts, the second routine reserves 64 bytes for sixteen 32-bit caller-saved registers. The C compiler preserves the callee-saved registers it uses. This assumes the integer ABI used by our Makefile.

An ordinary C caller expects some registers to change across a call. Interrupted code never agreed to that. The wrapper must preserve every register it or its callees can clobber, including the interrupted return address. We assume no nested interrupts. Leave `mepc` alone so `mret` resumes the interrupted code.

### Why does timer_tick have no interrupt attribute?

Look at the two instructions that bring us from the vector table to C. They look similar, but only one sets a return address in `ra`.

| File | Instruction | How control returns |
|---|---|---|
| `vectors.S`, slot 7 | `j timer_entry` | The CPU already saved the interrupted PC in `mepc`. The jump leaves `ra` alone. |
| `traps.S` | `call timer_tick` | The call sets `ra` to the address of the first restore instruction, `lw ra, 0(sp)`. |

Follow `ra` through that second row. Before the call, the wrapper saves the interrupted program's `ra` on the stack. The call then reuses the register. When the C function executes `ret`, it jumps back to the wrapper, which reloads the original `ra`, restores the other registers, releases its 64-byte frame and executes `mret`.

That's why the next file declares an ordinary `void timer_tick(void)`. It runs **during** an interrupt, but its immediate caller is an assembly routine. The same distinction applies to exceptions. If an assembly exception entry calls a C helper to inspect `mcause`, that helper can return with `ret`. Our diagnostic `exception_entry` simply loops, so it never attempts to resume the faulting instruction.

#### Let the compiler write the wrapper

[Clang's RISC-V interrupt attribute](https://clang.llvm.org/docs/AttributeReference.html#interrupt-risc-v) gives us another way to implement the entry routine. In `__attribute__((interrupt("machine")))`, the double parentheses enclose a compiler-specific attribute. `interrupt` selects the trap calling convention and `"machine"` selects machine-mode return. The attribute applies to the function immediately following it.

Try this in the example directory. The command creates a separate experiment, leaving the eight example files untouched.

**Terminal · compare the handwritten wrapper with a compiler-generated one**

```sh
make firmware.elf
llvm-objdump -d firmware.elf | sed -n '/<timer_entry>:/,/^$/p; /<timer_tick>:/,/^$/p'

cat > timer_isr.c <<'EOF_C'
extern void timer_tick(void);

__attribute__((interrupt("machine")))
void timer_isr(void) {
    timer_tick();
}
EOF_C

clang --target=riscv32-unknown-elf -march=rv32im_zicsr_zifencei \
    -mabi=ilp32 -ffreestanding -O1 -S timer_isr.c -o timer_isr.s
cat timer_isr.s
```

The first command builds the original firmware. In its disassembly, find `ret` in `timer_tick` and `mret` in `timer_entry`. The Clang command stops after generating assembly because of `-S`. In `timer_isr.s`, look for register saves, a call to `timer_tick`, restores and a final `mret`. The exact register set depends on the compiler and the function body.

To use this alternative, link `timer_isr.o` and change slot 7 to `j timer_isr`. Keep `timer_tick` ordinary in both designs. The attribute generates the entry and return code. It doesn't install a vector or enable interrupts.

**What breaks if we put the attribute directly on the existing helper?** The wrapper would still push 64 bytes and call it. The helper's generated `mret` would resume the interrupted program via `mepc`, skipping the wrapper's restore instructions. Even if the helper perfectly restored its own frame, the interrupted program would resume with `sp` still 64 bytes too low.

### Make one tick mean one millisecond

The [RISC-V machine timer](https://docs.riscv.org/reference/isa/priv/machine.html) gives us a free-running counter, `mtime`, and a comparison value, `mtimecmp`. Once the counter reaches or passes the comparison value, a timer interrupt becomes pending. To request another interrupt, set the comparison to a future deadline.

The emulator's timebase runs at 10 MHz, giving 10,000 counts per millisecond. Follow `platform_init` first, then `timer_tick`. Bit 7 of `mie` enables the timer source and bit 3 of `mstatus` enables machine interrupts globally. The serial driver at the end prints the decimal value followed by a newline.

**`platform.c` · complete file**

```c
#include <stdint.h>

extern volatile uint32_t ticks;

// QEMU virt, one RV32 hart. The timebase is 10 MHz.
#define MTIME    ((volatile uint32_t *)0x0200bff8u)
#define CMP      ((volatile uint32_t *)0x02004000u)
#define UART     ((volatile uint8_t *)0x10000000u)
#define PERIOD   (10000000u / 1000u)
static uint64_t deadline;

static uint64_t read_mtime(void) {
    uint32_t hi, lo;
    do {
        hi = MTIME[1];
        lo = MTIME[0];
    } while (hi != MTIME[1]);
    return ((uint64_t)hi << 32) | lo;
}

static void write_mtimecmp(uint64_t value) {
    CMP[0] = UINT32_MAX;
    CMP[1] = value >> 32;
    CMP[0] = (uint32_t)value;
}

void platform_init(void) {
    deadline = read_mtime() + PERIOD;
    write_mtimecmp(deadline);
    __asm__ volatile("csrs mie, %0" :: "r"(1u << 7) : "memory");
    __asm__ volatile("csrsi mstatus, 8" ::: "memory");
}

void timer_tick(void) {
    uint64_t now = read_mtime();
    if (now < deadline) return;
    uint32_t elapsed = 0;
    do {
        deadline += PERIOD;
        ++elapsed;
    } while (deadline <= now);
    write_mtimecmp(deadline);
    ticks += elapsed;
}

void wait_for_interrupt(void) {
    __asm__ volatile("wfi" ::: "memory");
}

static void emit(char c) {
    while (!(UART[5] & 0x20)) {}
    UART[0] = c;
}

void report(uint32_t value) {
    char digits[10];
    unsigned n = 0;
    do {
        digits[n++] = '0' + value % 10;
        value /= 10;
    } while (value);
    while (n) emit(digits[--n]);
    emit('\n');
}
```

### Reading the C syntax in platform.c

Start with `extern volatile uint32_t ticks;`. Reading from the name outwards, `ticks` is an unsigned 32-bit integer. `volatile` tells the compiler to perform the accesses written in the program. `extern` refers to the storage defined in `app.c`. By contrast, `static uint64_t deadline;` defines a 64-bit object visible only inside this file. Its value survives between calls.

**How does an array index read a timer?** The macro `MTIME` casts a numeric address to `volatile uint32_t *`, a pointer to volatile 32-bit words. The cast itself reads nothing. `MTIME[1]` means `*(MTIME + 1)`. Adding one advances by the size of the pointed-to type, so this reads four bytes above the base. `UART` points to 8-bit bytes, so `UART[5]` is just five bytes above its base.

In `read_mtime(void)`, `(void)` means the function takes no arguments. The `do ... while` loop runs at least once. It reads high, low, then high again. If the counter rolled over between reads, the high words differ and the loop retries. In `((uint64_t)hi << 32) | lo`, the cast widens `hi` **before** shifting it into the upper half. Bitwise OR fills the lower half with `lo`.

The compare write reverses the split. `value >> 32` extracts the upper half and `(uint32_t)value` keeps the lower half. On this little-endian RV32 target the temporary write of `UINT32_MAX` to the low word prevents a mixed old and new value from moving the deadline earlier than both intended values.

#### Decode the inline assembly

Read the [GNU-style extended assembly](https://gcc.gnu.org/onlinedocs/gcc/Extended-Asm.html) in `platform_init` as four colon-separated fields.

**`platform.c` · the first interrupt enable, expanded for readability**

```c
__asm__ volatile(
    "csrs mie, %0"     // instruction template
    :                  // no C outputs
    : "r"(1u << 7)     // one input in a general-purpose register
    : "memory"         // compiler memory clobber
);
```

The consecutive colons in the original leave the output field empty. `1u << 7` shifts unsigned one left seven places to form the mask 128. The compiler picks a register for that mask and substitutes its name for `%0`, the first operand. `csrs` sets the selected bits in the machine interrupt-enable register, preserving the others.

The next instruction, `csrsi mstatus, 8`, encodes the mask 8 directly in the instruction to set bit 3. It needs no C operands, so both operand fields are empty. That's where the three colons in `::: "memory"` come from. The same syntax appears around `wfi`. Here `volatile` tells the compiler the assembly has side effects. The memory clobber tells it to account for memory effects across the assembly. Neither emits a hardware fence by itself.

#### From a deadline to a printed number

Why advance the old deadline? Imagine the first deadline is count 10,000 and the handler runs at 32,500. Three deadlines have passed. We add three to `ticks` and arm count 40,000. Scheduling from the instant we handled the interrupt would move the next deadline to 42,500. Repeating that mistake accumulates drift. The short catch-up loop avoids a 64-bit division helper on RV32. We assume the 64-bit counter won't wrap during the run.

The pending signal can take time to fall after the compare write. The early return handles a repeated interrupt without inventing another millisecond. Both timer registers are 64 bits even on RV32. The read and write helpers must use the platform's safe access sequence. For example, a split read can retry if the high word changes between two reads surrounding the low word.

Finally, `while (!(UART[5] & 0x20)) {}` repeatedly tests bit 5 of the serial status byte. The empty braces mean the loop just waits until the transmitter can accept another character. `UART[0] = c` then sends that byte.

To see why `report` uses both `n++` and `--n`, try the number 42. The remainder `42 % 10` is 2. Adding it to `'0'` gives the character `'2'`. `digits[n++]` stores it at index 0 and then increments the index. Integer division by 10 leaves 4, so the next pass stores `'4'` at index 1. The output loop uses `digits[--n]` to decrement first, reading index 1 then 0. The display shows `42`, followed by the newline `'\n'`.

## What changes on a system with a PLL?

This section is optional. QEMU runs the example without a programmable PLL. On a physical system you might call a clock driver at the beginning of `platform_init`, before configuring the serial port or enabling interrupts.

The timebase determines **when** a tick is due. The CPU clock determines how much work the core can do between ticks. At 10 MHz there's a budget of 10,000 CPU cycles per millisecond. At 60 MHz there are 60,000. Neither changes the 10,000 timer counts in our example.

In this physical example the CPU starts on a stable reference clock. It can run `configure_clocks()` at that speed before switching to a faster source. A system with enough processing time at the reference frequency could skip this step.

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

**`clock.c` · optional physical-board pseudocode, excluded from the build**

```text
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

Here `independent_timer` can read the same fixed-rate `mtime` counter before we enable its interrupt. Reading time and requesting an interrupt are separate operations. If the timeout depended on the PLL being configured, a failure could freeze the timeout itself.

On that physical system, after the switch, `platform_init` would set up the reporting device at the new peripheral frequency and arm the timer. That accounts for every call on the path to `main`. We still owe the assembler concrete addresses for the stack, the trap table and the jump at the start of this article.

## Link the firmware and produce the download image

We now have code in several files and references to symbols like `stack_top` that none of them define. The linker script assigns addresses to the code and data and supplies those missing symbols.

Let's follow two names through the link. We **defined** `reset_vector` in assembly and need the linker to put it at a particular address. We **used** `bss_begin` in assembly and need the linker to define it for us. Both jobs belong in a linker script, which we'll call `layout.ld`.

Here's the complete script for our simplified RAM example. Read it as instructions to the linker on the build host. The CPU will only see the resulting bytes and addresses.

**`layout.ld` · complete file**

```text
ENTRY(_start)
MEMORY { ram (rwx) : ORIGIN = APP_BASE, LENGTH = APP_CAPACITY }

SECTIONS {
    .text : {
        KEEP(*(.text.reset))
        *(.text.start)
        . = ALIGN(VECTOR_ALIGN);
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
    ASSERT(reset_vector == ORIGIN(ram), "unexpected entry location")
    ASSERT(stack_top % 16 == 0, "unaligned stack")
    ASSERT(bss_end <= stack_top - STACK_RESERVE, "RAM overflow")
}
```

### 1. Pick the entry point and describe the available memory

**`layout.ld` · annotated excerpt**

```text
ENTRY(_start)
MEMORY { ram (rwx) : ORIGIN = APP_BASE, LENGTH = APP_CAPACITY }
```

`ENTRY(_start)` tells the linker which symbol's address to record in the ELF header. A debugger can read that field and begin at `_start`. This line leaves the order of instructions in memory to the `SECTIONS` block. That's how our ELF entry can be `_start` even though the first instruction in the image is `j _start`.

`MEMORY` introduces a list of address ranges. We give our one range the name `ram` so we can refer to it later. Read the rest of that line from left to right.

| Fragment | What the linker learns |
|---|---|
| `(rwx)` | The region can accept readable, writable or executable sections. These attributes help the linker place sections without an explicit region. They grant no hardware permissions. |
| `ORIGIN = APP_BASE` | The first byte available to the application has address `APP_BASE`. |
| `LENGTH = APP_CAPACITY` | The application may use this many bytes. The last usable address is `APP_BASE + APP_CAPACITY - 1`. |

Where do those capitalized names come from? Our build passes four numeric values to the linker, for example with a `--defsym=NAME=value` option for each. Two describe RAM. `VECTOR_ALIGN` is the required trap-table alignment in bytes, and `STACK_RESERVE` is the number of bytes we budget for the stack. All four are build inputs. The linker cannot discover the board's RAM size by looking at `app.c`.

### 2. Read an input section and an output section separately

The compiler and assembler have already grouped the contents of each object file into **input sections**. Inside `SECTIONS`, we specify how those pieces become **output sections** in the final ELF. Take one line from the middle of the script.

**`layout.ld` · annotated excerpt**

```text
.data   : { *(.data .data.*) } > ram
  │         │  │      │           └─ destination memory region
  │         │  │      └─ also accept names such as .data.report_every
  │         │  └─ accept an input section named exactly .data
  │         └─ search all input files
  └─ name the resulting output section .data
```

The colon separates the output section's name from its description. The braces enclose what goes into it. The two stars have different jobs because one appears in the file position and the other in a section name. The space between `.data` and `.data.*` lists alternatives.

For example, the compiler might put `report_every` in `app.o`'s `.data` or, with per-variable sections, in `.data.report_every`. Either way the linker places its four initialization bytes in the output `.data`. The trailing `> ram` assigns that output to the next suitably aligned space in our region.

The `.rodata` line uses the same pattern for read-only objects such as string literals. It can be empty in a small build. Our `report_every` is writable, so its initializer of 1000 belongs in `.data` even if this particular loop never changes it.

### 3. Place the reset jump and trap table in order

Now read the longer `.text` rule. Its opening `.text : {` and closing `} > ram` work just like the `.data` rule. The lines in between give specific pieces of code priority over the general rule at the end.

| Line inside `.text` | Effect in our program |
|---|---|
| `KEEP(*(.text.reset))` | Put the reset jump first. `KEEP` protects this input section when the linker discards unused sections. The loader jumps here from outside the ELF, so the linker might otherwise see no reference to it. |
| `*(.text.start)` | Append the startup instructions containing `_start`. The ELF entry already makes this code reachable. |
| `. = ALIGN(VECTOR_ALIGN);` | Advance the current address to a suitable boundary for `mtvec`. This can leave padding after startup. |
| `KEEP(*(.text.vectors))` | Put the table beginning at `trap_table` at that boundary and preserve it during section garbage collection. |
| `*(.text .text.*)` | Collect remaining code such as `main` and the handler bodies. Input sections matched above have already been placed. |

The standalone dot is the linker's **location counter**. Think of it as the address where the next byte would go. Suppose startup ends with the next free byte at offset 84 from an aligned base and our example requires 64-byte alignment. `ALIGN(64)` calculates offset 128. Assigning that result back to `.` advances the counter by 44 bytes. If the offset were already 128, the assignment would leave it alone.

This also explains why the [order of wildcard rules](https://sourceware.org/binutils/docs/ld/Input-Section-Wildcards.html) matters. Move `*(.text .text.*)` to the top and it can collect `.text.vectors` before the alignment rule ever runs.

### 4. Give the startup loop its two addresses

**`layout.ld` · annotated excerpt**

```text
.bss (NOLOAD) : {
    bss_begin = .;
    *(.bss .bss.*) *(COMMON)
    bss_end = .;
} > ram
```

`.bss (NOLOAD)` accounts for runtime storage that needs no initialization bytes in our flat download. Who actually writes the zeros? The `sb zero, 0(t0)` instruction in `startup.S`.

Here we **read** the location counter twice. `bss_begin = .;` records the address before the linker collects the variables. `*(.bss .bss.*)` collects ordinary zero-initialized storage, including `ticks`. `*(COMMON)` also captures tentative definitions from compilers that emit common symbols, for example when building C with `-fcommon`. Finally, `bss_end = .;` records the first address past the collected storage.

Suppose `ticks` is the only object and starts at address `B`. The boundary symbols take values `B` and `B + 4`. They consume **zero additional bytes**. When startup executes `la t0, bss_begin`, it gets the address `B`. The loop clears bytes `B` through `B + 3` and stops before writing to `B + 4`. This is why the assembly still works if another file adds a hundred variables to BSS.

### 5. Locate the stack and reject a bad layout

`stack_top = ORIGIN(ram) + LENGTH(ram);` reads back the two values from [the memory declaration](https://sourceware.org/binutils/docs/ld/MEMORY.html). Their sum is one byte beyond the region. That's a valid initial stack pointer here because a function subtracts its frame size before storing anything. Defining the symbol alone allocates no stack space.

Each `ASSERT(condition, "message")` makes the **link** fail if the condition is false. Here's what each one protects.

| Condition | Failure it catches |
|---|---|
| `reset_vector == ORIGIN(ram)` | Something landed before our reset jump. A loader jumping to the base would execute the wrong bytes. |
| `stack_top % 16 == 0` | The remainder after division by 16 is nonzero, so startup would enter C with a misaligned stack for our ABI. |
| `bss_end <= stack_top - STACK_RESERVE` | The program's static storage intrudes into the space budgeted for the descending stack. |

For the last check, imagine 256 bytes remain above BSS and we budget 320 bytes for the stack. The static data fits in RAM, yet the link fails because we're 64 bytes short. The check assumes BSS is the last allocated section below the stack. If you add a heap or another buffer above BSS, include it in the check. The linker also cannot predict how deeply functions will call one another at runtime.

### 6. Check the jump the linker produced

The linker can now resolve the jump. If the reset instruction is at address `R` and startup begins at `S`, it encodes the relative offset `S − R` in `j _start`. The linker checks that the displacement fits. The jump reads no symbol names at runtime.

You can check both jumps without running the firmware. In the QEMU build, the disassembly reduced to these relative positions.

```text
reset_vector + 0     j _start          # _start followed four bytes later
trap_table   + 0     j exception_entry
trap_table   + 28    j timer_entry
```

The first distance can change when the layout changes. The jump to the timer handler must always start 28 bytes from the table base in this mode. Inspect your own ELF with `objdump -d` from the target toolchain and compare the labels with the link map.

## Where do the variables live?

Go back to the expression `now - last >= report_every`. It mentions three variables. How many RAM reads does the comparison need once we've taken our snapshot of `ticks`? In this build, just **one**. To see why, let's put the linker map next to the compiler's instructions.

Here's the application RAM from the RV32 test link, with addresses replaced by symbols. Let `D` be the first byte of `.data`. Offsets are in bytes. The drawing omits alignment gaps in the code and isn't to scale.

```text
Lower addresses
APP_BASE    ┌────────────────────────────────────┐
            │ .text   reset_vector → _start      │
            │         trap_table, main, handlers │
D           ├────────────────────────────────────┤
            │ .data   report_every   (4 bytes)   │
D + 4       ├────────────────────────────────────┤ ← bss_begin
            │ .bss    ticks          (4 bytes)   │
            │         Alignment gap    (4 bytes) │
D + 12      ├────────────────────────────────────┤
            │         deadline         (8 bytes) │
D + 20      ├────────────────────────────────────┤ ← bss_end
            │         Unused space               │
            ├────────────────────────────────────┤ ← stack reserve begins
            │             ↑ grows toward low RAM │
            │         Space for deeper calls     │
            │         and interrupt frames       │
            ├────────────────────────────────────┤ ← sp inside main
            │         main's frame   (32 bytes)  │
stack_top   └────────────────────────────────────┘ ← initial sp
Higher addresses
```

Read the diagram at a moment when `main` is running outside a call or interrupt. `stack_top` is the boundary just past the last usable byte. The first instruction of `main` subtracts 32 from `sp`, reserving a frame below that boundary. Addresses increase down the page, so the stack grows **up** in this drawing.

| Name | Location in this build | How it gets its value |
|---|---|---|
| `report_every` | `.data`, bytes `D` through `D + 3` | The host writes `e8 03 00 00`, the little-endian encoding of 1000. |
| `ticks` | `.bss`, bytes `D + 4` through `D + 7` | Startup clears these bytes. The timer handler updates them. |
| `last` | Register `s3` | Initialized to zero, then updated from the reported sample. |
| `now` | Register `s0` | Loaded from `ticks` once per loop iteration. |

In the tested build, `platform.c` contributes the static 64-bit variable `deadline`. Four padding bytes after `ticks` align it to an eight-byte boundary. `PERIOD` is a preprocessor constant, so it needs no RAM slot. The timer registers themselves are memory-mapped devices outside the application sections. Check your map for the exact offsets produced by your compiler.

### Follow one comparison through the registers

Here's the relevant part of the optimized disassembly, with symbolic operands in place of the address calculations and unrelated instructions omitted.

**`app.c` · annotated disassembly of `main`, for reading only**

```text
    addi sp, sp, -32
    # Save the caller's return address and saved registers.
    li   s3, 0                  # last = 0
loop:
    lw   s0, [ticks]            # now = ticks
    lw   a0, [report_every]     # the comparison's one extra load
    sub  a1, s0, s3             # now - last
    bltu a1, a0, wait           # unsigned difference below threshold
    mv   a0, s0                 # first argument to report
    call report
    mv   s3, s0                 # last = now
wait:
    call wait_for_interrupt
    j    loop
```

The bracketed names stand for base-register-plus-offset loads. Notice that the compiler moved the update of `last` past the call to `report`. The value survives because the calling convention requires `report` to preserve `s0`. The stack frame holds the caller's saved register values. The running loop keeps its current samples in registers. A different optimization level could put either local on the stack.

This also explains why an interrupt wrapper must save registers. Imagine a tick arrives just after the first load. The handler changes `ticks` in RAM. On return, `s0` must still hold the earlier snapshot so the comparison and report agree.

### Check the map yourself

**Terminal · after `make`**

```sh
llvm-nm -n firmware.elf
llvm-readelf -S firmware.elf
llvm-objdump -s -j .data firmware.elf
llvm-objdump -d firmware.elf
```

Look for `D` beside `report_every` and `B` beside `ticks` in the symbol list. In the section headers, `.data` has type `PROGBITS` and `.bss` has type `NOBITS`. Both occupy RAM, but only the first contributes initialization bytes to this flat image. That's why the file can end at the very address where `ticks` begins. Keep that boundary in mind when we decide where to download the stub.

## From the build host to the first instruction

We can finally answer the question we set aside at the reset vector. How does the loader get the CPU to execute that first jump? If we replace a previously executed image in RAM, the core might still have old instructions cached. Our loader holds the CPU while writing the new image and also generates a short program called a **jump stub**. The stub synchronizes instruction fetching before jumping to the reset vector.

```text
Build host                                  Download host

vectors.S  startup.S  traps.S
platform.c  app.c
                  │
          assemble and compile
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
                     runtime → traps → timer → main
```

In the build below, `platform.c` contains the timer and reporting drivers, including `platform_init`. The build configuration supplies the memory constants. We keep the ELF and map for debugging.

**`Makefile` · complete file**

```make
.RECIPEPREFIX := >
OBJS = vectors.o startup.o traps.o app.o platform.o
FLAGS = --target=riscv32-unknown-elf -march=rv32im_zicsr_zifencei -mabi=ilp32 -mno-relax
.PHONY: all run
all: firmware.bin

%.o: %.S
>clang $(FLAGS) -c $< -o $@

%.o: %.c
>clang $(FLAGS) -msmall-data-limit=0 -ffreestanding -O1 -c $< -o $@

firmware.elf: $(OBJS) layout.ld
>ld.lld -m elf32lriscv --gc-sections --no-relax -Map=firmware.map \
    --defsym=APP_BASE=0x80000000 --defsym=APP_CAPACITY=0x100000 \
    --defsym=STACK_RESERVE=4096 --defsym=VECTOR_ALIGN=256 \
    -T layout.ld $(OBJS) -o $@

firmware.bin: firmware.elf
>llvm-objcopy -O binary $< $@

run: firmware.bin
>python3 boot.py
```

`make` uses Clang's RV32 target and links directly with LLD, so there are no implicit startup files or libraries. `llvm-objcopy` extracts the flat image. `make run` then invokes the host script. The binary contains no symbol table, so the script reads addresses from the matching ELF with `llvm-nm`.

| Question | Answer in this example |
|---|---|
| Where does byte zero of the image go? | The lowest address of the extracted loadable contents |
| Where would a loader honoring the ELF entry start? | `_start`, from `ENTRY(_start)` |
| Where does the CPU actually begin this download? | The stub, which jumps to `reset_vector`, which jumps to `_start` |

The reset jump and ELF entry can lead to the same startup code by different routes. A raw download tool has to choose that route explicitly.

## Download the image and set the boot address

The stub takes 16 bytes. Could we just append it to the image? Consider our two globals. The file carries the initial value of `report_every`, but `ticks` occupies RAM even though its zero value needs no space in the file.

Now try placing the stub at `align_up(load_at + file_size, alignment)`. You might have just put executable code over live runtime storage. Alignment tells you where a boundary falls. It says nothing about who owns the bytes.

The Makefile reserves the first MiB of the emulator's RAM for the application. The stack grows down from its upper boundary. We put the 16-byte stub immediately **above** the application's last byte, starting at `stack_top`. This works because QEMU has 128 MiB in this configuration. On a system whose physical RAM ends at `stack_top`, that address would be invalid.

**Terminal · run from the source directory**

```sh
make firmware.bin
python3 boot.py
```

These two commands are equivalent to `make run`. The script uses [QEMU's generic loader](https://www.qemu.org/docs/master/system/generic-loader.html) twice. Only the stub load specifies `cpu-num=0`, so that load also sets the initial PC.

**`boot.py` · complete file**

```python
import os
import struct
import subprocess

def symbol(name):
    table = subprocess.check_output(
        ["llvm-nm", "firmware.elf"], text=True)
    return next(int(row.split()[0], 16) for row in table.splitlines()
                if row.split()[-1] == name)

entry = symbol("reset_vector")
slot = symbol("stack_top")  # first byte outside application RAM
assert entry % 4 == 0 and slot % 4 == 0
assert entry + os.path.getsize("firmware.bin") <= slot
assert slot + 16 <= 0x80000000 + 128 * 1024**2
high = ((entry + 2048) >> 12) & 0xfffff
low = entry & 0xfff
with open("stub.bin", "wb") as f:
    f.write(struct.pack("<4I", high << 12 | 0x537,
                        low << 20 | 0x50513, 0x100f, 0x500e7))

os.execlp("qemu-system-riscv32", "qemu-system-riscv32",
          "-machine", "virt", "-m", "128M", "-smp", "1",
          "-bios", "none", "-nographic", "-nic", "none",
          "-device", f"loader,file=firmware.bin,addr={entry:#x},force-raw=on",
          "-device", f"loader,file=stub.bin,addr={slot:#x},force-raw=on,cpu-num=0")
```

Those last operations depend on the platform. A download interface may acknowledge a transfer before all writes have reached memory. A CPU may also have cached code at the stub address from a previous run. The boot protocol needs a way to fetch the stub reliably, such as a documented reset guarantee or a coherent loading mechanism. **The stub cannot fix a stale copy of its own first instruction before it runs.**

### What the CPU executes first

The four little-endian words in `boot.py` encode these instructions. The Python expression for `high` adds 2048 before shifting to compensate for a negative low immediate.

**`boot.py` → `stub.bin` · symbolic disassembly**

```text
lui   a0, high
addi  a0, a0, signed_low
fence.i
jalr  ra, 0(a0)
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

For a first check, run `make run` and observe three successive reports. Exit QEMU before inspecting the generated files.

**Terminal · inspect the compiled firmware and generated stub**

```sh
llvm-readelf -h firmware.elf
llvm-objdump -d firmware.elf > firmware.lst
od -An -tx1 stub.bin
```

For a deeper investigation with a debugger, use one boot to verify the control flow and a fresh uninterrupted run to measure timing. On the first boot, stop at four boundaries.

1. **Before release**, read the configured initial PC and disassemble four instructions there. Compare the bytes with the host's generated stub.
2. **At the indirect jump**, compare `a0` with `reset_vector` in the link map. Check the ELF entry separately with `readelf -h`.
3. **At startup**, step through the reset jump and stop just after loading `sp`. Compare it with `stack_top`. After clearing BSS, inspect a zero-initialized variable. Check the trap table address and mode in `mtvec`.
4. **Before main**, check that the timer compare value is programmed and the interrupt enable bits are set. On a physical system with a PLL, also check lock and clock selection.

Finally, break at `main` and check that `report_every` is 1000. Interrupts are already enabled, so `ticks` may have advanced. To catch its initial zero, stop just after the BSS clear instead.

For the timing run, reset and reload. Halting the core can leave the timebase running, so a long debugging pause can cause a perfectly correct handler to account for thousands of ticks at once. Compare several reports against an independent clock.

| Observation | What to check first |
|---|---|
| No reports and `ticks` stays zero | Check whether `mtime` advances past `mtimecmp`, then inspect the pending bit, both enables and slot 7. |
| `ticks` advances but nothing prints | Inspect `report_every` and the output device's clock and initialization. |
| Counts advance by 1000 every two seconds | Compare the assumed timebase frequency with the measured rate of `mtime`. |
| Reports arrive roughly a second apart but the CPU seems slow | Check the selected CPU source and divider. Correct timer intervals alone cannot prove that the PLL switch succeeded. |

The first report depends on two control paths meeting at `ticks`. The startup path reached `main` with valid memory. The interrupt path updated the counter and returned to the loop. That gives us a way to test the firmware one boundary at a time.
