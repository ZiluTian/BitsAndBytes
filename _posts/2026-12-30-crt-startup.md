---
title: "[NPU Programming - Part 2]: C runtime startup and early boot"
date: 2026-12-30 00:00:00 +0000
permalink: /crt-startup/
tags: [riscv, bare-metal, firmware, crt0]
description: "What a real firmware image does between the reset jump and main: run the library constructors, then bring clocks, interrupts, DMA and the payload accelerator up in dependency order."
---

# C runtime startup and early boot
{:.no_toc}

**On this page**

* placeholder
{:toc}

[Firmware programming on RISC-V]({{ '/bare-metal-boot/' | relative_url }}) has shown a minimal example of early boot on a bare metal machine: one core that owns everything, RAM alive at reset, a UART and a timebase that work without being initialized, no linked libraries. Its startup code was a dozen instructions — set `sp`, zero BSS, install the trap table, call one C function, call `main`.

Real firmware images are not like that.

They link a C library, and the library carries state that must be built before the first statement of `main` runs. The chip is not alive at reset: clocks are gated, resets are asserted, power domains are off, and the interrupt controller may hold pending sources left over from a previous boot. Several cores share one console and one set of peripherals. And there is a payload — the hardware block the firmware exists to drive — that must stay in reset until everything it depends on is up.

This part follows that gap: everything a real image does between the reset jump and `main`. Two jobs share one entry point.

- **C runtime startup** — what every C program needs before it can execute: memory layout and library constructors. The traditional name is **crt0**, "C runtime zero".
- **Hardware bring-up** — also called **BSP (board support package) initialization**, **board bring-up**, or **bootstrap**: the dependency-ordered sequence that takes the peripherals from reset state to usable.

We'll trace one anonymized bring-up file from a commercial firmware image and then generalize: what each step owes the steps before it, what breaks when the order is wrong, and what to call the whole process.

## Two jobs, one entry point

The full chain from reset to application, with the two jobs marked:

```text
reset vector
   │  j _start
   ▼
┌─────────────────────────────┐
│ assembly stub               │  sp, gp, zero .bss, copy .data   ┐
├─────────────────────────────┤                                  │ crt0
│ runtime init                │  run the constructor arrays      ┘
├─────────────────────────────┤
│ hardware bring-up           │  clocks → console → interrupts   │ BSP
│                             │  → DMA → utilities → caches      │ init
├─────────────────────────────┤
│ payload release             │  accelerator out of reset, last  │
└─────────────────────────────┘
   │  call main
   ▼
application
```

Everything above the `main` line happened before the application had a voice. In the image we'll study, all of it lives behind one C function, `startup_init`, called from the assembly stub. The stub does the memory work; the C function does the rest.

## What the C runtime owes you

The name **crt0** comes from early Unix: `crt0.s` was the first object linked into every C program, "crt" for C runtime and "0" for its position in the link order. Its job has never changed — make memory and the call stack valid, then jump to the program.

On a hosted system you never write this code, because the C library's entry point does it for you: `__libc_start_main` sets up the arguments, runs the library's own initialization, runs the constructors, and only then calls `main`. Bare metal has no `__libc_start_main`. Nobody is coming. The image must do each piece itself, and the pieces have a standard shape:

| Requirement | Why it's needed | What breaks if you skip it |
|---|---|---|
| `sp` valid | Every call pushes a return address; every local may live on the stack | The first function call faults or corrupts memory |
| `gp` valid | Small-data addressing (`s0`–`s11`, globals near `gp`) | Code compiled with the small-data model reads wrong addresses |
| `.bss` zeroed | The C standard requires statics with no initializer to be zero | Globals start with whatever the previous boot (or the silicon lottery) left there |
| `.data` copied | Initialized statics live in ROM/flash but must be writable in RAM | Writes to any initialized global land in read-only storage, or the value never appears |
| Constructors run | Library and C++ state is built by functions the compiler records, not by hand | Library internals and static objects are half-built; failures look like random corruption |

The firmware article covered the first four in a toy form: its `startup.S` set `sp`, zeroed BSS byte by byte, and skipped the `.data` copy only because the host loader placed initialized values directly in RAM. A design that stores initial values in ROM needs a copy step between the zeroing loop and the first C call:

**`copy_data.S` · illustrative**

```asm
    /* Copy .data from its ROM/flash address (LMA) to RAM (VMA) */
    la   a0, data_ram_start      /* destination in RAM  */
    la   a1, data_rom_start      /* source in ROM       */
    la   a2, data_ram_end
1:  bgeu a1, a2, 2f
    lw   t0, 0(a1)
    sw   t0, 0(a0)
    addi a1, a1, 4
    addi a0, a0, 4
    j    1b
2:
```

The global pointer deserves one warning, because the real firmware's startup file carries a comment about it that reads like a scar:

**`start.S` · excerpt from the case-study image**

```asm
    /*
     * The 'norelax' option is necessary.
     * Without 'norelax' the global pointer will
     * be loaded relative to the global pointer itself!
     */
.option push
.option norelax
    la gp, __global_pointer$
.option pop
```

Linker relaxation may rewrite `la gp, symbol` into a `gp`-relative form to save space. That is fine for every other symbol — and fatal here, because the rewrite depends on `gp` already being correct, and `gp` is what we are in the middle of establishing. The chicken-and-egg problem is why the directive exists. The firmware article's example disabled relaxation entirely for the same reason.

## Constructors live in an array the linker fills

The last row of the table — constructors — is the piece most often missing from hand-written startup code, because it is invisible until it isn't. The mechanism is pure ELF, and you can see all of it on your host in seconds.

Write a program whose only job is to prove that a constructor ran:

**`ctor.c` · complete file**

```c
#include <stdio.h>

__attribute__((constructor)) static void say_hello(void)
{
    puts("constructor ran before main");
}

int main(void) { return 0; }
```

Compile and inspect it. The compiler did not emit a call to `say_hello` anywhere in `main`; it emitted a *pointer* to `say_hello` into a dedicated section:

**Terminal · any host with gcc and binutils**

```text
$ gcc -O0 ctor.c -o ctor && ./ctor
constructor ran before main

$ readelf -S ctor | grep init_array
  [21] .init_array       INIT_ARRAY       0000000000003db0  00002db0
  [22] .fini_array       FINI_ARRAY       0000000000003dc0  00002dc0

$ nm ctor | grep -E 'frame_dummy|say_hello'
0000000000001140 t frame_dummy
0000000000003db0 d __frame_dummy_init_array_entry
0000000000001149 t say_hello

$ objdump -s -j .init_array ctor
Contents of section .init_array:
 3db0 40110000 00000000 49110000 00000000  @.......I.......
```

Three things to read from that output:

- The section type is `INIT_ARRAY`, and it holds **two slots**: `0x1140` is `frame_dummy`, a bookkeeping function the compiler toolchain adds to every object, and `0x1149` is our `say_hello`. Constructors and ordinary code are different kinds of thing — one is called, the other is *pointed at*.
- This host build is position-independent, so each slot is really an addend plus a `R_X86_64_RELATIVE` relocation (`readelf -r ctor` shows both slots). A static RISC-V firmware link bakes plain absolute addresses into the same slots. The section and the walk are identical either way.
- `.fini_array` exists as the mirror image: teardown functions, run at exit. Bare-metal firmware usually never runs it.

On a hosted system, the C runtime walks this array for you. On bare metal, the *linker script* defines the array's boundaries as symbols, and the firmware walks it. The boundaries are ordinary linker-script syntax:

**`layout.ld` · excerpt from the case-study image**

```ld
  .preinit_array    :
  {
    PROVIDE_HIDDEN (__preinit_array_start = .);
    KEEP (*(.preinit_array))
    PROVIDE_HIDDEN (__preinit_array_end = .);
  }
  .init_array    :
  {
    PROVIDE_HIDDEN (__init_array_start = .);
    KEEP (*(SORT_BY_INIT_PRIORITY(.init_array.*) SORT_BY_INIT_PRIORITY(.ctors.*)))
    KEEP (*(.init_array EXCLUDE_FILE (*crtbegin.o *crtbegin?.o *crtend.o *crtend?.o ) .ctors))
    PROVIDE_HIDDEN (__init_array_end = .);
  }
```

`SORT_BY_INIT_PRIORITY` orders entries by `__attribute__((init_priority(n)))` — lower `n` runs earlier — so libraries that must initialize before others can claim an early slot. Now the walking side, verbatim from the case-study file:

**`init.c` · excerpt (anonymized)**

```c
/* Definitions in linker script */
extern void (*__preinit_array_start []) (void) __attribute__((weak));
extern void (*__preinit_array_end []) (void) __attribute__((weak));
extern void (*__init_array_start []) (void) __attribute__((weak));
extern void (*__init_array_end []) (void) __attribute__((weak));

static void libc_init_array(void)
{
	size_t count, i;

	count = __preinit_array_end - __preinit_array_start;

	for (i = 0; i < count; i++)
		__preinit_array_start[i]();

	count = __init_array_end - __init_array_start;

	for (i = 0; i < count; i++)
		__init_array_start[i]();
}
```

Line by line:

- **Subtracting two pointers of the same type yields the element count.** The bytes between the two boundary symbols divided by the pointer size is exactly the number of constructors. No length is stored anywhere; the boundaries *are* the length.
- **`__attribute__((weak))`** means "use this definition if one exists, otherwise resolve to address zero". If a linker script doesn't provide the array symbols, the weak references come out as `0 - 0`, the count is zero, and both loops quietly do nothing. Without `weak`, the same file would fail to link against an image whose script lacks the arrays.
- **Preinit runs before init.** That split is a libc convention: `preinit_array` is for the library's own earliest setup, `init_array` for everything else. A static image runs them in this order and nothing more.
- The function is named `libc_init_array` because that is what it replaces: the constructor dispatch that `__libc_start_main` performs on hosted systems. The comment in the file says it plainly — "Initialize built-in libraries such as newlib". Skip it, and every piece of library state built by a constructor — stdio internals, C++ static objects, library-registered hooks — is half-built, and the failure surfaces far from here, as random corruption.

## Case study: one file, two jobs

Here is the whole bring-up file. It is anonymized: names, macros and register identifiers are changed; the structure and the order are the real thing. One copy of this file is compiled per device family — the `#ifdef`s at the top pick the drivers that exist on each chip variant, and the payload block at the bottom is the neural-network accelerator the whole image exists to drive.

**`init.c` · anonymized excerpt**

```c
#include "sys.h"     /* clocks, resets, power */
#include "uart.h"    /* debug console */
#include "irqc.h"    /* interrupt controller */
#ifdef TARGET_B
#include "ndma.h"    /* newer DMA controller */
#else
#include "dma.h"     /* original DMA controller */
#endif
#ifdef TARGET_A
#include "crc.h"     /* hardware checksum engine, one family member */
#endif
#include "util.h"    /* timer, RNG seed, lookup tables */
#include "accel.h"   /* the payload: the NN accelerator */

void startup_init(void) __attribute__ ((section (".text.init")));

/* ... libc_init_array as above ... */

void startup_init(void)
{
	/* Initialize built-in libraries such as newlib */
	libc_init_array();

	/* Disable RISC-V machine timer */
	mtimer_disable();

	/*
	 * Initialization of modules
	 * IMPORTANT: DO NOT change the module initialization sequence
	 */
#if defined(MAIN_CPU) || defined(ALT_BOOT_CPU)
	sys_init();
	uart_init();
#endif
	irqc_init();
	dma_init();
#if defined(MAIN_CPU) || defined(ALT_BOOT_CPU)
	#ifdef HAVE_PSRAM
	psram_init();
	#endif
#endif
#ifdef TARGET_A
	hwcrc_init();
#endif
	utl_init();

#if defined(ICACHE_ON) || defined(DCACHE_ON)
	#ifdef ICACHE_ON
	icache_enable(true);
	#endif
	#ifdef DCACHE_ON
	dcache_enable(true);
	#endif
	cache_info();
#endif

	accel_init();
}
```

Three observations before we walk it:

- The `__attribute__((section (".text.init")))` on the declaration puts the function in a named linker section instead of the generic `.text`. The assembly stub reaches it with an ordinary `call`; the attribute is for placement and inspection, not for the jump itself.
- `MAIN_CPU` guards the steps that only one core may perform — the core that owns the system block and the debug console. On a multi-core SoC, letting every core run `sys_init` or `uart_init` means two cores reprogramming one clock tree or interleaving characters on one UART. `ALT_BOOT_CPU` covers a variant where a different core plays that role. Everything else — the interrupt controller, the DMA, the payload — is per-core state that *every* core that uses it must initialize.
- The comment **"IMPORTANT: DO NOT change the module initialization sequence"** is not boilerplate. The sequence is a dependency graph in a straight line, and we'll read the edges below.

### Constructors before anything else

The first call is `libc_init_array`. Constructors run before the timer is disarmed, before any peripheral exists, before the trap table is installed. What makes that safe is that nothing has been *armed* yet in this boot: interrupt enables are off by reset default on this class of core, and no code has written a timer compare value. The ordering question is worth noticing, though — the toy startup in that article was stricter, clearing the global interrupt enable as its very first action. When you write your own, decide deliberately whether constructors may run with interrupts live, and make the reset-state assumption explicit.

### Disarm the timer — don't stop the clock

`mtimer_disable` is a misleading name, and the implementation shows why. It does not stop the machine timer; it writes the largest possible value into `mtimecmp`, the compare register, so the compare can never be reached and the timer *interrupt* can never fire:

**`mtimer.c` · excerpt (anonymized)**

```c
/** Disable mtimer to generate interrupt by setting the highest possible value */
void mtimer_disable(void)
{
#if (__riscv_xlen == 64)
    /* Single bus access */
    volatile uint64_t *mtimecmp = (volatile uint64_t *)(MTIMECMP_ADDR);
    *mtimecmp = 0xffffffffffffffff;
#else
    volatile uint32_t *mtimecmph = (volatile uint32_t *)(MTIMECMP_ADDR + 4);
    volatile uint32_t *mtimecmpl = (volatile uint32_t *)(MTIMECMP_ADDR);
    *mtimecmph = 0xFFFFFFFF;
    *mtimecmpl = 0xFFFFFFFF;
#endif
}
```

The free-running counter `mtime` keeps ticking — it is the timebase the rest of the system uses for delays and, as we'll see, even for seeding the random number generator. "Disable" means *disarm the interrupt*, not *stop the clock*.

Why disarm at all, when nothing has armed it in this boot? Because the file refuses to trust state it did not create. A warm restart leaves whatever the previous boot programmed in `mtimecmp`; on FPGA prototypes and soft cores, even the CSR state after "reset" is whatever the fabric happened to load. Writing the compare to maximum is one store that makes all of that irrelevant.

### The sequence is a dependency graph

The remaining calls look arbitrary until you draw what each one needs:

```text
sys_init ─────► uart_init          baud rates derive from the clock tree
   │
   ▼
irqc_init ─────► dma_init          DMA completion needs a trap route + ISR home
   │              │
   ▼              ▼
utl_init ◄────────┘                RNG seed from the timer, CRC table,
   │                              a DMA channel reserved for memcpy/memset
   ▼
caches on ─────► accel_init        payload released from reset, last
```

| Call | Brings up | Needs from earlier steps |
|---|---|---|
| `sys_init` | Clock and reset tree, system control block, power rails, then a board-specific clock configuration chosen at build time (prototype FPGA vs evaluation board) | Nothing — everything else consumes its output |
| `uart_init` | Debug console | `sys_init`: the baud-rate divisor is derived from the clock tree, which does not exist yet |
| `irqc_init` | Interrupt controller: mask everything, install the vector table, enable selectively | Nothing beyond RAM; it *is* the trap routing everyone else depends on |
| `dma_init` | DMA controller | `irqc_init`: DMA signals completion through interrupts |
| `psram_init` | External memory controller (only `HAVE_PSRAM`) | Clocks; the DMA/IRQ paths it may use |
| `hwcrc_init` | Hardware checksum engine (one family member only) | Clocks |
| `utl_init` | "Utilities": RNG seed, CRC lookup table, a reserved DMA channel, a small memory manager | Timer (readable), `dma_init` + `irqc_init` (the channel's ISR) |
| caches | Instruction and data caches, then a geometry report | After register programming; before the hot path |
| `accel_init` | The payload: reset handshake + interrupt registration | Clocks, IRQ plumbing, DMA, caches |

Two edges are worth pulling on.

`utl_init` looks like the least important call in the file — utility code — and it is the best proof that the order is real:

**`util.c` · excerpt (anonymized)**

```c
void utl_init(void)
{
	unsigned mtime;

	/* Initialize random seed */
	mtime = mtimer_get_raw_time() & 0xffffffff;
	srand(mtime);
	/* Initialize CRC16 table */
	crc16_init();
	dma_ch = dma_install(DMA_CH_MEMCPY_MEMSET, utl_dma_isr);
#ifdef MEM_MGR
	lc_mem_mgr_init((uint8_t *)MEM_MGR_BUF, MEM_MGR_BUF_SZ);
#endif
}
```

It seeds the C library's PRNG from the low bits of the free-running counter — note that this works *after* `mtimer_disable`, because disarming the compare never stopped the counter. It builds a CRC16 lookup table in RAM. And it reserves a DMA channel with an interrupt service routine for accelerated `memcpy`/`memset` — which only works because `dma_init` and `irqc_init` already ran. Three calls, three dependencies, all visible in the sequence.

The cache block is guarded by `ICACHE_ON`/`DCACHE_ON` because some builds deliberately run without caches: FPGA prototypes for timing accuracy, debug builds where determinism beats speed. Enabling them here — after all register programming, before the payload — means the slow phase of boot pays no cache cost it would only invalidate later, and everything after this point runs fast. `cache_info` reports the geometry and state so the console log records what the build actually got.

### The interrupt controller: mask everything, then choose

`irqc_init` is the step where the file stops assuming and starts deciding. Its shape is the standard one for embedded interrupt controllers:

**`irqc.c` · excerpt (anonymized, standard CSRs only)**

```c
void irqc_init(void)
{
	/* Mask all interrupts at the controller */
	sys_write32(IRQ_MSK_0, 0xffffffff);
	sys_write32(IRQ_MSK_1, 0xffffffff);
	sys_write32(IRQ_MSK_2, 0xffffffff);

	/* Vector mode: bit 0 of mtvec selects the mode */
	mtvec_val = (uintptr_t)&trap_vector_table;
	mtvec_val |= 0x01;

	__asm__ volatile (
		"csrrc zero, mstatus, 0x8 \n\t"  /* clear global MIE */
		"csrw  mie, zero       \n\t"  /* mask individual machine interrupts */
		"csrw  mtvec, %0       \n\t"  /* install the vector table */
		"li   t0, 0x880        \n\t"  /* MTIE (bit 7) + MEIE (bit 11) */
		"csrs mie, t0          \n\t"
		"li   t0, 0x3          \n\t"  /* platform power CSR: external IRQ
		                               * wakes the core from sleep */
		"csrw  <pm-csr>, t0    \n\t"
		"li   t0, 0x6008       \n\t"  /* mstatus.FS = dirty + MIE */
		"csrs mstatus, t0      \n\t"
		:
		: "rK"(mtvec_val)
		: "t0"
	);
}
```

Read the order inside the function — it is the same principle as the module order, one level down:

1. **Mask every source at the controller first** (three 32-bit mask registers, all ones). Pending sources from a previous boot cannot fire while masked, no matter what the CPU-level enables say.
2. **Clear the CPU-level enables** (`mstatus.MIE`, then `mie`) so the window between masking and table installation is quiet at both levels.
3. **Install the vector table** in `mtvec` with the vectored-mode bit set — the earlier article covered the `base + 4 × cause` arithmetic.
4. **Enable selectively**: only the machine timer and machine external interrupts (`mie` bits 7 and 11). Everything else stays masked until a driver claims it.
5. **Two platform touches**: a power-management CSR that lets an external interrupt wake the core from its `wfi` sleep (the address is chip-specific, hence the placeholder), and — under `ENABLE_HARDFLOAT` — the `mstatus.FS` field set to *dirty* in the same write that re-enables `MIE`. The floating-point unit is "off" until `FS` says otherwise; a hard-float build that never sets `FS` executes its first FP instruction into a disabled unit.

The mask-all-then-choose pattern is the one to copy: masking at the source before touching the destination means no interrupt can arrive *during* the reconfiguration window, when the vector table is being rewritten and handlers are not yet installed.

### The payload comes out of reset last

`accel_init` is the last call, and the only one that touches the payload. Its shape is a classic reset handshake:

**`accel.c` · excerpt (anonymized)**

```c
void accel_init(void)
{
	accel_reset();        /* assert reset on every sub-block ... */
	accel_interrupt_init(); /* ... then give it a trap route */
}

void accel_reset(void)
{
	/* two reset-enable registers in the system controller cover
	 * the sub-blocks: DMA engines, MAC array, LUT unit,
	 * transcendental unit, datapath */

	/* assert reset */
	sys_write32(RST_EN_A, sys_read32(RST_EN_A) & ~rst_bits_a);
	sys_write32(RST_EN_B, sys_read32(RST_EN_B) & ~rst_bits_b);

	/* delay: a short loop that reads the register back */
	for (i = 0; i < 100; i++)
		rst_vals = sys_read32(RST_EN_A);

	/* de-assert reset */
	sys_write32(RST_EN_A, rst_vals | rst_bits_a);
	sys_write32(RST_EN_B, sys_read32(RST_EN_B) | rst_bits_b);
}
```

Assert, wait, de-assert: the sub-blocks' internal reset synchronizers need the reset to be *held* for real time, not just toggled in one bus transaction, and the read-back loop is a cheap way to burn those cycles without a timer. Then the accelerator gets its interrupt registration — which is why this call cannot move earlier: a block released from reset with no trap route installed will take its first completion interrupt into whatever `mtvec` happened to point at.

Why is the payload *last*? Because it is the only step that needs *everything*: clocks from `sys_init`, a working trap route from `irqc_init`, a DMA path, and caches on for speed. Releasing it earlier buys nothing and risks a block running while its dependencies are still being rewired under it.

## Why the order is not negotiable

Five principles carry the whole sequence, and they generalize to any bring-up you write:

1. **Memory before code.** The stub's zeroing and copying must finish before the first constructor runs — constructors write to statics.
2. **Clocks before anything with a baud rate or a bus.** Every peripheral's timing derives from the clock tree; `sys_init` is first among the modules for that reason.
3. **Controller before clients.** The interrupt controller is installed before the first module that registers an ISR; masking at the source precedes every enable.
4. **Fast memory before the hot path.** Caches come on after register programming, before the payload — the slow phase pays nothing, the fast phase gets everything.
5. **Payload last.** The block the firmware exists to drive is released from reset only when every dependency above it is provably up.

And the failure signatures when the order breaks — the debugging table you'll want pinned next to the sequence:

| Symptom | First suspect |
|---|---|
| Static objects or library state corrupt, failures far from boot | Constructor arrays never walked, or boundary symbols unresolved — the `weak` references made it a silent zero-length loop |
| Correct on cold boot, wrong after a warm restart | BSS not zeroed, `.data` not copied, or a stale `mtimecmp` left armed |
| Garbage or nothing on the console | UART initialized before the clock tree, or wrong board variant's clock config |
| Hang inside `accel_init` | A sub-block still clock-gated or held in reset — check the `sys_init` clock configuration for the actual board |
| Interrupt storm immediately after `irqc_init` | Mask registers not written before the selective enable |
| FP corruption or an illegal-instruction fault on the first float | `mstatus.FS` never enabled in a hard-float build |
| Delays and `usleep` misbehave by a constant offset | Timer compare left armed from a previous boot; `mtimer_disable` missing |

## What to call this

There is no single official name, because the stage predates naming — but the pieces have established names, and knowing them tells you where to look in other codebases:

| What | Conventional name |
|---|---|
| The assembly stub: `sp`/`gp`, BSS, data copy, jump to C | **crt0** / startup code |
| Walking the constructor arrays | **constructor dispatch** / init-array run |
| The hosted equivalent that does all of it for you | `__libc_start_main` |
| The ordered peripheral sequence | **BSP / board bring-up**, hardware init sequence |
| The whole span, reset to `main` | **bootstrap**, **early boot**, **startup sequence** |

Two framing notes. First, RISC-V makes no architectural promise about any of this: the specification defines the reset vector's *existence* and the machine-mode CSRs, but not what is alive at reset, not the CSR reset values, and not the clock hardware. Every platform answers those questions its own way — which is exactly why each vendor's firmware grows its own `init.c`. Second, on application-processor SoCs an equivalent M-mode stage exists inside the SBI firmware (OpenSBI and friends): it brings up the hart, then hands a prepared environment to the supervisor-mode payload. The OS never sees it. On microcontroller-class parts, as in our case study, this file *is* the firmware's startup — there is nothing underneath it.

## A checklist for your own image

If you are writing the startup for your own target, this is the audit that matches the sequence above:

1. **Cold boot and warm boot both work.** Warm restart is the test that exposes un-zeroed BSS, un-copied `.data` and stale timer compares in one shot.
2. **Break after the BSS clear** and inspect a zero-initialized global; break before `main` and inspect an initialized one.
3. **Prove the constructors ran** — set a flag inside one, check it at `main`. Then check what happens when the array symbols are missing: with `weak` references you get a silent no-op; decide whether that is what you want.
4. **Interrupts are masked at both levels** until the vector table is installed, and the mask-all-then-selective-enable order is intact.
5. **Audit the sequence against the dependency table**, not against habit. Every edge in your bring-up should have a name you can state out loud: "X needs Y because …".
6. **The payload is released last**, with a held reset and an installed trap route.

The firmware article ended with one counter reaching `main` and one interrupt path feeding it. This part filled in everything between the reset jump and that `main`: the runtime the language assumes, and the hardware the image has to build. The next boundary is where this firmware meets the outside world — a heap request leaving machine mode through `ecall`, which [we traced separately]({{ '/riscv-ecall/' | relative_url }}).
