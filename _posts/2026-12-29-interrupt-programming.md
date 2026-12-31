---
title: "[NPU Programming - Part 1]: Interrupt deep dive"
date: 2026-12-29 23:00:00 +0000
permalink: /interrupt-programming/
tags: [riscv, bare-metal, firmware, interrupts]
description: "How a RISC-V core takes an interrupt: the CSRs hardware writes, the vector table and its slots, the entry wrapper that bridges to C, identify–dispatch–ack at the controller, and mret back."
---

# Interrupt deep dive
{:.no_toc}

**On this page**

* placeholder
{:toc}

An interrupt is the core's only contract with the outside world. Everything the firmware does — service a DMA completion, wake from a timed sleep, notice a peripheral's flag — begins with the core suspending whatever it was doing and jumping to code *you* chose. Between the event and your C function there is a chain: pending bits, enable bits, a vector table, a hand-written entry wrapper, a dispatch loop, an acknowledge, and a return instruction that is not `ret`.

This part walks the whole chain, hop by hop, on RV32 in machine mode. The code traces are excerpts from a commercial firmware image for a neural-network accelerator SoC, anonymized at the hardware level — chip names and register addresses are removed; the code structure is real. [Part 2]({{ '/crt-startup/' | relative_url }}) shows where this setup lives inside a full board bring-up — here we stay on the core side and go deep.

The path, in one diagram:

```text
peripheral / timer event
   │
   ▼
pending bit set (controller status / mip)
   │   pending AND enabled at three levels?
   ▼
trap taken at the next instruction boundary
   │   hardware writes: mepc, mcause, mstatus, pc ← entry
   ▼
vector table slot            base + 4 × cause
   │   j handler
   ▼
entry wrapper                frame + save registers
   │   call
   ▼
C handler / dispatcher       identify source, service, ack
   │   return
   ▼
wrapper restores registers
   │
   ▼
mret                         pc ← mepc, MIE ← MPIE
```

## The core's side: three enables and six registers

An interrupt becomes a trap only when **three** conditions hold at an instruction boundary:

1. The source is **pending** — the controller (or the core's own timer) has a status bit set. On the core side these pending bits are visible in `mip`.
2. That source is **enabled** — the corresponding bit in `mie` (machine interrupt enable) is set.
3. Interrupts are **globally on** — `mstatus.MIE` (bit 3) is set.

Mask any one of the three and the event simply waits: pending bits are *level-like*, not lost. An interrupt that arrives while masked stays pending and fires the moment the last mask clears. This is the fact that makes "mask everything first, enable selectively later" a safe bring-up pattern — [Part 2]({{ '/crt-startup/' | relative_url }}) builds on it.

When the trap is taken, the **hardware** writes a fixed set of control-and-status registers (CSRs) before your first instruction runs:

| CSR | Address | What the hardware writes / what it holds |
|---|---|---|
| `mepc` | `0x341` | Resume point. For an interrupt: the next instruction that would have executed. For an exception: the faulting instruction itself. |
| `mcause` | `0x307` | Why: top bit set = interrupt, clear = exception; the rest = the cause number. |
| `mstatus` | `0x300` | `MPIE` ← old `MIE`; `MIE` ← 0 (interrupts off during the handler); `MPP` ← previous privilege mode. |
| `pc` | — | ← the trap entry address, computed from `mtvec`. |
| `mtvec` | `0x305` | (Read by hardware.) Trap vector: base address + 2 mode bits. |
| `mie` / `mip` | `0x304` / `0x344` | (Unchanged by hardware.) Per-source enables and pending bits. |
| `mscratch` | `0x340` | (Unchanged.) A scratch register for software's use — commonly the trap stack pointer. |

The contract these writes establish: **`mret` resumes the interrupted program exactly where it stopped, with interrupts in the state they had before the trap.** `mret` does three things: `pc ← mepc`, `MIE ← MPIE`, `MPIE ← 1`. Everything between trap entry and `mret` must preserve that promise — which is the entry wrapper's whole job.

## One register, two kinds of event

`mcause` carries both interrupts and exceptions, distinguished by its top bit — bit 31 on RV32. The codes that matter for a machine-mode firmware image:

| Cause | Kind | Meaning |
|---|---|---|
| 1 | interrupt | Software interrupt (supervisor view; unused in single-mode firmware) |
| 2 | exception | Illegal instruction |
| 3 | exception | Breakpoint (`ebreak`) |
| 4 / 5 | exception | Load address misaligned / load access fault |
| 7 | exception / interrupt | Store-AMO access fault (exception) · **machine timer** (interrupt, top bit set) |
| 11 | exception / interrupt | **Environment call from M-mode** (exception) · **machine external** (interrupt, top bit set) |
| 12–15 | exception | Page faults (only relevant if an MMU exists) |

Two consequences shape everything downstream:

- **Exceptions are synchronous** — they are caused by an instruction, and `mepc` points *at* that instruction. **Interrupts are asynchronous** — they are taken *between* instructions, and `mepc` points at the *next* one. The handler must treat the two exit paths differently; we'll see exactly how.
- On RV32 the interrupt flag is the **sign bit** of `mcause`, so a single `bltz` tests "was this an interrupt?" The real firmware uses precisely this idiom at the top of its trap entry:

```asm
    csrr    a5, mcause           /* read mcause */
    bltz    a5, _halt            /* test for interrupt (most significant bit is set) */
```

Two instructions are doing the work. **`csrr a5, mcause`** is a *CSR read* — it copies the named control register into a general-purpose register (`a5`). It belongs to the small family that is the only way software touches the CSRs in the table above: `csrr` reads a CSR, `csrw` writes one, and `csrrw` does both in a single atomic step — write a new value, get the old one back — which is exactly what the lock-free stack-pointer swap below needs. (**`bltz a5, _halt`** is *branch if less than zero*: it jumps to `_halt` when the signed value in `a5` is negative. Because the interrupt flag is bit 31, the sign bit, a negative `mcause` *means* "this was an interrupt," so one `bltz` classifies the trap with no mask or compare.)

Here the test *halts* the machine — this entry is the exception handler, and an interrupt arriving here means the vector table or `mtvec` was misconfigured. More on that guard below.

## Setting up the vector table

`mtvec` holds the base address of the trap vector in its upper bits and the mode in bits `[1:0]`:

| Mode | Value | Interrupts go to | Exceptions go to |
|---|---|---|---|
| Direct | `0` | `BASE` | `BASE` |
| Vectored | `1` | `BASE + 4 × cause` | `BASE` |

In **vectored mode** the hardware does the dispatch: cause 7 (machine timer) lands at `BASE + 28`, cause 11 (machine external) at `BASE + 44`. No software reads `mcause` to find out *which* interrupt fired — the address already encodes it. **All synchronous exceptions still go to `BASE`**, regardless of cause number, because exceptions don't have per-cause slots in vectored mode. In **direct mode** everything lands at `BASE` and software decodes `mcause` itself — simpler table, slower and bulkier entry path.

Each slot must be at least **4 bytes** wide, and `BASE` must be 4-byte aligned (bits `[1:0]` carry the mode). What fits in 4 bytes? Exactly one jump. So a slot contains `j handler`, and the real firmware's table looks like this:

**`intr_vec.S` · anonymized excerpt**

```asm
    .section .text.ivec
    .option push
    .option norvc            /* slots must stay 4 bytes: no compressed instructions */

_vec_table:
    j _start                 /* reset vector: the boot PC lands here */
    ebreak
    ebreak
    ebreak

_mtvec_start:                /* mtvec ← this address | 1 (vectored) */
    j _mse_hdlr              /* slot 0: ALL synchronous exceptions land here */
    ebreak                   /* slot 1: software interrupt (unused) */
    ebreak                   /* slot 2: reserved */
    ebreak                   /* slot 3: machine software interrupt (unused) */
    ebreak                   /* slots 4-6: exceptions never use slots in vectored mode */
    j mti_isr                /* slot 7: machine timer interrupt */
    ebreak                   /* slots 8-10 */
    j mei_isr                /* slot 11: machine external interrupt */
    /* ...dozens more ebreak slots for platform-defined causes... */
.option pop
```

Read the structure, because every choice in it is load-bearing:

- **`.option norvc`.** With the compressed-instruction extension enabled, an assembler may shrink `j` to a 2-byte `c.j` — and a 2-byte slot breaks the `4 × cause` arithmetic, misaligning every slot after it. Disabling compression inside the table section is mandatory, not stylistic.
- **Slot 0 is the exception handler.** Vectored mode sends *all* exceptions to `BASE`, so slot 0's jump target receives illegal instructions, breakpoints, misaligned accesses, M-mode `ecall`s — everything synchronous. The handler must therefore decode `mcause` itself (next section).
- **Slots 7 and 11 jump straight to C functions.** `mti_isr` and `mei_isr` are ordinary C functions compiled with the compiler's trap attribute (below), so the table can jump to them directly — no hand-written assembly in between.
- **Unused slots hold `ebreak`, not nothing.** If an unwired cause ever fires, executing `ebreak` raises a breakpoint *exception* (cause 3), which vectored mode routes to slot 0 — the exception handler prints the cause and halts deterministically. An empty slot would instead fall through into the *next* cause's handler: the wrong code, running with the wrong context, often with no diagnosable symptom at all.
- **The reset vector shares the section.** The boot PC lands at `_vec_table`, whose first word jumps to startup; `_mtvec_start` begins 16 bytes in, and `mtvec` is programmed with *that* address — never with the section start. Where reset actually lands is a platform contract (boot ROM, loaded stub, or the table itself); what matters is that the two addresses are distinct and both correct.
- **The table extends to every cause the platform defines.** The real image carries dozens of trailing `ebreak` slots for vendor-defined interrupt causes; a short table is a landmine, because a custom cause with no slot lands on… whatever follows.

The mode bit is written once, at bring-up:

```c
    mtvec_val = (uintptr_t)&_mtvec_start;
    mtvec_val |= 0x01;              /* mode: vectored */
    /* csrw mtvec, mtvec_val  — see Part 2 for where this sits in the sequence */
```

## When an interrupt arrives: the hardware sequence

Let's watch one machine-timer interrupt with real numbers. Setup is already done: `mtvec = _mtvec_start | 1`, `mie.MTIE` (bit 7) set, `mstatus.MIE` set, and `mtimecmp` programmed with a deadline. The free-running counter `mtime` reaches it:

1. **Pending.** The core raises `mip.MSIP` because `mtime ≥ mtimecmp`. Note what this bit is: the timer's pending flag *is* the compare comparison, live. There is no latch to clear — advancing `mtimecmp` past `mtime` drops the pending bit by itself.
2. **Enabled.** `mip.MSIP` ∧ `mie.MTIE` ∧ `mstatus.MIE` — all three true, so at the next instruction boundary the trap is taken.
3. **Hardware writes** (RV32 values):

```text
mepc    ← pc of the next instruction in the interrupted program
mcause  ← 0x80000007          (interrupt flag | cause 7)
mstatus ← MPIE ← 1, MIE ← 0   (old enable saved, interrupts now off)
pc      ← mtvec_base + 4×7    = _mtvec_start + 28   (slot 7)
```

4. **The slot executes** `j mti_isr` — one instruction, and the hardware's dispatch is complete.
5. From here it's software: the entry wrapper, the handler, the ack, `mret`.

Two properties of step 3 deserve emphasis. **`MIE` is cleared by hardware**, so by default no second interrupt can nest inside the first — the handler runs atomically with respect to other interrupts. And **`mcause`/`mepc` are single-instance registers**: a second trap would overwrite them, destroying the first handler's resume point. That pairing — MIE off, one set of trap CSRs — is why bare-metal firmware usually forbids nesting outright (below).

### Sleeping with `wfi`

The companion instruction is `wfi` — **Wait For Interrupt**. It is not a CSR but an instruction in the SYSTEM opcode space, a sibling of `ecall`, `ebreak` and `mret`. It parks the hart in a low-power idle until something worth trapping on appears, then resumes at the instruction right after it — the standard "wait for the next tick" in a timer-driven loop:

```c
mtimer_set_deadline(next_tick);   /* program mtimecmp */
__asm__ volatile("wfi");          /* idle until something wakes us */
/* ...re-check the real condition here... */
```

Three properties govern its use, and each is a reason not to trust `wfi` blindly:

- **It is a hint, not a command.** The spec lets an implementation treat `wfi` as a no-op — a core that would rather keep running simply falls through. Correctness must never depend on `wfi` actually sleeping.
- **The wake rule is implementation-defined.** A core typically wakes on an interrupt that is both pending (`mip`) and enabled, but many platforms also wake on *masked* pending sources — a "wake-enable override" that pulls the core out of idle while the source stays masked from trapping (it then simply remains pending until unmasked). [Part 2]({{ '/crt-startup/' | relative_url }}) shows one such override being programmed during bring-up.
- **It acknowledges nothing.** When the core wakes, the event is still pending — or was never taken because it was masked. A wakeup says only that *something* happened, not *what*. The wake and the reason for it are decoupled.

The last property dictates the shape of every `wfi` loop: re-read the real state after each wake, and go back to sleep if the condition still is not met.

```c
while (!condition_met) {
    wfi;                          /* wake for ANY reason */
    /* the ISR set a flag or counter — re-check it here */
}
```

A spurious wake — a masked source, an implementation-defined event, or a no-op `wfi` — is harmless: the loop re-checks, finds the condition unmet, and sleeps again. And `wfi` is not a return; it touches neither `mepc` nor `mret`. If the waking interrupt is enabled and globally on, *taking* it is a separate event: hardware traps, writes the trap CSRs, and you eventually `mret` back to the instruction after the `wfi`. The interrupt path and the poll path must agree on the same state, because `wfi` guarantees neither.

## The entry wrapper: bridging hardware to C

The slot's jump lands on an **entry**. Before any C code runs, three things must happen: a stack frame must exist, the interrupted program's registers must be saved, and — if the C side may use floating point — the FP state must be saved too. The hardware saves *none* of these.

There are two routes to a working entry:

**Route 1 — the compiler writes it.** A C function declared with the trap attribute gets a generated **prologue** — the entry sequence that allocates the stack frame and saves the registers the handler is about to use — and a matching **epilogue** that restores them and returns:

```c
void mti_isr(void) __attribute__ ((interrupt ("machine"), section (".text.isr")));
```

The attribute tells the compiler this function is a trap entry: it emits the register saves, ends with `mret` instead of `ret`, and applies the trap calling convention. The real image uses this route for both its ISRs — which is why the vector table can `j mti_isr` straight into C. The price is whatever the compiler's generated wrapper happens to save: you don't get to choose the frame layout, skip saves for registers you know are unused, or switch stacks.

**Route 2 — hand-written assembly.** Full control, and required whenever the entry must *do* something beyond save/dispatch/restore. The real image's exception entry is one; here is its skeleton, anonymized:

**`exception_hdlr.S` · anonymized excerpt**

```asm
_mse_hdlr:
    addi    sp, sp, -192         /* trap frame on the CURRENT stack */
    sw      ra, 188(sp)
    sw      t0, 184(sp)
#ifdef ENABLE_HARDFLOAT
    frcsr   t0                   /* FP control/state register */
    sw      t0, 180(sp)
#endif
    sw      t1, 176(sp)
    /* ... t2, s0, a0-a7, t3-t6 saved; under hardfloat also
          ft0-ft11, fa0-fa7 ... */
    csrr    a5, mcause
    bltz    a5, _halt            /* an interrupt here = misconfiguration */
    /* ... dispatch on mcause: see next sections ... */

_mse_exit:
    /* ... every saved register restored, sp returned ... */
    addi    sp, sp, 192
    mret
```

Each piece answers a question you will be asked:

- **Why build a frame on the *current* stack?** This is single-context bare metal: there is one stack, and the trap frame lives below whatever `sp` the interrupted code had. It is safe as long as the frame fits in the stack's remaining headroom. The alternative — the classic technique — is to keep a dedicated trap stack pointer in `mscratch` and swap `sp` to it at entry and back at exit; that matters for multi-context systems and for deep handler call chains, and it is one `csrrw` in the prologue. This image doesn't need it.
- **Why save `ra`, `t0`–`t6`, `a0`–`a7`?** Those are exactly the registers the C calling convention lets a callee clobber. The interrupted program is entitled to find all of them unchanged after `mret`; the handler is free to use them, so the wrapper must. `s0`–`s11` are callee-saved and need no saving *unless the wrapper itself uses them* — this one repurposes `s0`, so it saves it first.
- **Why save FP registers?** Hardware saves nothing on trap. If the handler — or any C function it calls — touches `ft0`–`ft11`/`fa0`–`fa7`, the interrupted program's FP state is gone unless the wrapper saves it. And saving is only legal if the FP unit is *on*: `mstatus.FS` must be non-zero. [Part 2]({{ '/crt-startup/' | relative_url }}) shows the bring-up setting `FS` to dirty in the same write that re-enables `MIE` — a hard-float build that forgets it executes its first FP instruction into a disabled unit.
- **Why `mret` and not `ret`?** They return to different places under different contracts. `ret` is a *function* return — a pseudo-instruction for `jr ra`, jumping back to whoever called this function. `mret` is a *trap* return: it jumps to `mepc` (wherever the interrupted program stopped) and restores `MIE` from `MPIE`, putting interrupts back exactly as they were before the trap. The resume point was never in `ra`, so a handler that ends with `ret` "returns" to garbage — and even if `ra` happened to hold the right address, `ret` would still leave `MIE` in the wrong state.

The 192-byte frame is the wrapper's private layout — what matters is that every save has a mirrored restore, and that the offsets used by C code (next section) match.

## Exceptions need a different exit: advancing `mepc`

The interrupt path is done: hardware put the resume point in `mepc`, and `mret` will land exactly on the next un-executed instruction. The exception path is different, and this is the subtlety that bites everyone once:

> For an exception, `mepc` points **at the faulting instruction itself**. An `mret` without adjustment re-executes it — and faults again. Forever.

So an exception handler must advance `mepc` past the instruction *before* returning, and instruction length matters: with the compressed extension an instruction is 2 or 4 bytes, and the handler can't know which without looking. The real image sniffs the instruction at `mepc`:

**`exception_hdlr.S` · anonymized excerpt (exception exit)**

```asm
_mse_exit:
    csrr    t0, mepc
    lb      t1, 0(t0)            /* load the first byte of the faulting instruction */
    li      t2, 0x3
    and     t1, t1, t2           /* lowest two bits */
    bne     t1, t2, _inc_2byte   /* != 0b11  →  16-bit instruction  → +2 */
    addi    t0, t0, 2
_inc_2byte:
    addi    t0, t0, 2            /* common +2; 32-bit instructions take one extra +2 */
    csrw    mepc, t0
```

The encoding trick: in RISC-V's 16/32-bit instruction formats, the lowest two bits of the first byte are `0b11` exactly for 32-bit instructions. The code adds 2 unconditionally and adds 2 more only for the 32-bit case — a common-step optimization that keeps the two paths adjacent. Interrupt entries skip this entirely: their `mepc` is already correct, which is another reason the two paths must not share an exit.

### The exception that is a service request

One "exception" is not a fault at all: cause 11, **environment call from M-mode** (`ecall`). Firmware uses it as a syscall door — the interrupted code requests a service and the trap handler provides it. The real image's handler dispatches on the syscall number in `a7` and services a heap-growth request:

```asm
    li      a6, 11
    bne     a5, a6, mse_print          /* cause 11 = ecall from M-mode? */
    li      a4, SYS_brk                /* 214 in newlib: heap growth */
    bne     a4, a7, unhandled_ecall    /* a7 carries the syscall number */
    jal     lc_sbrk                    /* char *lc_sbrk(char *heap_end) */
    sw      a0, 164(sp)                /* result → the saved-a0 frame slot */
    j       _mse_exit
```

Note the return-value channel: `a0` (the convention's return register) is written into the **saved-`a0` slot of the trap frame**, so when the wrapper restores registers, the interrupted program finds `a0` holding the service result — as if the call had returned normally. And `_mse_exit` advances `mepc` past the `ecall` itself, so `mret` resumes at the instruction *after* the request. We traced this exact heap path end to end in [From ecall to mret]({{ '/riscv-ecall/' | relative_url }}) — including a register-restore bug that successful growth could hide.

And remember the guard at the top of this entry: `bltz a5, _halt`. This handler receives *only* exceptions in vectored mode; an interrupt landing here means the table, the mode bits, or the alignment is wrong — so it stops the machine with diagnostics instead of misprocessing an interrupt through exception logic. "Halt loudly on impossible states" is a bring-up value worth copying.

## From entry to C: identify, dispatch, ack

For interrupts, the core tells you the *class* (`mcause`) — but not the *device*. Many peripheral interrupt lines are aggregated by the platform's **interrupt controller** into the single core-level machine-external line (cause 11). The controller owns per-source pending/status, mask, and clear registers; the firmware owns the mapping from source number to C handler.

### Registration order is a correctness property

The real image's install routine — anonymized, but the order is the lesson:

**`irqc.c` · anonymized excerpt**

```c
void irqc_install(unsigned irq, irq_fn hdlr)
{
    /* 1. Store the handler BEFORE the source can fire */
    irq_handlers[irq] = hdlr;

    /* 2. Clear any stale pending from a previous boot (write-1-to-clear) */
    sys_write32(IRQ_RSTS_0 + reg_ofs, mask);

    /* 3. Unmask this source at the controller */
    cur_mask = sys_read32(IRQ_MSK_0 + reg_ofs);
    sys_write32(IRQ_MSK_0 + reg_ofs, cur_mask & ~mask);

    /* 4. Enable the controller's output line to the core */
    val = sys_read32(GBL_CTRL);
    sys_write32(GBL_CTRL, val | GBL_CTRL_ENABLE_BIT);
}
```

Steps 1 and 3 are the pair that matters: **a handler must be in the table before its source is unmasked.** Reverse the order and there is a window where the source fires into a NULL slot — either a skipped event or a jump through a null pointer, depending on what the dispatcher does with a missing handler. Step 2 is the warm-restart lesson in miniature: pending bits survive reboots, so a source carried over from the previous boot must be cleared before it can surprise you.

### Dispatch: scan, call, clear — in that order

The external ISR is a flat scan over the controller's status registers:

**`irqc.c` · anonymized excerpt**

```c
void mei_isr(void)
{
    for (irq_num = reg_ofs = 0; reg_ofs <= 8; reg_ofs += 4) {
        /* Read irq status: which of these 32 sources is pending? */
        sts = sys_read32(IRQ_STS_0 + reg_ofs);

        if (sts) {
            for (i = 0; (i < 32) && (irq_num < IRQ_MAX); i++, irq_num++) {
                if ((sts >> i) & 1) {
                    if (irq_handlers[irq_num])
                        irq_handlers[irq_num]();       /* dispatch */

                    /* Clear interrupt — AFTER the service ran */
                    sys_write32(IRQ_RSTS_0 + reg_ofs, 1u << i);
                }
            }
        }
    }
}
```

**Clear after dispatch, not before.** Most peripherals assert their line *level*-style: the flag stays set until software clears it at the device. If you cleared the controller's copy before servicing, the device would re-assert mid-handler and you would take the interrupt again immediately — a livelock that looks like "the ISR runs forever." Clearing *after* the service means a device that raises a new event during servicing is simply caught by the next scan or the next interrupt. (Edge-triggered sources with latched controller bits invert this slightly — ack early, service late — but the default posture for level semantics is: service, then clear.)

A field note from the same file, because real firmware accumulates real scars:

```c
#pragma GCC push_options
/* NOTE: Place this ISR at the end of source file so that the
 *       alignment pragma will not affect other functions */
#pragma GCC optimize ("align-functions=8")
```

The ISR's entry is jumped to from the vector table and wrapped by the trap attribute; alignment requirements around such entries are toolchain-specific, so the image pins alignment to 8 bytes for this file only — and parks the pragma at the end so it doesn't silently inflate every other function in the translation unit.

### The timer ISR: one-shot, or re-arm?

The machine timer has no controller and no device flag — its "pending" bit is the live `mtime ≥ mtimecmp` comparison, so "acking" it means **moving the deadline**. Two legitimate patterns:

```c
/* Pattern A — one-shot: the requester re-arms. (The real image's timer ISR:) */
void mti_isr(void)
{
    mtimer_disable();   /* compare ← max: this interrupt can never fire again */
    mtimer_set_done();  /* wake the sleeper: it polls this flag after wfi */
}

/* Pattern B — periodic: the handler schedules the next tick itself. */
void mti_isr(void)
{
    mtimer_set_raw_time_cmp(mtimer_get_raw_time() + PERIOD);
    ticks++;            /* hand the main loop a counter, not a conversation */
}
```

Pattern A matches a "sleep for N microseconds" API: the sleeper sets the deadline, `wfi`s, the ISR fires once, disarms the compare and raises the done flag; the next sleep re-arms. Pattern B matches a periodic timebase: the handler's first job is to re-arm, or the timer fires exactly once and then falls silent — the single most common "my timer stopped" bug there is.

Whatever the pattern, the handler's contract with the main loop is a **flag or counter, not a conversation**: set volatile state, keep it short, never block. The main loop observes it after `wfi` or between polls.

### What a handler may and may not do

- **Keep it short.** Every cycle in the ISR is a cycle the interrupted program lost, and with `MIE` off, *other* interrupts wait too. The controller status read in `mei_isr` is a bus transaction — on a real SoC that can be the most expensive single instruction in the path. Measure it on your target; don't guess.
- **Defer heavy work.** Set a flag, push to a queue, let the main loop do the processing. An ISR that prints to a slow console over UART is a latency generator.
- **Respect the data race you create.** The main loop runs with interrupts *on*; the handler runs with them *off*. A shared non-volatile variable can be cached in a register across the very loop that reads it, and a multi-byte update in the main loop can be torn by a handler that reads it mid-update. Single-word updates are atomic on RV32 without the atomic extension; anything larger needs the main loop to mask the source around the critical section.

## Nesting: why bare-metal usually forbids it

Hardware clears `MIE` at trap entry, so by default interrupts are atomic with respect to each other — the handler cannot be interrupted by another handler. But nothing stops you from re-enabling inside the handler (`csrsi mstatus, 8`), and the moment you do, the single-instance trap CSRs become the problem: a second trap overwrites `mepc`, `mcause` and `MPIE` — **the first handler's resume point is destroyed**, and its `mret` returns to the wrong place (or to the second handler's context, corrupting both).

Nesting done correctly requires software to shadow the trap CSRs (save them on a per-depth stack) and give each depth its own trap frame. Some real-time systems do exactly this. Most bare-metal firmware instead keeps handlers short enough that nesting is never needed — and if a handler ever runs long enough to matter, that is the signal to move the work to the main loop, not to enable nesting.

## One tick, end to end

The whole article in a single trace. Setup, once, at bring-up: vector table installed, `mtvec ← _mtvec_start | 1`, `mie.MTIE` set, `mstatus.MIE` set, `mtimecmp` holding the first deadline. The main loop is between polls when the counter reaches the deadline:

| # | Event | `pc` | `mepc` | `mcause` | `MIE` | `MPIE` |
|---|---|---|---|---|---|---|
| 0 | main loop running | in main | — | — | 1 | 1 |
| 1 | `mtime ≥ mtimecmp` → `mip.MSIP` = 1 | in main | — | — | 1 | 1 |
| 2 | trap taken (hardware) | `_mtvec_start + 28` | next instruction in main | `0x80000007` | **0** | **1** |
| 3 | slot 7: `j mti_isr` | `mti_isr` entry | (unchanged) | (unchanged) | 0 | 1 |
| 4 | wrapper saves registers, calls C | in `mti_isr` | (unchanged) | (unchanged) | 0 | 1 |
| 5 | handler: re-arm compare, set flag | in `mti_isr` | (unchanged) | (unchanged) | 0 | 1 |
| 6 | wrapper restores; `mret` | **back in main** | consumed | (stale) | **1** | 1 |
| 7 | main loop re-checks its condition | in main | — | — | 1 | 1 |

Rows 2 and 6 are the entire hardware contract: entry writes the four registers and turns `MIE` off; `mret` spends them and turns `MIE` back on. Everything between is yours — and the only registers the interrupted program is entitled to miss are the ones your wrapper saved and restored.

## Setup checklist

1. **The table covers every cause you can enable.** All interrupt causes get a slot; slot 0 gets the exception handler (vectored mode sends every exception there); everything else gets `ebreak`, never a hole.
2. **Slots are 4 bytes.** `.option norvc` inside the table section; `mtvec`'s base 4-byte aligned; `mtvec` gets `base | mode`, never the section start if reset vectors share it.
3. **Three enable levels, all deliberate:** controller mask, `mie` bit, `mstatus.MIE`. Each has a reason to exist; masking at the controller is the coarsest and safest to start from.
4. **Handlers are registered before sources are unmasked**, and stale pending bits are cleared at install time.
5. **The wrapper saves what the ABI promises** (caller-saved registers, plus `s` registers the wrapper itself uses) **plus FP state in hard-float builds**, and `mstatus.FS` permits FP before any of it runs.
6. **Ack semantics match the device:** level-triggered sources are cleared after service; write-1-to-clear registers get their ones; the timer's "ack" is a new deadline.
7. **Exceptions advance `mepc`** past the faulting instruction (2 or 4 bytes — sniff the encoding); interrupts don't.
8. **Entries end in `mret`.** If you ever see `ret` in a trap path, that's a bug.
9. **No nesting** unless trap CSRs are shadowed and trap stacks are per-depth.
10. **Handlers hand off via flags/counters**, stay short, and never block.

## Failure signatures

| Symptom | First suspect |
|---|---|
| Timer fires once, then never again | Compare never re-armed (pattern B forgot), or one-shot contract broken by the sleeper |
| ISR re-enters immediately, forever | Device/controller flag not cleared after service; level line still asserted |
| Garbage or hang at the first interrupt of a cause | Missing slot (`ebreak` taken → breakpoint report) · `mtvec` misaligned · mode bit wrong · base programmed with the section start instead of `_mtvec_start` |
| Interrupts never taken at all | One of the three enable levels still masked; or pending cleared before it was ever seen |
| Main loop's variables corrupt after the first ISR | Wrapper didn't save a register the handler clobbered; or shared data torn (multi-byte update vs. handler read) |
| FP garbage inside the handler | FP registers not saved by the wrapper, or `mstatus.FS` left off |
| `mret` lands in the wrong place | Nested trap overwrote `mepc`; or an exception exited without advancing `mepc` (re-fault loop) |
| Machine halts with a breakpoint/exception report right after enabling a source | The cause has no real slot, or vectored-mode exceptions are being handled by the interrupt path |
| `wfi` never wakes | Wake source masked at the controller, or the platform's wake-override not programmed |

---

The chain from event to `mret` is short, and every link is checkable: pending, enables, table, wrapper, dispatch, ack, return. [Part 2]({{ '/crt-startup/' | relative_url }}) picks up the same core inside a full firmware bring-up — where this vector-table installation sits among clocks, consoles and DMA, masked-first and ordered — and shows what else startup must do before the first interrupt can be trusted at all.
