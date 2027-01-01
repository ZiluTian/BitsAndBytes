---
title: "[NPU Programming - Part 3]: Interrupt service in the NPU"
date: 2027-01-01 00:00:00 +0000
permalink: /npu-interrupt-service/
tags: [riscv, bare-metal, firmware, interrupts, npu]
description: "The NPU side of the interrupt chain: a mask/status register pair per block, the controller that aggregates them into the core's external line, and the service patterns — done flag plus wfi plus timeout, nested dispatch, mailbox interrupts — that turn a completion bit into something the main loop can consume."
---

# Interrupt service in the NPU
{:.no_toc}

**On this page**

* placeholder
{:toc}

[Part 1]({{ '/interrupt-programming/' | relative_url }}) followed one interrupt through the core: pending bits, enables, the vector table, the entry wrapper, the dispatch scan, the ack, and `mret`. It deliberately stopped at the controller's door — the scan that finds *which* source fired and calls its handler. [Part 2]({{ '/crt-startup/' | relative_url }}) showed where that whole setup sits inside a firmware bring-up, masked-first and ordered.

This part walks through the door — to the other end of the wire, where the events come from. When the payload is a neural-network accelerator, the interrupting "peripherals" are the accelerator's own blocks: an input DMA that has staged the feature map, a compute array that has finished a conv, an output DMA that has written the result back. The question is no longer *how the core takes an interrupt* — it is what **service** means when the event is "a layer is done": which registers hold the evidence, who is allowed to wake whom, what the handler is and is not allowed to do, and what happens when the same completion bit is consumed by polling instead of by a trap.

The code traces are excerpts from a commercial firmware image for a neural-network accelerator SoC, anonymized at the hardware level — chip names and register addresses are removed; the code structure is real.

The path, in one diagram:

```text
NPU block finishes its work        (IDMA · CMAC · SDP · LUT · ODMA · DMA …)
   │
   ▼
block status bit set               the block's own IRQ_STATUS  (e.g. OFM_OP_DONE)
   │   block's IRQ_MASK passes it?
   ▼
controller source pending          raw status → masked status
   │   controller mask + global enable pass it?
   ▼
core external line                 Part 1's chain takes over here:
                                   trap → dispatch scan → handler → ack → mret
   │
   ▼
block handler                      read block status → set done flag → clear status
   │
   ▼
waiter                             wfi wakes on  done flag | timeout flag
   │
   ▼
main loop                          consume the flag, re-arm, run the next layer
```

Every arrow in that diagram is real code in the image we'll trace. The interesting part is the middle: the two-level register surface — a status pair *per block*, aggregated by a controller — and the three service patterns built on top of it.

## The NPU's interrupt surface: a status pair per block

The accelerator is not one device with one interrupt line. It is a chain of blocks — input DMA (IDMA), compute array (CMAC), pointwise stage (SDP), activation LUT, output DMA (ODMA), plus video DMA, a general DMA engine, watchdogs — and **each block owns its own `IRQ_MASK` / `IRQ_STATUS` register pair**:

- the **status** register latches, one bit per event, whatever the block has noticed: operation done, bus error, overflow, clip saturation…
- the **mask** register decides, per bit, whether a latched event may travel onward to the interrupt controller. One convention everywhere in this firmware: **mask bit set = masked**. The reset default of the mask register is all-ones — fail-closed.

Each block is wired to one line of the interrupt controller, and the source map names the lines by block:

**`interrupt_map.h` · anonymized excerpt**

```c
/* ... UART, timers, GPIO, ISP and friends fill the low numbers ... */

#define IRQ_NPU_WDT           (0x11)   /* NPU watchdog: early-warning interrupt  */
#define IRQ_NPU_NDMA          (0x13)   /* NPU's local DMA engine                 */
#define IRQ_NPU_MB            (0x14)   /* mailbox: message from the other core   */
#define IRQ_NPU_IDMA          (0x16)   /* input DMA:  IFM_OP_DONE                */
#define IRQ_NPU_CMAC          (0x17)   /* compute array                          */
#define IRQ_NPU_SDP           (0x18)   /* pointwise stage                        */
#define IRQ_NPU_LUT           (0x19)   /* activation LUT                         */
#define IRQ_NPU_CORDIC        (0x1a)   /* CORDIC engine (sqrt / div / norm)      */
#define IRQ_NPU_ODMA          (0x1b)   /* output DMA: OFM_OP_DONE                */
/* ... video paths fill the next range ... */
#define IRQ_NPU_VDMA          (0x2b)   /* video DMA: op done, SOF/EOF, errors    */
#define IRQ_NPU_WDT_TIMEOUT   (0x2e)   /* NPU watchdog: actual timeout           */
#define IRQ_NPU_TIMER         (0x31)
/* ... the map runs to every source the controller instance covers ... */
```

(The numbering is per SoC generation — a newer generation re-shuffles the same blocks to different numbers. What stays constant is the shape: **one controller line per block**, and the block's own register pair behind it.)

Two properties of this surface shape everything downstream:

- **The done bit is the only bit that gates execution flow.** "The layer is done" is not an opinion — it is a register bit. The IDMA's `IFM_OP_DONE` means the input feature map is fully staged; the ODMA's `OFM_OP_DONE` means the output feature map is fully written back to memory. Until `OFM_OP_DONE` is set, the output buffer may still be under DMA write — reading it early reads a half-written tensor. Every completion wait in the firmware keys off exactly this bit, which is why the bit's wiring is worth more attention than any other bit on the chip.
- **Done and error bits share one register.** The ODMA's status register carries `OFM_OP_DONE` at bit 0 and, above it, `OFM_AHB_ERR` (bus error during write-back) and `OFM_ADDR_WRAP_ERR` (a DMA address counter wrapped). The VDMA's carries op-done, start/end-of-frame, SRAM overflow, and the same two error kinds. The device model goes further and reports clip-saturation flags from every compute stage through its status register. Same register, same delivery path — which events a given firmware chooses to act on is its business, decided by the mask.

Reset defaults are **not** uniform, and this is the kind of detail that bites: the IDMA ships with `IFM_OP_DONE` *masked* (the driver must explicitly unmask it — see below), while the ODMA ships with its done bit unmasked but its two error bits masked. Reading the reset value of every block's mask register is a bring-up task, not a formality.

## The controller: where sources become one line

The core sees a single machine-external line (Part 1's cause 11). Behind it sits the **interrupt controller** — a block whose whole job is aggregation, masking, and acknowledgment. The firmware's register definitions, with their original comments intact — the comments are unusually direct:

**`irqc.h` · anonymized excerpt**

```c
#define IRQC_GBL_CTRL    (IRQC_BASE + 0x004)   /* global enable */
#define IRQC_TYPE        (IRQC_BASE + 0x008)   /* how many lines this instance has */
#define IRQC_IRQ_ID      (IRQC_BASE + 0x010)   /* pending flag + which source is pending */
#define IRQC_IRQ_MSK_0   (IRQC_BASE + 0x100)   /* mask: 1 = masked.  Reset: all ones */
#define IRQC_IRQ_RSTS_0  (IRQC_BASE + 0x120)   /* "raw status (use to clear interrupt)" */
#define IRQC_IRQ_MSTS_0  (IRQC_BASE + 0x140)   /* "masked status (use to read valid interrupt)" */
```

Read the two status comments again, because they are the lesson in miniature. The controller keeps **two** copies of every pending bit:

| Register | Content | Who uses it |
|---|---|---|
| `RSTS` — raw status | What the sources asserted, mask or no mask | Software **writes** it: write-1-to-clear acknowledges a source |
| `MSTS` — masked status | Raw status ∧ unmasked — what the controller will actually deliver | Software **reads** it: this is the dispatcher's scan target |

The dispatcher scans `MSTS`, not `RSTS`. A masked source is invisible there by construction, so the scan can never stumble onto an event the firmware deliberately ignored — the mask is not just a gate on the wire, it is also a filter on what the ISR sees. And `RSTS` is the ack channel: write a one to a bit, the controller's copy clears; write zeros and nothing happens (**W1C** — write-1-to-clear — the dominant acknowledge idiom in this whole firmware, at every level of the stack).

The controller also carries a few conveniences the traced image declines to use, and it is worth knowing they exist: `IRQ_ID` reports which source is pending and whether any source is pending at all, in hardware (a decode readback — the image scans instead, and scans are easier to reason about); `TYPE` reports how many interrupt lines this instance has, so software can query the hardware instead of hard-coding a count; and a bank of **SGI** registers — *software-generated interrupts*, a way for firmware to inject an interrupt deliberately. The mailbox driver's handler is even named `sgi_irq_handler`, for the concept of one core signaling another — but the image never pulls the SGI lever; its inter-core messages travel on ordinary external lines.

There are **two controller instances on this SoC**, one per core's power domain: the always-on domain's instance serves the system CPU, the NPU domain's instance serves the NPU-side CPU. The driver picks its base address at build time:

```c
#ifdef MAIN_CPU
#define IRQC_BASE_ADDR    SYS_IRQC_BASE_ADDR   /* always-on domain  */
#else
#define IRQC_BASE_ADDR    NPU_IRQC_BASE_ADDR   /* NPU power domain  */
#endif
```

Each instance has its own mask/status banks and its own source numbering. The NPU blocks' lines are wired to the NPU-side core's instance — which is where the firmware we'll trace runs.

Bring-up itself — mask everything, install the vector table, set the core-level enables — is the same masked-first sequence [Part 1]({{ '/interrupt-programming/' | relative_url }}) built and [Part 2]({{ '/crt-startup/' | relative_url }}) places in the boot order; no new rule is added here. One detail deserves a line: the mask bank's reset default is already all-ones, and `irqc_init` writes it anyway. That is not redundancy — it is a statement: *nothing fires until this code says so*, independent of whatever reset state the silicon or a previous boot left behind.

## Service pattern 1 — the done flag

The NPU driver's interrupt setup is the cleanest example of the whole design, and it is short. Two blocks get handlers — IDMA and ODMA — because those are the two ends of the data path, and "input ready" / "output written" are the only two moments the execution flow needs to know about:

**`npu.c` · anonymized excerpt**

```c
static volatile int odma_done = 0;
static volatile int idma_done = 0;

void odma_irq_handler(void)
{
    int status = sys_read32(REG_ODMA_ODMA_IRQ_STATUS);
    if (status & ODMA_ODMA_IRQ_STATUS_OFM_OP_DONE_BIT) {
        odma_set_done();                       /* odma_done = 1 */
    }
    sys_write32(REG_ODMA_ODMA_IRQ_STATUS, status);   /* W1C: write-back clears */
}

static void npu_interrupt_init(void)
{
    /* IDMA: unmask IFM_OP_DONE (bit 0) so it fires, then install */
    sys_write32(REG_IDMA_IDMA_IRQ_MASK, REG_IDMA_IDMA_IRQ_MASK_DEFAULT);
    sys_write32(REG_IDMA_IDMA_IRQ_MASK,
                REG_IDMA_IDMA_IRQ_MASK_DEFAULT & ~IDMA_IDMA_IRQ_MASK_IFM_OP_DONE_BIT);
    irqc_install(IRQ_NPU_IDMA, idma_irq_handler);

    /* ODMA: clear any stale done left by a previous boot, then install */
    sys_write32(REG_ODMA_ODMA_IRQ_MASK, REG_ODMA_ODMA_IRQ_MASK_DEFAULT);
    sys_write32(REG_ODMA_ODMA_IRQ_STATUS,
        sys_read32(REG_ODMA_ODMA_IRQ_STATUS) | ODMA_ODMA_IRQ_STATUS_OFM_OP_DONE_BIT);
    irqc_install(IRQ_NPU_ODMA, odma_irq_handler);
}
```

Nothing in this excerpt breaks Part 1's rules — the handler is the *flag-or-counter* contract, the clear is the after-service W1C, and `irqc_install` is the same store-handler → clear-stale → unmask sequence. What is new is the level at which the machinery operates, and two NPU-specific install details:

- **Stale status lives at the block level, too.** Part 1's warm-restart lesson cleared the controller's pending copy. Here the ODMA path also writes its *device* status (`status | DONE_BIT`) before installing, because an `OFM_OP_DONE` left over from a previous boot would otherwise be consumed by the first waiter as if the layer had just run.
- **Reset defaults differ per block.** The IDMA ships with `IFM_OP_DONE` masked, so the driver must unmask it explicitly — hence the two-step mask write (default first, then default-minus-bit-0). The ODMA's done bit is unmasked at reset; its two error bits are not.

### Waiting on the flag: done OR timeout

The flag is only half the pattern. Somebody has to wait for it, and a bare `while (!odma_done);` loop is how production firmware turns one lost interrupt into one dead machine. The real waiter is a race between the hardware event and a timeout:

**`rnpu_hwapi.c` · anonymized excerpt**

```c
static inline int npu_wait_odma_done(void)
{
    mtimer_clear_done();
    mtimer_set_raw_time_cmp(MTIMER_USEC_TO_CLOCKS(DMA_TIMEOUT_USEC));

    /* wait for either wake source: */
    WAIT_FOR_INTR_DONE(odma_is_done() | mtimer_is_done());

    if (1 == odma_is_done()) {
        mtimer_disable();          /* hardware arrived: disarm the timeout */
        odma_clear_done();         /* consume the flag                     */
    } else if (1 == mtimer_is_done()) {
        log_warn("odma wait timeout (%d) us", DMA_TIMEOUT_USEC);
        mtimer_clear_done();
    } else {
        mtimer_disable();
        log_warn("unexpected event");
    }
    return 0;
}
```

Walk the properties, because each one answers a failure mode:

- **Two wake sources, one wait.** The condition is the bitwise OR of the hardware's done flag and the machine timer's done flag — Part 1's Pattern-A timer ISR (`mtimer_disable(); mtimer_set_done();`) is already on standby as the timeout's engine. The loop exits when *either* is set; the consumer then determines *which*, in priority order: done first (the real event wins even if the timeout fired in the same window), timeout second.
- **The timeout makes a lost interrupt a logged warning, not a hang.** Note what the timeout path does *not* do: it does not fail the layer. It warns and returns — the caller proceeds with whatever is in the output buffer. Visibility was chosen over propagation; whether that is right depends on the caller, and knowing which choice the firmware made is part of reading it.
- **Re-arm discipline on every exit path.** Done path: disarm the compare (Part 1's one-shot timer) and clear the done flag. Timeout path: clear the timer's done flag so the next wait starts clean. The `else` branch — neither flag set after the loop exited — is defensive dead code: if it ever fires, something consumed a flag behind the waiter's back. Leaving it in, with a warning, is the honest shape.
- **The arming is race-free.** Compare the wait above with the timer driver's own sleep primitive:

```c
int mtimer_usleep(uint32_t usec)
{
    M_INTR_DISABLE();                              /* global interrupts off */
    mtimer_clear_done();
    mtimer_set_raw_time_cmp(...);                  /* arm the deadline      */
    M_INTR_ENABLE();                               /* back on               */
    WAIT_FOR_INTR_DONE(mtimer_is_done());
    return mtimer_is_done() ? 0 : -1;
}
```

Mask, clear, arm, unmask — the sequence that guarantees no interrupt is missed between arming and waiting. A version that arms without masking can lose the tick if an interrupt was already in flight; this one cannot.

### `wfi` has a debugger tax

The wait macro itself is the last piece, and it carries one of the best field notes in the image:

**`drv_util.h` · anonymized excerpt**

```c
/* Use WFI on condition that the WFI-bypass bit is not set */
#define WAIT_FOR_INTR_DONE(var) while ((var) == 0) { \
    if ((sys_read32(SC_CPU_CTRL) & WFI_BYPASS_EN_BIT) == 0) \
        __asm__ volatile ("wfi"); }

/* ...and the build-time alternative, used for JTAG debugging: */
#define WAIT_FOR_INTR_DONE(var) while ((var) == 0) {}
```

The wait macro keeps Part 1's loop shape — re-check the condition, sleep, repeat — but adds one operational twist: **`wfi` stops the core clock, and the debug module needs that clock to answer.** A core parked in `wfi` for too long is unreachable over JTAG — the OpenOCD manual, quoted almost verbatim in the source's comment block, warns about exactly this. So the firmware checks a CPU-control register's *WFI-bypass* bit on every loop iteration and only executes `wfi` when bypass is off; a build flag (`HARD_WFI=0`) forces the pure-spin variant for debug sessions.

Two more places the same scar appears: the timer driver's long-sleep function carries a comment telling you to prefer it over repeated microsecond sleeps "to prevent causing error to OpenOCD", and the boot self-check prints whether `wfi` will be used at all. Power management and debuggability are in tension on every bare-metal platform; this image just refuses to pretend otherwise.

## Service pattern 2 — nested dispatch

One controller line per block sounds tidy until you count the block's actual sources. The DMA engine has a done bit **per channel**; the video DMA has op-done plus start/end-of-frame plus overflow plus two error kinds; the watchdog has an early-warning interrupt *and* a timeout. So the block's handler is itself a mini-dispatcher — the controller's scan pattern, one level down:

**`ndma.c` · anonymized excerpt**

```c
static volatile int dma_done[MAX_DMA_CHAN] = {0};
static irq_fn    dma_irq_hdlr[MAX_DMA_CHAN] = {NULL};

void dma_isr(void)
{
    uint32_t i, sts;

    sts = sys_read32(REG_DMA_LITE_AHB_IRQ_STATUS); /* one read: all channels */

    for (i = 0; i < MAX_DMA_CHAN; i++) {
        if ((sts >> i) & 1) {
            dma_set_done(i);                       /* per-channel flag        */
            if (dma_irq_hdlr[i])
                dma_irq_hdlr[i]();                 /* optional per-channel cb */
        }
    }

    sys_write32(REG_DMA_LITE_AHB_IRQ_STATUS, sts); /* bulk W1C */
}

void dma_init(void)
{
    sys_write32(REG_DMA_LITE_AHB_IRQ_STATUS, 0xff); /* clear stale done bits  */
    sys_write32(REG_DMA_LITE_AHB_IRQ_MASK, ~0x0f);  /* unmask the channels used */
    irqc_install(IRQ_NPU_NDMA, dma_isr);
}

int dma_install(int ch, irq_fn hdlr)               /* second-level table */
{
    if (ch < 0 || ch >= MAX_DMA_CHAN)
        return -1;
    dma_irq_hdlr[ch] = hdlr;
    return ch;
}
```

The shape is **two-level dispatch**: the controller knows source → one function (`dma_isr`); the block knows channel → one flag, plus an optional callback registered by whoever started the transfer. One status read services any number of simultaneously-completing channels, and the per-channel flags let different waiters wait on different channels through the same `WAIT_FOR_INTR_DONE` macro.

Masking here is not just "off" — it is **selection**. The NDK-side driver that programs these DMA channels masks the done bits of *input* channels and leaves *output* channels unmasked:

```c
/* Disable interrupts for inputs */
if (!output) dma_reg->dma_ahb_irq_mask |= 1 << number;
```

A copy chain may move data through several channels; the only completion the firmware cares about is the one that lands the *final* result. Masking the intermediates means the core takes exactly one trap per useful event instead of one per hop. That is the mask register doing design work: deciding which events are expensive enough (a trap, a context save, a cache cold-start) to deserve waking the core.

The watchdog is the same pattern with a different payload, and it is the image's own test of the whole interrupt stack — install, fire, service, count, stop:

**`wdt.c` + `irq_test.c` · anonymized excerpt**

```c
void wdt_isr(void)
{
    uint32_t sts = sys_read32(WDT_BASE + WDT_IRQ_STATUS_OFFSET);

    if (sts & WDT_IRQ_STATUS_INTERRUPT_THR_IRQ_MASK) {
        if (wdt_irq_hdlr)
            wdt_irq_hdlr();                    /* the registered callback */
    }
    sys_write32(WDT_BASE + WDT_IRQ_STATUS_OFFSET, sts);   /* W1C */
}

/* the bring-up test's callback: feed the dog, twice, then stand it down */
static void wdt_test_isr(void)
{
    if (++wdt_cnt > 2) {
        wdt_stop();
        wdt_cnt = WDT_STOP_COUNT;
        return;
    }
    wdt_restart();
}
```

The WDT raises its *early-warning* interrupt at a threshold before its real timeout, and the callback's job is to restart (feed) it before the timeout becomes a reset. The test feeds the dog twice and stands it down on the third interrupt — a complete loop through the interrupt stack that ends with the machine in a known state, not merely "it fired once." Note also that the driver unmasks only the threshold source — the timeout is the watchdog's last resort, a machine reset that no mask can prevent.

## Service pattern 3 — the interrupt as IPC

The third pattern serves a different master: the other core. The SoC has a system CPU and an NPU-side CPU, and they exchange commands through a hardware **mailbox** — shared command/data registers, a request/finish lock pair that arbitrates write access between the two cores, per-direction interrupt lines, and a shared memory buffer for payloads too big for the registers. Each core listens on the line named after the *sender*: the system CPU installs the "mailbox from NPU-side core" source, and vice versa.

The receive side is where the service contract bends, and the bend is instructive:

**`core_mbx.c` · anonymized excerpt**

```c
void handle_mbx_irq_handler(void)
{
    u32 regData = sys_read32(MBX_BASE + INT_MASK);
    sys_write32(MBX_BASE + INT_MASK, regData | (1 << CORE_BIT));   /* mask self */

    /* copy the command out of the shared buffer */
    core_cmd.used     = txc_cmd.cmd->used;
    core_cmd.arg      = txc_cmd.cmd->arg;
    core_cmd.id       = txc_cmd.cmd->id;
    /* ...ret, ret_ready... */
    mbx_read();

    /* make sure msg_recvd read is atomic ! */
    if (core_cmd.id & 0xffff0000) {
        asm volatile("amoadd.w t0, %1, (%0)"
            : : "r" (&msg_recvd), "r" (1) : "memory", "t0");
    }

    sys_write32(MBX_BASE + INT_MASK, regData & ~(1 << CORE_BIT));  /* unmask */
}
```

Compare with the done-flag handler. There, the ISR set a flag and left — work deferred to the main loop. Here the ISR **does the work itself**: it copies the command out of the shared buffer before returning. Why the difference? Because a peer is waiting, and the shared buffer is about to be reused: the copy must happen while the message is guaranteed still there. The handler even masks the mailbox against itself for the duration of the copy — a critical section whose only members are the ISR and the mailbox hardware.

The flag it publishes afterwards — `msg_recvd` — is updated with an atomic fetch-add (`amoadd.w`, the RISC-V atomic memory-operation instruction: add one, return the old value, in one bus-locked step) rather than a plain store, and the author's comment — *make sure msg_recvd read is atomic !* — marks the spot where two execution contexts touch the same word. This is Part 1's data-race note ("the main loop runs with interrupts on; the handler runs with them off") showing up in the wild, and the fix is the same family: make the shared update atomic, or mask the source around it.

The main loop then polls `msg_recvd` and dispatches the command — the ISR copied, the loop interprets. Same split as pattern 1, with a payload.

Two field notes from this file, because real firmware accumulates real scars. The sender retries a failed mailbox write three times with sleeps between — but the *lock acquisition* itself (`while (lock-request register says busy);`) has **no timeout at all**, and the code carries a `FIXME` asking for one: *introduce a timer for mbx lock request?* Every shipped image has corners like this; knowing where they are is part of reading firmware honestly. And the handler's name — `sgi_irq_handler` — is a callback to the software-generated-interrupt concept (one core signaling another) even though the actual signal travels on an ordinary controller line.

## The polling alternative: the register is the contract

Here is the fact that ties the whole part together: **nothing in the NPU requires an interrupt to be taken.** The mask/status pairs are a memory-mapped contract, and the same completion bits are consumed on this very chip by a second kind of customer that never takes a trap — the host-side driver library and the device model.

The driver library's video-DMA path, for example, starts the block and then:

```c
hwapi_start_vdma();
while (!(ReadReg32(REG_VDMA_VDMA_IRQ_STATUS) & 0x1)) {
}
```

A bare busy-wait on the op-done bit. No controller setup, no handler, no timeout — and if the hardware never sets the bit, this spins forever. That is the polling path's honest price (and the reason the board firmware's waiters all carry armed timers).

The device model tells the same story from the other side, with a name worth pausing on. The model's wait routine is called `_npu_wfi` — and it contains no `wfi` instruction:

**`npu_model.c` · anonymized excerpt (the device model's internal unit)**

```c
static int _npu_wfi(void)
{
    volatile uint32_t irq_status = 0x0;
    log_info("wait for interrupt..\n");
    do {
        irq_status = ReadReg32(REG_NPU_IRQ_STATUS);

        if (irq_status & NPU_IRQ_STATUS_LAYER_DONE_BIT) {
            NPU_IRQ_STATUS_LAYER_DONE(1);        /* clear bit 0: write-1 */
            break;
        }

        if (irq_status & (NPU_IRQ_STATUS_CMAC_CLIP_OCCUR_BIT
                        | NPU_IRQ_STATUS_CNNBUF_ADDR_CONFLICT_BIT
                        | /* ...SDP / PDP / LUT clip-occurred bits... */ ))
            log_error("IRQ Status error, irq_status=0x%x\n", irq_status);
        /* ...one report line per error bit... */
    } while (1);
    return ret;
}
```

"_npu_wfi" means *wait for the NPU's done interrupt* — the NPU's top-level status register, where `LAYER_DONE` sits at bit 0 above a row of clip-saturation and address-conflict error bits. The simulated NPU asserts the same bits the real silicon would; the host-side waiter polls them; and because the *meaning* of the bit does not change between model and board, the same waiter code works against both. (The model even keeps the old clear idiom — write back what you read — as a commented line beside the newer write-1-to-clear form: two generations of the same ack convention, visible in one diff.)

So the layers are:

```text
the register bit            "this event happened"   — the contract, always present
the mask registers          "which events may travel" — selection, per level
the delivery mechanism      trap · spin · armed-timeout wait — a per-consumer choice
the service pattern         flag · nested dispatch · IPC copy — what the handler does
```

Polling burns bus cycles (every status read is a bus transaction) and core time, but needs no setup and has no lost-interrupt class. Taking the trap burns latency and a little ISR code, but frees the core to sleep or do other work. The mask bits let the firmware choose per source — done bits to traps, intermediates masked, errors either masked or given their own handler. The register never changes; only its customer does.

## One layer completion, end to end

The whole part in a single trace. Setup happened once at bring-up: controller installed, IDMA/ODMA handlers registered, done bits unmasked. Now the wrapper runs one layer — it programs the ODMA registers for the output write-back, starts the block, arms the timeout, and enters the wait:

| # | Stage | What happens |
|---|---|---|
| 0 | wrapper | program ODMA, start the block, arm the timeout, park in `wfi` |
| 1 | ODMA | last output beat lands → `OFM_OP_DONE` latches in the block's status |
| 2 | controller | block mask passes → `MSTS` bit set → the block's line asserts |
| 3 | core | Part 1's chain: trap → dispatch scan → `odma_irq_handler` (test DONE, set flag, write the block status back) → `RSTS` ack → `mret` |
| 4 | waiter | wakes, re-checks: done flag beats timeout — disarm the timer, consume the flag |
| 5 | main loop | next layer |

Rows 1–2 and 4 are this part's material; row 3 is the machine Part 1 built, seen from the device side. Nothing in the trace is exotic — that is the point. The NPU's interrupt service is the generic core-side machine, fed by a two-level register surface and aimed at one goal: **turn "a block finished" into "the main loop may proceed," with the evidence, the ack, and the timeout all in writing.**

## Service checklist

1. **Read every block's reset mask default.** Some blocks ship done masked, some ship errors masked. Assume nothing; the IDMA's unmask step exists because its default hides the bit the driver needs.
2. **Mask is selection, not just "off."** Input-channel dones, intermediates, error bits without a handler — mask what you do not want to pay a trap for.
3. **Stale status is cleared at both levels at install** — the controller's pending copy (Part 1's `irqc_install`) and the block's own status register (the ODMA's `status | DONE_BIT` write).
4. **Every wait has a timeout.** OR the done flag with the timer's done flag; three-way outcome (done / timeout / impossible); disarm and clear on every exit path.
5. **Ack at both levels, after service.** Block status: write-back-what-you-read or per-bit — both fine, pick one and be consistent. Controller `RSTS`: write-1-to-clear.
6. **`wfi` is conditional on the debugger-bypass bit**, and the loop must be correct without it.

## Failure signatures

| Symptom | First suspect |
|---|---|
| Layer never "completes"; waiter hangs forever | Done bit masked at the block or the controller; handler never installed; or the waiter is the bare-poll variant and the block truly never set the bit (check with a debugger — the register is still there) |
| Waiter returns immediately with stale data | Stale done from a previous boot not cleared at install; or the flag consumed by a previous waiter was never cleared |
| Block handler runs, but the flag never sets | Wrong status bit tested (done vs error bit); or the handler reads `MSTS`-style masked status from the wrong level — block status vs controller status are different registers |
| DMA transfers run but no channel ever wakes the core | Channel's done bit masked (`~0x0f`-style unmask written to the wrong mask value), or the ISR registered for the wrong source number |
| `wfi` wait works, but the debugger dies on it | Core clock stopped by `wfi`; set the WFI-bypass bit or build the spin-only variant |
| Timeout fires although the hardware finished | Timeout armed for the previous operation and never disarmed; or the done flag was consumed by another waiter before this one checked |
| Mailbox message lost, or lock wait hangs | `INT_STA` stale bit not cleared at enable; or the lock-request wait with no timeout — the image's own `FIXME` |
| Polling path hangs where the interrupt path works | Polling the wrong register — masked status reads zero while masked; raw status at the controller is not the same register as the block's own status |

---

[Part 1]({{ '/interrupt-programming/' | relative_url }}) covered how the core *receives* an interrupt; [Part 2]({{ '/crt-startup/' | relative_url }}) covered bringing the machine up so the receipt can be trusted; this part covered what *service* looks like when the event is the accelerator finishing its work: a status pair per block, a controller that aggregates them into one line, and three patterns — done flag, nested dispatch, mailbox IPC — that turn a latched bit into something a waiting main loop can consume. The chain never changes shape: event → latch → mask → trap → dispatch → service → ack → wake. What changes is only who raises the event, and what the handler hands back at the end.
