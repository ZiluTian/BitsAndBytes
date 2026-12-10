---
title: "Earley vs LALR(1): what Lark's default parser actually is, in pseudocode"
date: 2026-12-10 08:00:00 +0000
permalink: /lark-earley-vs-lalr/
tags: [parsing, python, quantization]
description: "Chart-parser pseudocode (items, predict/scan/complete, SPPF) vs the table-driven LALR(1) machine, the ambiguous grammar that separates them, and a Quartz field note: ~35–40× per parse from a one-line switch, byte-identical."
---

# Earley vs LALR(1): what Lark's default parser actually is, in pseudocode

A naming note first. There is no parsing algorithm called "LARK". **Lark** is the name of a Python parsing library ([lark-parser.org](https://lark-parser.readthedocs.io/)); its **default algorithm is Earley**, and **LALR(1)** is the opt-in alternative you get with `Lark(grammar, parser='lalr')`. So the real comparison is Earley vs LALR(1) — two very different machines for the same job. Here is both, in pseudocode, closing with a field note on the 35–40× switch made in the Quartz qconfig solver.

## Earley: a chart parser that grows partial parses

Earley keeps a **chart**: a set of partially-parsed items at every position of the input. An item is a production rule with a dot marking how much of it has been consumed:

```text
item: [A → α • β, start=j]
meaning: "rule A, prefix α consumed, dot sits before β, and this rule began
          at input position j"
```

The parser sweeps the input left to right. At each position it performs three operations, iterating until the chart stops growing:

```text
EARLEY_PARSE(grammar, input):
    n = len(input)
    chart[0] = { [S' → • S, start=0] }        # S' is the augmented start rule

    for i in 0 .. n-1:
        # 1. PREDICT: if an item expects nonterminal B at position i,
        #    add every production of B as a fresh item
        for item in chart[i] whose dot is before a nonterminal B:
            for each rule B → γ:
                chart[i].add( [B → • γ, start=i] )

        # 2. SCAN: if an item's dot sits right before a terminal that
        #    matches input[i], consume the token
        for item in chart[i] whose dot is before terminal t matching input[i]:
            chart[i+1].add( item.advance_past(t) )

        # 3. COMPLETE: for every finished item [B → γ •] in chart[i+1]
        #    (it started at position j), advance every item that was
        #    waiting on B at position j
        for item in chart[i+1] of the form [B → γ •, start=j]:
            for waiter in chart[j] whose dot is before B:
                chart[i+1].add( waiter.advance_past(B) )

    accept when chart[n] contains [S' → S •]
```

PREDICT feeds COMPLETE and vice versa, so each position is processed to a fixpoint. There is no parse table and no grammar precondition: the algorithm consults the grammar itself at runtime, which is why it accepts **any context-free grammar** — including ambiguous ones.

Two Lark-specific layers sit on top of the classic algorithm:

- **Skipping chart parser with a dynamic lexer.** The "terminals" in the SCAN step are regexes matched directly against the *character* stream, so lexing is interleaved with parsing rather than being a separate first pass. Longest match wins.
- **SPPF (shared packed parse forest).** Ambiguous derivations are all stored compactly, then either resolved by rule priority or handed back to you as a forest (`ambiguity='explicit'`).

## LALR(1): build a table once, then run a tiny loop

LALR is the opposite trade: spend compile time building a deterministic **parse table**, then run a minimal shift-reduce machine at parse time.

Build phase:

```text
BUILD_LALR(grammar):
    # 1. LR(0) automaton: canonical collection of item-sets,
    #    expanded with closure() and GOTO transitions
    states = closure({ [S' → • S] })

    # 2. THE LALR STEP. A canonical LR(1) parser would keep every state
    #    carrying its own per-item lookahead sets. LALR merges all states
    #    that share the same LR(0) *core* (same items, lookaheads ignored)
    #    into a single state — that is what keeps the table small.
    states = merge(states, by: LR0-core)
    #    ...but merging also unions lookahead information, so grammars
    #    that LR(1) could handle may start conflicting here

    # 3. Propagate lookaheads through the merged automaton
    #    (read/read + include/purge relations, iterated to a fixpoint)

    # 4. Emit the ACTION and GOTO tables
    for each state s, terminal a:
        if core(s) contains [A → α • a β]:
            ACTION[s][a] = SHIFT(goto(s, a))
        for each rule A → β with [A → α β •] in core(s)
             and a ∈ lookaheads(state s, rule A → β):
            if ACTION[s][a] is already a shift:
                shift/reduce conflict   # resolved: prefer shift, warn
            if another reduce rule also claims a:
                reduce/reduce conflict  # error, unless rule priority breaks it
            else:
                ACTION[s][a] = REDUCE(A → β)
    for each state s, nonterminal B:
        GOTO[s][B] = goto(s, B)
```

Run phase — the entire parser is this loop:

```text
LALR_PARSE(table, tokens):
    stack = [state 0]
    i = 0
    loop:
        a = table.ACTION[stack.top][tokens[i]]     # exactly ONE token of lookahead
        if a == ERROR:
            syntax error
        if a == SHIFT s:
            push tokens[i]; push s; i += 1         # token consumed
        if a == REDUCE(A → β):
            pop 2*|β| entries (symbols and their states)
            push A
            push table.GOTO[stack.top][A]          # token NOT consumed
        if a == ACCEPT:
            return parse tree
```

Every decision was precomputed; parsing is a pure table lookup plus stack surgery — linear in input length, tiny memory footprint, and no representation of ambiguity at all.

## Side by side

| | Earley (Lark's default) | LALR(1) |
|---|---|---|
| Style | chart parser: predict / scan / complete | bottom-up shift-reduce, table-driven |
| Runtime | O(n³) worst case; ~O(n) on LR grammars | O(n), always |
| Grammar class | any context-free grammar | only grammars deterministic with 1 lookahead token |
| Ambiguity | supported (SPPF; resolved by priority or returned) | impossible — conflicts must be resolved or rejected at table-build time |
| Tables | none; the grammar is consulted at runtime | precomputed, serializable, tiny |
| Lexer in Lark | dynamic regex lexer, interleaved with parsing | contextual lexer fed by the parser's state |

## Where they really diverge: an ambiguous grammar

The classic separating example:

```text
S → c C | c C d
C → c C | d
```

The input `c d` has two valid parses. Lark's default **Earley** accepts it and either picks the simplest derivation or keeps the ambiguity in an SPPF. The same grammar under `parser='lalr'` **fails at table construction** with a reduce/reduce conflict: LALR(1) has no way to represent "two interpretations at once", and one token of lookahead is not enough to choose between them.

## Rule of thumb

Keep the Earley default while the grammar is in flux — it accepts anything you can write in EBNF, without the arbitrary-looking restrictions LALR(1) places on grammars. Once the grammar is settled and the language is LR-shaped (most programming languages and data formats are), switch to `parser='lalr'` and collect a large speed and memory win. Both parsers accept the same grammar whenever it satisfies LALR(1)'s constraints, so the switch is a one-line change — worth making only after the grammar has stopped moving.

## Field note: 35–40× per parse in the Quartz qconfig solver

That rule of thumb is not abstract — it paid off directly in Quartz, the quantization toolkit this note grew out of. Quartz's CSP qconfig solver (`src/quartz/ir/qconfigsolver/csp/parser/`) parses two JSON blobs with Lark: the quantization graph and the rules. The tuner invokes `QFObject.resolve` once per candidate precision, and each resolve re-parses both blobs about seven times across check/solve iterations. On Lark's default Earley parser, a single parse of the MobileNetV2 graph took ~0.6–0.9 s (lark 0.12.0), and the resolver path dominated the tuner's wall time.

The grammars there are JSON subsets — unambiguous, LR-shaped, frozen — so the constraints that make LALR(1) reject ambiguous grammars cost nothing. The whole switch is one line (Quartz commit `b3d4011eb`, CDK-1973):

```python
# base_parser.py — was: parser = Lark(grammar)   (Lark's default: Earley)
parser = Lark(grammar, parser="lalr")
```

Measured with **byte-identical parse output**:

| Blob | Earley (default) | LALR(1) | Speedup |
|---|---|---|---|
| Quantization graph JSON | ~600 ms | ~17 ms | ~35× |
| Rules JSON | ~886 ms | ~22 ms | ~40× |

The same commit also caches the transformed rules dict keyed by the exact rules JSON string (cap 128 entries, cleared when full), because one solve round re-parses the same string once per check iteration and the dict is read-only downstream. Error reporting is unchanged — `UnexpectedToken` still carries `.line` / `.column` / `get_context`.

End to end on mbv2/rnpu2: `resolve_qfo` median **5.2 s → 0.3 s**, and a full cw tuner run **~10.6 min → ~35 s** (no-op validator). Verification: `tests/tuner2/functional/test_quantizer_resolution.py` 16/16, and the CSP + OVQ regression suites unchanged vs baseline.

The lesson is compounding: a ~35× win per parse × ~7 parses per resolve × one resolve per tuner candidate is what moved the whole run. And the one-liner was only safe because the grammar qualified — an ambiguous grammar would have been rejected at LALR table-build time, per the section above.

---

*Sources: [Lark parser docs](https://lark-parser.readthedocs.io/en/stable/parsers.html), J. Earley (1970), the LALR construction in the dragon book; measured switch in Quartz commit `b3d4011eb` (CDK-1973, 2026-12-02).*