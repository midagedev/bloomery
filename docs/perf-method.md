# How we find and land a speed gain

This page is the working method for performance work: how a gap is found, how an idea earns its build, and how the result reaches the
default. [`perf-tried.md`](perf-tried.md) is the ledger of what did not land; [`fair-measure.md`](fair-measure.md) and
[`performance.md`](performance.md) say how numbers are taken and published.

It exists because good ideas have stopped half way. For Mistral 5 Nano, a report had already derived the gain of reading the GDP
projections as MXFP8 and left it, because no tool could price its quality. Built later as a probe, it measured +17.3 % plain decode
(127.3 against 108.6 tok/s @ n=256 after 32 ids, 4 paired rounds, RTX 5090). The idea was not
missing. The path from the idea to the default was.

## The axes

Every speed idea changes one term of the same equation. That makes the list complete: an idea that moves none of these terms cannot help.

    time per token = passes / tokens kept
                     x [ wall over resources ( weights visited x bits / 8 / rows sharing the read / achieved rate )
                         + fixed costs x their count ]

"Weights visited" covers state too: the KV cache is bytes a step reads. The wall is the longest resource when they overlap and their sum when they wait.

| # | Axis | The term it changes | Levers | Its ceiling | Bits change |
|---|---|---|---|---|---|
| 1 | **Do not recompute** | passes | prefix and state caches, prompt rows that later layers do not read | the share of prompt ids already held | no |
| 2 | **Speculative decoding** | tokens kept a pass | drafter, window width, acceptance policy, text lookup | `E(k) / C(k)`: tokens kept over the cost of a k-row pass, best k; at most k | no |
| 3 | **Batch** | rows sharing a read | prompt chunk size, layer-major order, decode windows, parallel requests | the read vanishes and compute is the wall: `min(FLOP rate, rows x link rate / bytes)` | rounding only |
| 4 | **Routing and sparsity** | weights visited | fewer experts a token, a bonus for resident experts, pruning, sparse attention | no off-card expert visited, inside the quality bar | yes |
| 5 | **Quantization mix** | bits a weight | type by tensor, layer and expert use; KV type; activation type | the lowest bits on the quality curve; for the file, the size at which everything fits the card | yes |
| 6 | **Placement** | which resource pays | experts by use, adaptive residency, card / RAM / NVMe split, several cards | hit rate 1; for a fixed room, the hindsight-best set | rounding only |
| 7 | **Kernel rate** | achieved rate | load width, bytes in flight, tensor cores, SIMD, row order | bytes / plain-read rate, or FLOPs / peak rate, whichever is longer | sometimes |
| 8 | **Overlap** | sum becomes max | host leg under card work, copies ahead, two streams, drafting beside verify | the longest single resource | no |
| 9 | **Fixed cost** | count x cost | fused launches, one graph a step, fewer waits, work moved to load time | zero launches' latency: the byte or FLOP bound alone | no |

[`research/opt-axes.md`](research/opt-axes.md) explains why a change pays and which instrument shows it (bandwidth, waiting, in flight, sharing, less work, locality,
fixed cost). This table says what we change. A track names one row here and the instrument there.

### Two kinds of ceiling
- **Hardware ceilings** (3, 6, 7, 8, 9) follow from bytes, rates and counts. They can be computed before any code exists.
- **Curve ceilings** (1, 2, 4, 5) depend on text or quality: a reuse rate, an acceptance curve, KLD against bits. The number exists only once the curve is
  measured, so measuring the curve is that axis's first task. Until then its ceiling is written "unknown", never guessed.

### The axes are not independent
The best of each axis does not multiply into the best engine. The equation decides:
- a smaller expert (5) raises the hit rate (6), and both shorten a host leg that overlap (8) may already hide;
- a wider verify window (2) visits more distinct experts, so it costs more where placement (6) is poor;
- a shorter card step (7, 9) uncovers a host leg that was free before.

So each axis gets two numbers: what it is worth **alone** from today's state, and what is **lost if it stays** as it is while every other axis is at its
ceiling. The first picks the next build. The second shows which axis will block the target. `tools/perf-axes.py` computes both from a model's
measured terms.

### The axis sheet
Every focus model keeps one sheet per machine (`tools/perf-axes/<model>-<card>.json`): today's value, the ceiling, the source of each, and the open curves. A
track updates its row when it lands. A row at 90 % of its ceiling is closed; work moves to the row that loses the most.

## The loop

Each step leaves something the next step reads. Without it, the next step does not start.

| # | Step | It leaves |
|---|---|---|
| 1 | Measure the gap on our own machine | a table: same card, same input, both engines |
| 2 | Find the ceiling | the step's bytes, launches and link time against the hardware, in ms |
| 3 | Survey prior art | who tried it, the result, and what we do differently |
| 4 | Design the target step | one design, priced as a set |
| 5 | Probe the decisive term | one measured number beside its prediction |
| 6 | Build in the common owner | code, gates, and the quality row if the bits changed |
| 7 | Land it or close it | a new default, or a row in `perf-tried.md` |

### 1. Measure the gap on our own machine
- Run the fastest open engine for that model on the same box before you explain any difference. A vendor's number mixes the engine with
  its CPU, memory and link.
- Use the same token ids, output length and cache type. Read decode without a drafter, decode with one, and the prompt at 4K and 16K or
  more. An engine can lead on one and trail on another.
- Another engine's arm, and our own older arm, runs with that engine's own harness and request. On 2026-12-22 one request field
  (`ignore_eos`) made the older arm about a fifth slower and nearly passed a new engine through its stop rule.

### 2. Find the ceiling
- Write the step as terms: bytes read on the card, launches and gaps, host work, link time. Give each its hardware bound.
- Fill the model's axis sheet and run `tools/perf-axes.py` on it: it names the axis to work on.
- State how far we are: `bound / measured`. A model stays in focus while that ratio is low, whatever its version number says.
- Draw which resources overlap. The wall is the longest chain, not the sum of the terms.

### 3. Survey prior art
- Look in this tree before anywhere else. Search the levers (`<bin> --levers`), [`support.tsv`](support.tsv) and the common owners
  for a part that already does the job. A new path that goes around an owner loses what the owner did: a prompt pass that
  borrowed the expert slots gave the old experts back, and residency's pick for that prompt was gone.
- Search [`perf-tried.md`](perf-tried.md) first, then other engines' source, history, issues and pull requests, then papers.
- Look for reverted and failed attempts as hard as for successes. They name the trap.
- Read an old "no" with its machine and date. A row that a new card or a new format has overtaken is open again.
- Take designs, not code. If code is ported, its notice comes with it.

### 4. Design the target step
- Levers that hide each other are priced together. A faster host leg is worth nothing while the card is the longer side, and the
  reverse. Judged one at a time, each looks useless and the whole gain is lost.
- Write the wall of the finished design, then order the parts so that each one lands a gain by itself where it can.
- Prefer changes of flow (larger batches, overlap, fewer passes over the same bytes) to tuning a kernel in another unit's shadow.

### 5. Probe the decisive term
- Name the one term the derivation cannot settle and measure it with the smallest patch, both arms in one binary.
- Write the prediction card first. Decide on paired rounds inside one lease.
- A miss is a finding: correct the model of the step before you try the next idea.
- Test the cause, not only the fix. A one-minute bench on the real file, without the card, showed that a slow row read was one
  pinned thread's page faults and not the drive's queue depth. The patch built for the queue depth gained nothing.
- After two missed predictions on one term, read the hardware counters before writing another form. Four window kernels were
  built on derived causes on 2026-12-22, all correct and none faster.

### 6. Build in the common owner
- What a second model would need goes to the shared owner. A family's crate holds only what its architecture forces.
- When the bits change, price the quality in the same round: KLD, top-1 and PPL with error bars, against the stored-precision weights.
  "No tool for it" is the first task, not a reason to hold the idea.
- Read a KLD against three rows of the same model: the same build run twice (the noise), the same weights with other experts on
  the card (the placement), and one damaged matrix. For Mistral 5 Nano on an RTX 5090 (2026-12-22, 8,740 positions, decode) they
  are 0, 0.0015 and 0.0079. Two arms with different card expert counts are not a comparison of weights.
- A gain that comes from a smaller quant is reported as a quant's gain, with its quality beside it.

- A feature that changes what a server accepts changes its gate in the same commit. Slots were given to nine seats on 2026-12-21 and
  their gates went on asserting the refusal, so no gate compared two sequences with one.
- A clause must be able to fail. For each new one, name the defect it catches and show it red once.
- Have someone who did not write the change read it. Ask about failure paths, chunk edges and what the gates cannot see.
- A band that a change crosses is not widened. Find which term moved, show how far a small planted defect lies, then decide.

### 7. Land it or close it
- A gain inside the quality bar becomes the default and the old path goes away.
- An idea that failed gets its row in `perf-tried.md`, with what would reopen it.
- **A held idea has an owner and a date.** If its derived gain is 10 % or more, it is the first work after the next release. Otherwise
  it goes to the ledger. "Later" is not a state.

### Kernel source rules, each with its price

- Put `#[unroll]` on a fixed-count tensor-core loop. The device compiler does not unroll it by itself: 3.7 % on a tile
  of 64 columns (RTX 5090, 4,096 rows, 2026-12-22).
- Widen each term of a global address to `u64` before adding. Widening the sum cost 2.5 % on one tile (same card and
  date).
- Size a prompt launch by its tiles. The MXFP8 GEMM's rate grows with the number of 128 x 128 tiles a launch holds, about 3.3
  TFLOPS each (18 tiles 62, 72 tiles 221, 96 tiles 324), and is flat at 360-450 beyond that (same card and date).
- Read which kernel a site really takes. A missing operand form can send a site to a slower tile without a word, so a load
  prints the tile of each dense site.
- A path chosen by an `Option`, a card predicate or a `_ =>` arm says so at load when the slower one is taken.
- When every expert of a layer is read for few rows each, the weight bytes are the bound: a chunk of more rows helps, a
  faster tile does not.

### The slow-path audit
The cheapest gain is a fast path that exists and is not taken. Nothing fails when that happens, so it has to be looked for. Do both
parts on a new model before its first speed round, and again after a change to a plan, a weight type or a card rule.
1. **Run the census.** `tools/ref/nsys-serve.sh` with `REQUESTS=2`, then `tools/ref/kernel-census.py` on its export. It lists the
   kernels of the prompt and of decode, marks each one that has a faster sibling in the tree, and lists the spans where the card
   stands idle with what the host did in them.
2. **Read the sites.** Look for these six, each found in our own tree on 2026-12-22:
   - an operand form that is not passed (`None`), so the site takes the general kernel;
   - a call that removes a form (`.without_native()`) because the plan does not count its bytes;
   - a memory rule or a card predicate that shuts the fast path off;
   - a chunk or launch far below the size at which the kernel's rate is flat;
   - a feature that other models have on by default and this one has off;
   - a drafter fed another row than the one it was trained on. The Qwen4 DFlash 2 draft was: 237.7 tok/s became 687.7 on structured
     text (RTX 5090, UD-Q4_K_XL, temperature 0, the same ids).

Read the idle spans of the second request. The first one also pays for captures and first touches.

## New quants and models
Make one only when step 3 shows that no published file does the job.
1. Read the base model's licence for derivative weights.
2. Draw quality against bits a weight on a few layers before writing a kernel.
3. Choose the size by what it removes. A file that puts every expert on the card removes the host leg; one that is merely smaller does not.
4. Publish with the recipe, the reference it was scored against, KLD, top-1 and PPL, and the speed with its card.

## Working in parallel
- One track is one model and one resource (decode, prompt, drafts, quality), with its own worktree and file boundary.
- Two tracks that need the same mechanism get one owner. It publishes the interface note first.
- The card is shared: timed runs are short, take the lease and carry a card. Reading, derivation and building fill the time between.
- Waiters that poll one lock are a lottery. With more than two tracks on a card, run them through one ordered queue, landing
  evidence first, one waiter a track.
- **Verify once, on the merged tree.** A track hands in a patch on main, the clauses that own it and its broken builds as patches. One
  person merges the patches, builds once with every feature on, and runs each owning gate and each broken build once. Evidence from a
  track's own tree has to be repeated after the merge. On 2026-12-22 nine tracks verified on their own: 97 timing leases held one
  RTX 5090 for 4.4 of about 11 hours, and a finished set waited 47 minutes for the card.
- A track keeps one kind of card run: a probe that decides a direction, one binary and one lever, at most three minutes.
- Send work to the machine it needs. Token equality, KLD, broken builds, fixture gates and the before/after ratio of a kernel in one
  binary run on any card that takes the same kernel. A card/host split and a published rate need the machine they are about.
- The lead re-reads the diff before anything lands. A default that the report does not name is a stop: one patch for one model also
  turned another model's draft off.

## A track's report
Verdict; before and after with conditions; the ceiling and how far we are now; prior art; what changed in the bits and its quality row; the gates
with their exit lines; what was not run; the next lever with its derived size.
