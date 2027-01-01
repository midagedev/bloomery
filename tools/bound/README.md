# How far a verify pass is from what cannot be beaten

`bound.py` reads a traced verify pass of a looped MoE (`qwen4exp`: Flash-Next and Qwen4) and the header of the model file
it ran, and prints three times no pass goes under, each under its own premises, with a table of where the rest lies.

    python3 tools/bound/bound.py TRACE.sqlite MODEL.gguf --rows 4 --topk 8
    python3 tools/bound/bound.py --self-test     # the two stored samples, in 0.2 s and without a card

`launches.py` holds what it knows of the program: which launch is which, by its kernel's name and its place, and which
results it reads. A program with other launches stops it or gives a role that fits nothing, so look at the table's launch
counts first: a layer's roles come once a layer.

## The three bounds

1. **bytes.** The weight bytes the pass must read, at the card's measured read rate. Holds for every program that reads
   the same file with the same drafts.
2. **path.** The longest chain of launches that read each other's results, each no faster than its weights at that rate.
   Holds for every program that computes the same graph.
3. **schedule.** The same chain with each launch's measured time: what the best order of *today's* kernels comes to on a
   card with room for all of them at once. With `--schedule`, CP-SAT also holds the launches that overlap to the most
   bytes/us the trace itself reached; `OPTIMAL` means that no order is shorter in that model.

None says anything about another draft, another quantization or a reused prefix: those change the work itself.

## Premises

| Constant | Value | From |
|---|---|---|
| `CARD_RATE` | 1,671 GB/s | the output head of 437.04 MB in 261.56 us, in a trace of one RTX 5090 |
| `HOST_RATE` | 147.7 GB/s | a read probe of the host memory with 32 threads, 2026-09-14 |
| `GAP` | 0.185 us | the mean time between two launches of one graph where one reads the other's result |
| `FLOOR` | 0.5 us | the shortest kernel of the traces |
| `HOST_START`, `HOST_ROW` | 5.7 us, 13.1 us | a fit of the layers' waits for the host against the rows it took |

Another card or host needs its own. Besides:

- Kernels are taken not to slow each other, and how much of the card's cores each takes is left out. Both make bound 3
  lower than what can be reached.
- Rows that pick the same expert read it once, and the trace does not say how often they do. `--card-share` is the part
  of the routed rows' experts that is read on the card: with every row's counted, bounds 1 and 2 are the most they can
  be; with one row's (the share divided by the rows) the least. Bound 3 does not depend on it.
- The host's part of a layer shows only where it ends after the card's own experts. Layer 0's has the launch call in it
  and is left out.

OR-Tools is needed by `--schedule` alone: `pip install ortools==9.15.6755`.

## What it said on 2027-01-01

Two traces of one RTX 5090, both from before the faster residual mix and the launch beside the service landed. All but
the measured column is derived.

| Pass | Traced mean | 1, bytes | 2, path | 3, schedule |
|---|---|---|---|---|
| Flash-Next IQ3_XXS, 3 rows, `--topk 10 --card-share 0.945` | 8.79 ms | 2.8–3.7 ms | 4.3–4.7 ms | 7.71 ms, `OPTIMAL` |
| Qwen4, 4 rows, `--topk 8` | 3.82 ms (3.65 ms untraced) | 1.4–2.1 ms | 1.4–2.1 ms | 3.63 ms, `OPTIMAL` |

A third cell is not this tool's: the Flash-Next prompt of 38,987 ids, 9.31 s measured, was worked out by hand as 1.18 s
for the card's products and 6.2–8.0 s for the best order of that day's kernels, without CP-SAT.

## Samples

`sample/` has four layers and the head of five passes of each trace (`--cut NAME` writes them), their arguments and the
expected output. Their bounds are those of a four-layer model and say nothing about the real one. After a change that is
meant to move the output, write the `.out` again and say why in the commit.
