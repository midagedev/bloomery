# What is proved, checked or held, and by what

One row a claim: what holds, for which inputs, what holds it, how to run that, what it assumes and what it leaves out.
A claim without a row here is a comment, not a guarantee. `tools/check-guarantees.sh`, in every PR check, turns red when a
test, contract, property, recipe or file that a row names is renamed or gone, when a test is ignored or its row's command
does not run it, and when a proved function, or the place of a planted defect, is no longer in the code.

Kinds, from the strongest:

- **proof**: Rattle proves the contract of the function's own body, for every input its `requires` lets in.
- **model**: TLC visits every state of a protocol's model. It says nothing of the code that should follow it.
- **replay**: a test drives the real code through every sequence of events up to a length.
- **bits** and **band**: a gate on a card compares with a reference, bit for bit or within a stated distance, on its inputs.
- **test**: the examples it names.
- **bound**: a calculation from a trace and its premises.

| Claim | Inputs | Held by | Where, and how to run it | Assumes | Not covered |
|---|---|---|---|---|---|
| **The go/wait of a step**: the card adds only its own layer's sum, but for what follows a failed service, whose step is an error; no handoff is written over while the host reads it; at most as many goes are ahead as rows in flight until a service fails; the host's call ends whatever fails, and the stream whatever fails but a lost card | 1 row of 48 layers, 2 rows of 12; a launch that fails, a service that fails, a lost card | model, 4 planted defects, one or more a property | `proof/tla/GoWait.tla#ReadsItsSum`, `proof/tla/GoWait.tla#HandoffStands`, `proof/tla/GoWait.tla#InFlight`, `proof/tla/GoWait.tla#CountersRest`, `proof/tla/GoWait.tla#HostEnds`, `proof/tla/GoWait.tla#CardDrains`; `tools/model-check.sh` | a write is seen in the order of its barrier; a running service and a running kernel end or fail; the launch returns before the service starts | that the code keeps to it; 4 rows in flight; a launch beside the service; memory order |
| **The go/wait in the code**: the staging window opens again however a service ends, and a captured step leaves the bits of an eager one | the fixture's prompts | test, bits | `crates/gpu/src/host/step.rs#a_closed_window_opens_however_the_service_ends`, `just gate-gpu-lib`, `just gate-gpu-qwen4exp-e2e` (clause p) | the card in the gate | a failure at each point of a step; no test drives `StepPort` through every order |
| **Lent expert slots**: no expert is read from a lent slot, a call that read a failed copy's bytes does not end well, every call ends, and the slots hold their experts again or every later call is refused | 3 slots and 2 units, any sequence of steps, long prompts and resets; a failure, cancel or unwind at any point | model, 10 planted defects, one or more a property | `proof/tla/LentSlots.tla#NoLentRead`, `proof/tla/LentSlots.tla#AllBack`, `proof/tla/LentSlots.tla#FailureIsTold`, `proof/tla/LentSlots.tla#OnlyThen`, `proof/tla/LentSlots.tla#CallEnds`, `proof/tla/LentSlots.tla#BackOrRefused`; `tools/model-check.sh` | every launch over the card's slots is behind a settle; a copy lands or fails; the copies of the way back wait for the last launch | that the code keeps to it; two sequences at once; a K/V that grows while slots are lent |
| **The loan's record** follows that model: what is owed is settled by its copies alone, and lost slots stay refused, by a reset too | every sequence of up to 3 of 26 events over 3 slots | replay | `crates/runtime/src/loan.rs#every_short_sequence_of_calls_keeps_the_models_invariants`, `crates/runtime/src/loan.rs#copies_that_land_late_settle_later`, `crates/runtime/src/bulk.rs#a_walk_that_unwinds_leaves_its_loan_on_the_record`; `cargo test -p bloomery-runtime --lib -- loan:: bulk::` | the test's body makes its calls in the order `Body38` does | the body's own calls, which need a card: next row |
| **Lent slots on a card**: every expert's bytes are the same before and after, and a loan that stops or a copy that fails ends its call with its own error and costs nothing behind a reset | the fixture's prompt, as one walk and as two; 3 failures | bits | `just gate-gpu-qwen4exp-e2e` (clause bk), `crates/gpu/src/host/bulk.rs#a_borrow_that_fails_lends_no_slot`, `crates/gpu/src/host/bulk.rs#a_failed_copy_ends_the_pass_over_what_its_bytes_did`; `just gate-gpu-lib` | the fixture's four layers | a way back that stops in this family: then the model is refused until it is loaded again |
| **What a loan may take** of a layer's slots: whole pages above the lower half of the slots, to the end of the last slot's page | any slots, slot bytes and page, `slots * per + page < 2^64` | proof | `proof/loan/lib.rt.in#tail_bytes`, `proof/loan/lib.rt.in#tail_room`; `python3 tools/prove.py loan` | the prover, and its library's contracts | which page belongs to which layer (`Loan::map`) |
| **A unit's windows** lie on its own rows of each buffer, what it carries from layer to layer has room for them, and behind layer 0 it opens no window on the input record, which then holds the last unit's rows | any unit, width and shape whose sizes fit 64 bits; a short last unit too | proof, test | `proof/windows/lib.rt.in#of`, `proof/windows/lib.rt.in#record_rows`, `proof/windows/lib.rt.in#lens`; `python3 tools/prove.py windows`; `crates/gpu/src/arch/qwen3moe/wide38.rs#a_walks_units_fit_their_buffers_behind_a_short_last_unit`, `crates/gpu/src/arch/qwen3moe/wide38.rs#the_carried_rows_fit_the_room_counted_for_them`; `just gate-gpu-lib` | the buffers have the lengths `Carried38::lens` and the arena's widest unit give | the rows a walk's units leave its route (`Routed38`), whose lengths and windows have no proof; the room counted for all units together, which a test holds at three row counts; what a kernel does inside its window |
| **A call's walks** cover its units in order, in as few walks as hold them and as even as they go | the cuts the tests name | test | `crates/runtime/src/bulk.rs#walks_cover_the_units_in_as_few_as_hold_them`, `crates/runtime/src/bulk.rs#a_calls_walks_are_as_even_as_its_units_allow`; `cargo test -p bloomery-runtime --lib bulk::` | nothing more | other cuts |
| **A slot's share of the context** is the largest whole one, never under the floor, and given whenever the floor fits | every total, slot count and floor | proof | `proof/room/lib.rt.in#split_ctx`; `python3 tools/prove.py room` | the prover, and its library's contracts | what each slot then stores |
| **The room experts and K/V share**: a fill leaves the margin and two quanta free and takes no more slots than were withdrawn; a K/V that grows takes back at least what it lacks of its margin, or all the experts give | every size; for the K/V `asks + margin < 2^64` | proof | `proof/room/lib.rt.in#fill_slots`, `proof/room/lib.rt.in#quantum`, `proof/room/lib.rt.in#yield_first`; `python3 tools/prove.py room` | the free bytes the driver told are still free | that a fill takes the most slots that fit |
| **K/V on the host** is counted by one function: the pages past the card's floor, and the first position that lies there | the toy layouts of the tests | test | `crates/placement/src/slots.rs#the_host_room_counts_the_pages_past_the_floor`, `crates/placement/src/slots.rs#a_card_that_holds_the_whole_slot_spills_nothing`, `crates/placement/src/slots.rs#fewer_free_bytes_move_the_position_down_by_their_positions`; `cargo test -p bloomery-placement --lib slots::` | `BLOOMERY_KV_HOST` as the plan read it | other layouts and pages |
| **A prompt in several calls** ends where it was told: a call that starts ahead of that end and runs past it is refused, and so all its calls read the twin's sites alike, all of them where the prompt ends by position 16,384. A call that starts at or past the end is a new prompt, which ends with it | every told end, position and length, `pos0 + n < 2^32` | proof, test | `proof/prompt/lib.rt.in#prompt_end`, `proof/prompt/lib.rt.in#reads_all`; `python3 tools/prove.py prompt`; `crates/gpu/src/arch/qwen3moe/body35.rs#a_prompt_reads_the_twin_by_where_it_ends_in_every_part`; `just gate-gpu-lib` | the caller tells every call of the prompt the same end | a caller that tells none: each call then ends its own prompt |
| **The router's picks, 256 experts and 8 a token**: the experts are exactly the host rule's, ties included, and every launch form leaves one form's bits | each token of the gate's reference sets, and planted ties | bits; weights in a band | `just gate-gpu-qwen35moe-moe` (cases routing, logits, norm) | the host rule and the sets' logits | the picks on logits no set holds |
| **The router's picks, 512 experts and 10 a token**: each token's picks are the top of its own logits, and they part from the reference engine's only where the two logits lie within a stated error | the reference sets of the real file | band | `just gate-gpu-qwen4exp-e2e` (clause c; the fixture tier leaves it to the real file) | the reference engine's dump | other prompts; that a parted pick is the better one |
| **The hyper-connection mix**: each stage is its host rule bit for bit on the card's own inputs, any column count gives each column its one-column bits, and the result is within its band of the f64 rule | synthetic streams of 4 × 2,560 at rank 320, and the rank 256 arm; 1 to 8 columns | bits, band | `just gate-gpu-hc-gated` | the card in the gate | other values; the prompt's wide mixes, which the whole-program gates hold |
| **How fast a verify pass can be**: Flash-Next with 3 rows takes no less than 4.3 ms as a graph and 7.71 ms with the kernels of that trace (8.79 ms traced), Qwen4 with 4 rows 1.4 ms and 3.63 ms (3.82 ms traced) | two traces of one RTX 5090, 2027-01-01 | bound | `tools/bound/bound.py`, `tools/bound/README.md`; `python3 tools/bound/bound.py --self-test` | the README's premises; the numbers but the traced ones are derived | another card, file, draft or kernel; the traces are not in the tree, only a cut of each |

## Not guarded

- **That the card's code follows the go/wait model.** `StepPort` and `Boundary` need a card's stream. The bits of whole
  steps hold the good path; the failures between two launches have unit tests, not every order.
- **Memory order.** Both models take a write as seen once its barrier is. Nothing here checks the barriers.
- **That every launch over the card's experts is behind a settle.** `HostServed::at_boundary` does it for every
  launch of today; a new path that launches without it breaks the lent-slot model's first assumption unseen.

## Running them

- `tools/model-check.sh` needs Java 11 or later. It fetches TLC by its hash, and wants the models clean and each planted
  defect refused by the property named beside it.
- `python3 tools/prove.py` needs an Apple silicon Mac: the prover's one pinned release is for it. Set `RATTLE` to the
  binary `.github/workflows/guards.yml` names. The first run took 4 minutes and 2 GB, a folder after a change
  15 to 30 s. `--broken` breaks each function as `proof/*/broken` says and wants its proof to fail.
- `.github/workflows/guards.yml` runs both, the replay and the bounds' samples where a change touches them or the code
  they stand on. The card's gates are run by who changes the code they name.

What a proof assumes: the prover and its logic, the contracts of its copy of the standard library, whose own proofs
`tools/prove.py` takes for granted, and that rustc compiles the body to what it says. The body is cut out of `crates/` at
each run, so a proof is never of an old copy. What is called out of a proved body and stands in for a type of a device
crate says so in its `lib.rt.in`.

## Changing one

- A guard that turns red: the code is wrong, or the claim has changed. Change the row with the guard, never the guard
  alone, and never to a weaker one without saying why here.
- A new row needs a guard that was seen red on a planted defect.
