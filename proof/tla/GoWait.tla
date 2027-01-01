------------------------------- MODULE GoWait -------------------------------
(* The go/wait protocol of a replayed step: the card's stream stops at each layer with experts on the host until the
   host has written that layer's sum. crates/gpu/src/host/mod.rs (module doc), step.rs and model.rs hold the code. Each
   action names the function it stands for. What is checked is the protocol, not that the code keeps to it.

   A row is one of the chain's rows that run a layer apart (`Chain::in_flight`): 1 for a step, 2 for a pair. The card
   may order the rows' goes in any way that keeps each row's own order, which covers every captured chain.

   Defect plants one fault, which TLC must refuse: see tools/model-check.sh. *)
EXTENDS Naturals, Sequences

CONSTANTS Layers, Rows, Defect

VARIABLES
    launch,  \* the replay's submission: "open", "ok", "failed"
    card,    \* "runs", or "lost" once it stops signalling
    at,      \* at[r]: the layer row r is at; Layers once it is through
    waits,   \* waits[r]: row r stands at its wait
    cnt,     \* cnt[r]: row r's counter in the page
    image,   \* image[r]: the layer whose handoff lies in the page
    sum,     \* sum[r]: the layer whose sum lies in the page
    goes,    \* the goes the host has not taken, in go order
    host,    \* "waits", "computes", "signals", "done", "failed", "refused" (never served)
    took,    \* the go the host serves
    wrong    \* the card read a sum that is not its layer's

vars == <<launch, card, at, waits, cnt, image, sum, goes, host, took, wrong>>

R == 1..Rows
NoLayer == Layers + 1
Release == 9                   \* `RELEASE`: past all that the waits of a step take, so it stands for itself

Init ==
    /\ launch = "open" /\ card = "runs"
    /\ at = [r \in R |-> 0] /\ waits = [r \in R |-> FALSE] /\ cnt = [r \in R |-> 0]
    /\ image = [r \in R |-> NoLayer] /\ sum = [r \in R |-> NoLayer]
    /\ goes = <<>> /\ host = "waits" /\ took = <<0, 1>> /\ wrong = FALSE

(* launch_served: the graph is submitted, and only a submission that succeeded is served. *)
Launch ==
    /\ launch = "open"
    /\ \/ launch' = "ok" /\ UNCHANGED host
       \/ launch' = "failed" /\ host' = "refused"
    /\ UNCHANGED <<card, at, waits, cnt, image, sum, goes, took, wrong>>

(* Boundary::go_batch, behind the launch that wrote the handoff. A row's go follows its wait of the layer before. *)
Go(r) ==
    /\ launch = "ok" /\ card = "runs" /\ ~waits[r] /\ at[r] < Layers
    /\ image' = [image EXCEPT ![r] = at[r]]
    /\ goes' = IF host = "failed" THEN <<>> ELSE Append(goes, <<at[r], r>>)     \* nobody takes one any more
    /\ waits' = [waits EXCEPT ![r] = TRUE]
    /\ UNCHANGED <<launch, card, at, cnt, sum, host, took, wrong>>

(* Boundary::enqueue_wait: until the counter is at least one, then minus one; the combine behind it reads the sum. *)
Pass(r) ==
    /\ card = "runs" /\ waits[r] /\ (cnt[r] >= 1 \/ Defect = "skips-wait")
    /\ cnt' = [cnt EXCEPT ![r] = IF @ = Release THEN @ ELSE @ - 1]
    /\ waits' = [waits EXCEPT ![r] = FALSE]
    /\ at' = [at EXCEPT ![r] = @ + 1]
    /\ wrong' = (wrong \/ (host # "failed" /\ sum[r] # at[r]))
    /\ UNCHANGED <<launch, card, image, sum, goes, host, took>>

(* The card falls off the bus, or a kernel never returns. *)
Lose == card = "runs" /\ launch = "ok" /\ card' = "lost"
        /\ UNCHANGED <<launch, at, waits, cnt, image, sum, goes, host, took, wrong>>

(* StepPort::take_go: the next go in order has landed. *)
Take ==
    /\ host = "waits" /\ launch # "open" /\ goes # <<>>
    /\ took' = Head(goes) /\ goes' = Tail(goes) /\ host' = "computes"
    /\ UNCHANGED <<launch, card, at, waits, cnt, image, sum, wrong>>

(* HostExperts::experts_into: the sum goes into the page. The planted fault adds to the counter here as well. *)
Compute ==
    /\ host = "computes" /\ host' = "signals"
    /\ sum' = [sum EXCEPT ![took[2]] = took[1]]
    /\ cnt' = IF Defect = "signals-twice" THEN [cnt EXCEPT ![took[2]] = @ + 1] ELSE cnt
    /\ UNCHANGED <<launch, card, at, waits, image, goes, took, wrong>>

(* StepPort::signal: one added to the row's counter. *)
Signal ==
    /\ host = "signals" /\ host' = "waits"
    /\ cnt' = [cnt EXCEPT ![took[2]] = @ + 1]
    /\ UNCHANGED <<launch, card, at, waits, image, sum, goes, took, wrong>>

(* Boundary::release: every row's counter goes past all waits, so the stream drains. *)
Released == IF Defect = "keeps-waits" THEN cnt ELSE [r \in R |-> Release]

(* HostTier::fail_released: a service fails or panics, before its sum or after it. *)
Fail ==
    /\ host \in {"computes", "signals"}
    /\ host' = "failed" /\ cnt' = Released /\ goes' = <<>>
    /\ UNCHANGED <<launch, card, at, waits, image, sum, took, wrong>>

(* wait_go: no go within `GO_DEADLINE`. Here it runs out only where the card is lost and can bring none. *)
Deadline ==
    /\ Defect # "no-deadline"
    /\ host = "waits" /\ launch # "open" /\ goes = <<>> /\ card = "lost"
    /\ \E r \in R : at[r] < Layers
    /\ host' = "failed" /\ cnt' = Released /\ goes' = <<>>
    /\ UNCHANGED <<launch, card, at, waits, image, sum, took, wrong>>

(* HostTier::serve_captured_of returns: every captured service is done. *)
Served ==
    /\ host = "waits" /\ goes = <<>>
    /\ \A r \in R : at[r] + (IF waits[r] THEN 1 ELSE 0) = Layers
    /\ host' = "done"
    /\ UNCHANGED <<launch, card, at, waits, cnt, image, sum, goes, took, wrong>>

Next == Launch \/ Lose \/ Take \/ Compute \/ Signal \/ Fail \/ Deadline \/ Served
        \/ \E r \in R : Go(r) \/ Pass(r)

Spec ==
    /\ Init /\ [][Next]_vars
    /\ WF_vars(Launch) /\ WF_vars(Take \/ Compute \/ Signal \/ Fail \/ Deadline \/ Served)
    /\ \A r \in R : WF_vars(Go(r) \/ Pass(r))

(* ---- What must hold in every state *)

(* The card adds only its own layer's sum, but behind a failed service, whose step is an error. *)
ReadsItsSum == ~wrong

(* The handoff a service reads is not written again under it. *)
HandoffStands == host \in {"computes", "signals"} => image[took[2]] = took[1]

(* No more goes are ahead of the host than rows in flight, which StepPort::take_go asks; a failed service asks no more. *)
InFlight == host # "failed" => Len(goes) + (IF host \in {"computes", "signals"} THEN 1 ELSE 0) <= Rows

(* A step that was served whole leaves every counter where the next one starts. *)
CountersRest == (host = "done" /\ \A r \in R : ~waits[r]) => \A r \in R : cnt[r] = 0

(* ---- What must come to pass *)

(* The host's call ends, whatever fails. *)
HostEnds == <>(host \in {"done", "failed", "refused"})

(* The stream drains, whatever the host does, unless the card itself is lost. *)
CardDrains == (launch = "ok") ~> (card = "lost" \/ \A r \in R : at[r] = Layers)
=============================================================================
