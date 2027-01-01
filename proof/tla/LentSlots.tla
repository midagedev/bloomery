------------------------------ MODULE LentSlots ------------------------------
(* The card's expert slots that a long prompt borrows as plain memory (crates/gpu/src/host/bulk.rs, bulk_layers.rs;
   the body is arch/qwen3moe/body38.rs and body38/bulk.rs). The calling thread only enqueues. The engine stream runs the
   launches and the lane's copy stream brings the experts back, both later, in any order the events between them allow.
   Each action names the function it stands for. What is checked is the protocol, not that the code keeps to it.

   Defect plants one fault, which TLC must refuse: see tools/model-check.sh. *)
EXTENDS Naturals, FiniteSets

CONSTANTS Slots, Units, Defect, Early

(* Early: the long prompt's token leaves with the experts still on their way back, and the pick of the card's experts by what
   its rows routed to waits for the next call, of whatever sequence, that reads or moves them. Otherwise the call waits for the
   copies and picks before it ends. *)

VARIABLES
    pc,       \* the calling thread: "idle", "settle", "plain", "lend", "walk", "back", "drop", "gone"
    kind,     \* the call: "plain" (a step, a pass, ubatches), "long", "reset"
    slot,     \* slot[s]: "expert", "scratch" (a launch wrote it), "wrong" (its copy failed)
    lent,     \* the slots the open call borrows (`Loan::lent`)
    back,     \* the slots whose experts are on their way back
    owed,     \* `Owed`: "nothing", "giveback", "copies", "lost"
    record,   \* the call's loan stands in the body (`Bulk38::open`)
    span,     \* the slots under the launches not run yet
    work,     \* how many such launches there are
    unit,     \* units walked
    ran,      \* what the call came to: "ok", "error"
    bad,      \* a copy into a segment failed
    held,     \* the stores stand at a position: FALSE is `LOST`
    misread,  \* something read an expert where none was
    said,     \* a call that read a failed copy's bytes ended without an error
    cause,    \* why slots may stay lost: an unwind, or a way back that failed
    seq,      \* the sequence whose call runs or ran last
    begins,   \* the long call begins its sequence
    picks,    \* a pick is still to be made (`Bulk38::picks`): the sequence whose rows it goes by, 0 for none
    unseated, \* a launch or a loan found the seats of before a pick that was due
    blind     \* a pick moved an expert out of or into a slot that held none

vars == <<pc, kind, slot, lent, back, owed, record, span, work, unit, ran, bad, held, misread, said, cause,
          seq, begins, picks, unseated, blind>>
new == <<seq, begins, picks, unseated, blind>>

Init ==
    /\ pc = "idle" /\ kind = "plain" /\ slot = [s \in Slots |-> "expert"]
    /\ lent = {} /\ back = {} /\ owed = "nothing" /\ record = FALSE /\ span = {} /\ work = 0 /\ unit = 0
    /\ ran = "ok" /\ bad = FALSE /\ held = TRUE /\ misread = FALSE /\ said = FALSE /\ cause = FALSE
    /\ seq = 1 /\ begins = FALSE /\ picks = 0 /\ unseated = FALSE /\ blind = FALSE

(* A call comes: GpuModel::prompt38_read, GpuModel::step, GpuModel::reset. *)
Call(k) ==
    /\ pc = "idle" /\ pc' = "settle" /\ kind' = k /\ ran' = "ok"
    /\ seq' \in {1, 2} /\ begins' \in (IF k = "long" THEN BOOLEAN ELSE {FALSE})
    /\ UNCHANGED <<slot, lent, back, owed, record, span, work, unit, bad, held, misread, said, cause, picks, unseated, blind>>

(* The pick behind a long prompt (Body38::pick_behind): experts change seats, so every slot has to hold its own. *)
Pick == blind' = (blind \/ (picks # 0 /\ \E s \in Slots : slot[s] # "expert")) /\ picks' = 0

(* A launch or a loan over seats an earlier pick should have moved. *)
Seats == unseated' = (unseated \/ picks # 0)

(* What Body38::settle_bulk and runtime::loan::Owed::settle refuse: an open record, a call that never gave back, a way back that
   stopped, a copy of it that failed. *)
Refuses == record \/ owed = "lost" \/ (owed = "giveback" /\ Defect # "open-settles") \/ (owed = "copies" /\ \E s \in Slots : slot[s] = "wrong")

(* TierBody::residency_ready, which HostServed::at_boundary asks ahead of every launch, and Body38::reset. A refusal
   ends the call before it has launched anything. *)
Settle ==
    /\ pc = "settle"
    /\ IF Defect = "no-settle" /\ kind # "reset" THEN owed' = owed /\ pc' = (IF kind = "long" THEN "lend" ELSE "plain") /\ UNCHANGED <<ran, held>>
       ELSE IF Defect = "reset-forgives" /\ kind = "reset"
         THEN owed' = "nothing" /\ pc' = "idle" /\ held' = TRUE /\ UNCHANGED ran
       ELSE IF Refuses
         THEN pc' = "idle" /\ ran' = "error" /\ UNCHANGED <<owed, held>>
       ELSE /\ back = {}                                    \* BulkLane::finish waits for the copies
            /\ owed' = "nothing"
            /\ IF kind = "reset" THEN pc' = "idle" /\ held' = TRUE /\ UNCHANGED ran
               ELSE IF ~held THEN pc' = "idle" /\ ran' = "error" /\ UNCHANGED held    \* Body38::stores_at
               ELSE pc' = (IF kind = "long" THEN "lend" ELSE "plain") /\ UNCHANGED <<ran, held>>
    /\ record' = (IF Defect = "reset-forgives" /\ kind = "reset" THEN FALSE ELSE record)
    /\ IF pc' = "idle" /\ ran' = "error" /\ Refuses THEN UNCHANGED <<picks, blind>>
       ELSE IF Defect = "pick-forgotten" \/ (Defect = "pick-by-its-own" /\ seq # picks) THEN UNCHANGED <<picks, blind>>
       ELSE Pick
    /\ UNCHANGED <<kind, slot, lent, back, span, work, unit, bad, misread, said, cause, seq, begins, unseated>>

(* Any launch over the card's slots that is no long prompt's: it reads every expert where the slot map has it. *)
Plain ==
    /\ pc = "plain" /\ pc' = "idle"
    /\ misread' = (misread \/ \E s \in Slots : slot[s] # "expert") /\ Seats
    /\ UNCHANGED <<kind, slot, lent, back, owed, record, span, work, unit, ran, bad, held, said, cause, seq, begins, picks, blind>>

(* BulkHost::open through Body38::lend. `borrow_tails` lends all the slots it asked for or, on an error, none. The
   first copies into the span's segments are on their way before the loan is on the body's record: a failure between the
   two gives the slots back (BulkLayers::open_beside), and an unwind there leaves `Owed::GiveBack`. *)
Lend ==
    /\ pc = "lend" /\ unit' = 0 /\ Seats /\ UNCHANGED <<seq, begins, picks, blind>>
    /\ \/ /\ pc' = "idle" /\ ran' = "error"
          /\ UNCHANGED <<slot, lent, owed, record, span, cause>>
       \/ \E some \in SUBSET Slots \ {{}} :
            /\ lent' = some /\ span' = some /\ owed' = "giveback"
            /\ slot' = [s \in Slots |-> IF s \in some THEN "scratch" ELSE slot[s]]
            /\ \/ record' = TRUE /\ pc' = "walk" /\ UNCHANGED <<ran, cause>>
               \/ UNCHANGED <<record, cause>> /\ pc' = "back" /\ ran' = "error"
               \/ UNCHANGED record /\ pc' = "idle" /\ ran' = "error" /\ cause' = TRUE
    /\ UNCHANGED <<kind, back, work, bad, held, misread, said>>

(* BulkLayers::laid: the experts a walk reads in place are those of the slots no call borrows (`Loan::keeps`); the lent
   ones' are copied into a segment like the host's. *)
InPlace == IF Defect = "reads-lent" THEN Slots ELSE Slots \ lent

(* Body38::launch_unit: the unit's copies and launches are enqueued. A copy may fail (BulkLane::groups), seen later. *)
Unit ==
    /\ pc = "walk" /\ unit < Units
    /\ unit' = unit + 1 /\ work' = work + 1
    /\ misread' = (misread \/ \E s \in InPlace : s \in lent \/ slot[s] # "expert")
    /\ bad' \in {bad, TRUE}
    /\ pc' = (IF unit + 1 = Units THEN "back" ELSE "walk")
    /\ UNCHANGED <<kind, slot, lent, back, owed, record, span, ran, held, said, cause, new>>

(* A unit fails, or the caller's sink stops the call between two units: GpuModel::feed38 returns the error and
   Body38::end_whole gives the loan back. *)
FailOrCancel ==
    /\ pc = "walk" /\ ran' = "error"
    /\ pc' = (IF Defect = "cancel-keeps" THEN "idle" ELSE "back")
    /\ UNCHANGED <<kind, slot, lent, back, owed, record, span, work, unit, bad, held, misread, said, cause, new>>

(* A unit unwinds. `runtime::bulk::beside` puts the record back, so the loan is refused for good. *)
Unwind ==
    /\ pc = "walk" /\ pc' = "idle" /\ ran' = "error" /\ cause' = TRUE
    /\ IF Defect = "drops-record" THEN record' = FALSE /\ owed' = "nothing" /\ lent' = {}
       ELSE UNCHANGED <<record, owed, lent>>
    /\ UNCHANGED <<kind, slot, back, span, work, unit, bad, held, misread, said, new>>

(* Body38::give_back and BulkLayers::close: the call's copies have landed and a failed one is its error
   (BulkLane::end_call), then the experts go back behind the launches (BulkHost::give_back), or stop part-way. *)
GiveBack ==
    /\ pc = "back" /\ record' = FALSE /\ lent' = {} /\ bad' = FALSE
    /\ LET came == IF bad /\ Defect # "copy-unseen" THEN "error" ELSE ran IN
         /\ \/ owed' = "copies" /\ back' = lent /\ ran' = came /\ UNCHANGED cause
            \/ \E some \in SUBSET lent :
                 owed' = (IF Defect = "stop-unseen" THEN "copies" ELSE "lost") /\ back' = some /\ ran' = "error" /\ cause' = TRUE
         /\ held' = (held /\ (ran' = "ok" \/ ~record))      \* Body38::lose; a failed begin has launched nothing
         /\ pc' = (IF Early \/ ran' = "error" \/ ~begins THEN "idle" ELSE "pick")
         /\ said' = (said \/ (bad /\ ran' = "ok"))
         /\ picks' = (IF ran' = "ok" /\ begins /\ Defect # "pick-at-once" THEN seq ELSE 0)
         /\ blind' = (blind \/ (ran' = "ok" /\ begins /\ Defect = "pick-at-once"))
    /\ UNCHANGED <<kind, slot, span, work, unit, misread, seq, begins, unseated>>

(* The order before: the call that began its sequence waits for the copies and picks, and its token leaves behind that. A copy
   of the way back that failed is its error, and the stores stand nowhere. *)
PickInCall ==
    /\ pc = "pick" /\ back = {} /\ pc' = "idle"
    /\ IF \E s \in Slots : slot[s] = "wrong"
         THEN ran' = "error" /\ held' = FALSE /\ picks' = 0 /\ UNCHANGED <<owed, blind>>
         ELSE owed' = "nothing" /\ Pick /\ UNCHANGED <<ran, held>>
    /\ UNCHANGED <<kind, slot, lent, back, record, span, work, unit, bad, misread, said, cause, seq, begins, unseated>>

(* The model is dropped between two calls: BulkLane's drop drains the copies before the slots' memory and the staging go. *)
Drop ==
    /\ pc = "idle" /\ pc' = "drop"
    /\ UNCHANGED <<kind, slot, lent, back, owed, record, span, work, unit, ran, bad, held, misread, said, cause, new>>
Gone ==
    /\ pc = "drop" /\ (Defect = "drops-early" \/ (back = {} /\ work = 0)) /\ pc' = "gone"
    /\ UNCHANGED <<kind, slot, lent, back, owed, record, span, work, unit, ran, bad, held, misread, said, cause, new>>

(* ---- The two streams *)

(* The engine stream runs the oldest launch, which writes the span. *)
Engine ==
    /\ work > 0 /\ work' = work - 1
    /\ slot' = [s \in Slots |-> IF s \in span THEN "scratch" ELSE slot[s]]
    /\ UNCHANGED <<pc, kind, lent, back, owed, record, span, unit, ran, bad, held, misread, said, cause, new>>

(* The copy stream brings an expert back, behind the event BulkHost::queue_back recorded after the last launch. Copies that
   do not land end the wait for them with an error (BulkLane::drain): here each lands or fails. *)
Back(s) ==
    /\ s \in back /\ Defect # "never-lands" /\ (work = 0 \/ Defect = "back-early") /\ back' = back \ {s}
    /\ \/ slot' = [slot EXCEPT ![s] = "expert"] /\ UNCHANGED cause
       \/ slot' = [slot EXCEPT ![s] = "wrong"] /\ cause' = TRUE
    /\ UNCHANGED <<pc, kind, lent, owed, record, span, work, unit, ran, bad, held, misread, said, new>>

Thread == Settle \/ Plain \/ Lend \/ Unit \/ FailOrCancel \/ Unwind \/ GiveBack \/ PickInCall \/ Gone

Next == (\E k \in {"plain", "long", "reset"} : Call(k)) \/ Drop \/ Thread \/ Engine \/ \E s \in Slots : Back(s)

Spec == Init /\ [][Next]_vars /\ WF_vars(Thread) /\ WF_vars(Engine) /\ \A s \in Slots : WF_vars(Back(s))

(* ---- What must hold in every state *)

(* No expert is read from a slot that is lent, still on its way back, or wrong. *)
NoLentRead == ~misread

(* Between calls with nothing owed every slot holds its expert. *)
AllBack == (pc = "idle" /\ owed = "nothing" /\ ~record) => \A s \in Slots : slot[s] = "expert"

(* A call that read a failed copy's bytes never ends well. *)
FailureIsTold == ~said

(* Only an unwind or a failed way back costs the slots for good: a failure or a cancel gives them back. *)
OnlyThen == (pc = "idle" /\ Refuses) => cause

(* No launch and no loan finds the card as it was before a pick that was due, whichever sequence comes next. *)
Seated == ~unseated

(* A pick moves experts only between slots that hold theirs. *)
PicksWhole == ~blind

(* A copy or a launch never outlives the slots it writes. *)
DropWaits == pc = "gone" => (back = {} /\ work = 0)

(* What the order is for, as its contrary: TLC has to find the token out with the copies still on their way. *)
TokenWaits == ~(pc = "idle" /\ kind = "long" /\ begins /\ ran = "ok" /\ back # {})

(* ---- What must come to pass *)

CallEnds == (pc # "idle") ~> (pc \in {"idle", "gone"})

(* Lent slots hold their experts again, or every call is refused. *)
BackOrRefused == (lent # {} \/ back # {}) ~> ((\A s \in Slots : slot[s] = "expert") \/ Refuses \/ pc = "gone")
=============================================================================
