------------------------------ MODULE Batcher ------------------------------
(***************************************************************************)
(* The leader/follower batched decoder of the server (`Batcher::decode` in  *)
(* engine/crates/typhoon-asr/src/bin/typhoon-asr-edge-server/main.rs,      *)
(* `--batch-decode N`).                                                    *)
(*                                                                         *)
(* A worker with an encoder output locks the batcher state and pushes its  *)
(* item.  If a leader is running it unlocks and waits for its reply.       *)
(* Otherwise it becomes the leader and loops: admit waiting items up to    *)
(* max_batch in flight; if nothing is in flight, step down and unlock;     *)
(* else unlock, run one decoder step over the batch, reply to the items    *)
(* that finished, lock again.  Finally it waits for its own reply.         *)
(*                                                                         *)
(* Modelling: the mutex is a variable; one `batch_step` advances every     *)
(* active item by one step; an item needs 1..K steps (chosen when pushed). *)
(* Each worker submits one item.                                           *)
(*                                                                         *)
(* BUG = TRUE makes the leader step down as soon as its own batch is empty *)
(* without looking at the queue first — an item pushed meanwhile is        *)
(* stranded, which TLC reports (NoStranded, Termination).                  *)
(*                                                                         *)
(* Checked: no item is answered twice (ReplyOnce); when nobody leads and   *)
(* the lock is free the queue is empty, so no item is stranded             *)
(* (NoStranded); no more than max_batch items are in flight (InFlight);    *)
(* only a leader holds items (LeaderHoldsActive); every item is answered   *)
(* and every worker returns (Termination, under weak fairness).            *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets, TLC

CONSTANTS R,     \* worker threads, one item each
          MAXB,  \* max_batch
          K,     \* most decoder steps an item needs
          BUG    \* TRUE: step down before admitting the queue

ASSUME R \in Nat \ {0} /\ MAXB \in Nat \ {0} /\ K \in Nat \ {0} /\ BUG \in BOOLEAN

Items == 1..R

Min(a, b) == IF a < b THEN a ELSE b
Take(q, n) == {q[j] : j \in 1..n}
Drop(q, n) == SubSeq(q, n + 1, Len(q))

(*--algorithm batcher
variables
  lock = 0,                         \* 0 = free, else the holder
  queue = <<>>,                     \* pushed items, in order
  leader = FALSE,
  active = {},                      \* items the leader is stepping
  need = [it \in Items |-> 0],      \* decoder steps left
  replied = [it \in Items |-> 0];   \* replies sent to item it

define
  ReplyOnce == \A it \in Items : replied[it] <= 1
  NoStranded == (lock = 0 /\ ~leader) => queue = <<>>
  InFlight == Cardinality(active) <= MAXB
  LeaderHoldsActive == ~leader => active = {}
end define;

fair process worker \in Items
variables take = 0;
begin
b_lock:
  await lock = 0;
  lock := self;
b_push:
  with k \in 1..K do
    need[self] := k;
  end with;
  queue := Append(queue, self);
  if leader then
    lock := 0;
    goto b_wait;
  else
    leader := TRUE;
    active := {};
  end if;
b_admit:
  if BUG /\ active = {} /\ queue /= <<>> /\ replied[self] = 1 then
    \* wrong: my batch is done, step down without draining what arrived meanwhile
    leader := FALSE;
    lock := 0;
    goto b_wait;
  else
    take := Min(Len(queue), MAXB - Cardinality(active));
    active := active \cup Take(queue, take);
    queue := Drop(queue, take);
    if active = {} then
      leader := FALSE;
      lock := 0;
      goto b_wait;
    end if;
  end if;
b_unlock:
  lock := 0;
b_step:
  need := [it \in Items |-> IF it \in active THEN need[it] - 1 ELSE need[it]];
b_reply:
  replied := [it \in Items |-> IF it \in active /\ need[it] = 0 THEN replied[it] + 1 ELSE replied[it]];
  active := {it \in active : need[it] > 0};
b_relock:
  await lock = 0;
  lock := self;
  goto b_admit;
b_wait:
  await replied[self] = 1;
end process;
end algorithm; *)
\* BEGIN TRANSLATION (chksum(pcal) = "31b6b81c" /\ chksum(tla) = "d329fd25")
VARIABLES lock, queue, leader, active, need, replied, pc

(* define statement *)
ReplyOnce == \A it \in Items : replied[it] <= 1
NoStranded == (lock = 0 /\ ~leader) => queue = <<>>
InFlight == Cardinality(active) <= MAXB
LeaderHoldsActive == ~leader => active = {}

VARIABLE take

vars == << lock, queue, leader, active, need, replied, pc, take >>

ProcSet == (Items)

Init == (* Global variables *)
        /\ lock = 0
        /\ queue = <<>>
        /\ leader = FALSE
        /\ active = {}
        /\ need = [it \in Items |-> 0]
        /\ replied = [it \in Items |-> 0]
        (* Process worker *)
        /\ take = [self \in Items |-> 0]
        /\ pc = [self \in ProcSet |-> "b_lock"]

b_lock(self) == /\ pc[self] = "b_lock"
                /\ lock = 0
                /\ lock' = self
                /\ pc' = [pc EXCEPT ![self] = "b_push"]
                /\ UNCHANGED << queue, leader, active, need, replied, take >>

b_push(self) == /\ pc[self] = "b_push"
                /\ \E k \in 1..K:
                     need' = [need EXCEPT ![self] = k]
                /\ queue' = Append(queue, self)
                /\ IF leader
                      THEN /\ lock' = 0
                           /\ pc' = [pc EXCEPT ![self] = "b_wait"]
                           /\ UNCHANGED << leader, active >>
                      ELSE /\ leader' = TRUE
                           /\ active' = {}
                           /\ pc' = [pc EXCEPT ![self] = "b_admit"]
                           /\ lock' = lock
                /\ UNCHANGED << replied, take >>

b_admit(self) == /\ pc[self] = "b_admit"
                 /\ IF BUG /\ active = {} /\ queue /= <<>> /\ replied[self] = 1
                       THEN /\ leader' = FALSE
                            /\ lock' = 0
                            /\ pc' = [pc EXCEPT ![self] = "b_wait"]
                            /\ UNCHANGED << queue, active, take >>
                       ELSE /\ take' = [take EXCEPT ![self] = Min(Len(queue), MAXB - Cardinality(active))]
                            /\ active' = (active \cup Take(queue, take'[self]))
                            /\ queue' = Drop(queue, take'[self])
                            /\ IF active' = {}
                                  THEN /\ leader' = FALSE
                                       /\ lock' = 0
                                       /\ pc' = [pc EXCEPT ![self] = "b_wait"]
                                  ELSE /\ pc' = [pc EXCEPT ![self] = "b_unlock"]
                                       /\ UNCHANGED << lock, leader >>
                 /\ UNCHANGED << need, replied >>

b_unlock(self) == /\ pc[self] = "b_unlock"
                  /\ lock' = 0
                  /\ pc' = [pc EXCEPT ![self] = "b_step"]
                  /\ UNCHANGED << queue, leader, active, need, replied, take >>

b_step(self) == /\ pc[self] = "b_step"
                /\ need' = [it \in Items |-> IF it \in active THEN need[it] - 1 ELSE need[it]]
                /\ pc' = [pc EXCEPT ![self] = "b_reply"]
                /\ UNCHANGED << lock, queue, leader, active, replied, take >>

b_reply(self) == /\ pc[self] = "b_reply"
                 /\ replied' = [it \in Items |-> IF it \in active /\ need[it] = 0 THEN replied[it] + 1 ELSE replied[it]]
                 /\ active' = {it \in active : need[it] > 0}
                 /\ pc' = [pc EXCEPT ![self] = "b_relock"]
                 /\ UNCHANGED << lock, queue, leader, need, take >>

b_relock(self) == /\ pc[self] = "b_relock"
                  /\ lock = 0
                  /\ lock' = self
                  /\ pc' = [pc EXCEPT ![self] = "b_admit"]
                  /\ UNCHANGED << queue, leader, active, need, replied, take >>

b_wait(self) == /\ pc[self] = "b_wait"
                /\ replied[self] = 1
                /\ pc' = [pc EXCEPT ![self] = "Done"]
                /\ UNCHANGED << lock, queue, leader, active, need, replied, 
                                take >>

worker(self) == b_lock(self) \/ b_push(self) \/ b_admit(self)
                   \/ b_unlock(self) \/ b_step(self) \/ b_reply(self)
                   \/ b_relock(self) \/ b_wait(self)

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == (\E self \in Items: worker(self))
           \/ Terminating

Spec == /\ Init /\ [][Next]_vars
        /\ \A self \in Items : WF_vars(worker(self))

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 
=============================================================================
