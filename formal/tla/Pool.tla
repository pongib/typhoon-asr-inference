------------------------------- MODULE Pool -------------------------------
(***************************************************************************)
(* The spin-waiting fork-join pool of engine/crates/typhoon-asr-edge/src/   *)
(* pool.rs.  One dispatcher (the thread calling `run`) and W workers.       *)
(*                                                                         *)
(* dispatch(n): write the job, n_tasks, next (0, or n in static mode),     *)
(*   done = 0, static_mode; epoch += 1 (SeqCst); if parked > 0 unpark      *)
(*   every worker; run its own share (task 0 in static mode, else pull     *)
(*   from `next`); spin until done == W; clear the job.                    *)
(* worker: spin on `epoch` until it moves; after SPIN_LIMIT spins:         *)
(*   parked += 1; if epoch still unchanged, park; parked -= 1.  On a new   *)
(*   epoch: read the job and n_tasks; static: run task `self` if < n;      *)
(*   dynamic: pull tasks from `next` until >= n; done += 1.                *)
(*                                                                         *)
(* Modelling: every atomic of the Rust code is one step and the memory is  *)
(* sequentially consistent (the stores before the SeqCst epoch increment   *)
(* are visible to a worker that observed the increment: release/acquire).  *)
(* SPIN_LIMIT is a nondeterministic choice to park at any spin; `park`     *)
(* blocks until an `unpark` token — the 20 ms timeout of park_timeout is   *)
(* left out on purpose, so a lost wake-up would show as a stuck dispatch.  *)
(* The workers leave through the `shutdown` flag once every region ran.    *)
(*                                                                         *)
(* BUG = TRUE swaps the worker's two steps before parking (look at the     *)
(* epoch first, announce the park second): the classic lost wake-up, which *)
(* TLC then reports as a violation of Termination.                         *)
(*                                                                         *)
(* Checked: every task of every region runs exactly once (NeverTwice,      *)
(* AllRan); a worker only touches the job while the dispatcher holds it    *)
(* (JobLive); `done` never exceeds W; a worker never lags more than one    *)
(* epoch (EpochLag); every dispatch returns and all threads terminate      *)
(* (Termination, under weak fairness).                                     *)
(***************************************************************************)
EXTENDS Naturals, FiniteSets, TLC

CONSTANTS W,       \* worker threads (the caller is thread 0)
          E,       \* regions (calls of `run`)
          N,       \* tasks per region
          STATIC,  \* the regions run in static mode (thread j runs task j)
          BUG      \* TRUE: the lost-wake-up ordering

ASSUME W \in Nat \ {0} /\ E \in Nat /\ N \in Nat \ {0} /\ STATIC \subseteq 1..E /\ BUG \in BOOLEAN

Workers == 1..W
Tasks == 0..N-1

(*--algorithm pool
variables
  epoch = 0, nTasks = 0, next = 0, done = 0, parked = 0,
  staticMode = FALSE,
  jobValid = FALSE,                        \* the `job` slot holds a live reference
  shutdown = FALSE,
  token = [w \in Workers |-> FALSE],       \* std::thread::park / unpark token
  seen = [w \in Workers |-> 0],            \* each worker's last epoch
  runs = [rg \in 1..E |-> [tk \in Tasks |-> 0]],   \* times task tk of region rg ran
  returned = 0;                            \* regions whose dispatch has returned

define
  NeverTwice == \A rg \in 1..E : \A tk \in Tasks : runs[rg][tk] <= 1
  AllRan == \A rg \in 1..returned : \A tk \in Tasks : runs[rg][tk] = 1
  JobLive == \A w \in Workers :
               pc[w] \in {"w_read", "w_static", "w_dyn", "w_task"} => jobValid
  DoneBound == done <= W
  EpochLag == \A w \in Workers : seen[w] <= epoch /\ epoch - seen[w] <= 1
end define;

fair process dispatcher = 0
variables r = 1, i = 0;
begin
d_loop:
  while r <= E do
d_setup:
    jobValid := TRUE;
    nTasks := N;
    staticMode := (r \in STATIC);
    next := IF r \in STATIC THEN N ELSE 0;
    done := 0;
d_publish:
    epoch := epoch + 1;
d_wake:
    if parked > 0 then
      token := [w \in Workers |-> TRUE];
    end if;
d_own:
    if staticMode then
      runs[r][0] := runs[r][0] + 1;
    else
d_dyn:
      while TRUE do
        i := next;
        next := next + 1;
        if i >= nTasks then
          goto d_wait;
        end if;
d_task:
        runs[r][i] := runs[r][i] + 1;
      end while;
    end if;
d_wait:
    await done = W;
d_clear:
    jobValid := FALSE;
    returned := r;
    r := r + 1;
  end while;
d_shutdown:
  shutdown := TRUE;
end process;

fair process worker \in Workers
variables n = 0, j = 0;
begin
w_spin:
  while TRUE do
    if epoch /= seen[self] then
      seen[self] := epoch;
      goto w_read;
    elsif shutdown then
      goto w_exit;
    end if;
w_choose:
    either
      skip;                                \* spin once more
    or
      if BUG then
        \* wrong order: look at the epoch first, announce the park second
        if epoch = seen[self] then
w_bug_inc:
          parked := parked + 1;
w_bug_park:
          await token[self] \/ shutdown;
          token[self] := FALSE;
w_bug_dec:
          parked := parked - 1;
        end if;
      else
w_parkinc:
        parked := parked + 1;
w_parkchk:
        if epoch = seen[self] then
w_park:
          await token[self] \/ shutdown;   \* park_timeout returns on its own only once shut down
          token[self] := FALSE;
        end if;
w_parkdec:
        parked := parked - 1;
      end if;
    end either;
  end while;
w_read:
  assert jobValid;
  n := nTasks;
  if staticMode then
w_static:
    if self < n then
      runs[seen[self]][self] := runs[seen[self]][self] + 1;
    end if;
  else
w_dyn:
    while TRUE do
      j := next;
      next := next + 1;
      if j >= n then
        goto w_done;
      end if;
w_task:
      runs[seen[self]][j] := runs[seen[self]][j] + 1;
    end while;
  end if;
w_done:
  done := done + 1;
  goto w_spin;
w_exit:
  skip;
end process;
end algorithm; *)
\* BEGIN TRANSLATION (chksum(pcal) = "3c7a60a8" /\ chksum(tla) = "8c14b8ef")
VARIABLES epoch, nTasks, next, done, parked, staticMode, jobValid, shutdown, 
          token, seen, runs, returned, pc

(* define statement *)
NeverTwice == \A rg \in 1..E : \A tk \in Tasks : runs[rg][tk] <= 1
AllRan == \A rg \in 1..returned : \A tk \in Tasks : runs[rg][tk] = 1
JobLive == \A w \in Workers :
             pc[w] \in {"w_read", "w_static", "w_dyn", "w_task"} => jobValid
DoneBound == done <= W
EpochLag == \A w \in Workers : seen[w] <= epoch /\ epoch - seen[w] <= 1

VARIABLES r, i, n, j

vars == << epoch, nTasks, next, done, parked, staticMode, jobValid, shutdown, 
           token, seen, runs, returned, pc, r, i, n, j >>

ProcSet == {0} \cup (Workers)

Init == (* Global variables *)
        /\ epoch = 0
        /\ nTasks = 0
        /\ next = 0
        /\ done = 0
        /\ parked = 0
        /\ staticMode = FALSE
        /\ jobValid = FALSE
        /\ shutdown = FALSE
        /\ token = [w \in Workers |-> FALSE]
        /\ seen = [w \in Workers |-> 0]
        /\ runs = [rg \in 1..E |-> [tk \in Tasks |-> 0]]
        /\ returned = 0
        (* Process dispatcher *)
        /\ r = 1
        /\ i = 0
        (* Process worker *)
        /\ n = [self \in Workers |-> 0]
        /\ j = [self \in Workers |-> 0]
        /\ pc = [self \in ProcSet |-> CASE self = 0 -> "d_loop"
                                        [] self \in Workers -> "w_spin"]

d_loop == /\ pc[0] = "d_loop"
          /\ IF r <= E
                THEN /\ pc' = [pc EXCEPT ![0] = "d_setup"]
                ELSE /\ pc' = [pc EXCEPT ![0] = "d_shutdown"]
          /\ UNCHANGED << epoch, nTasks, next, done, parked, staticMode, 
                          jobValid, shutdown, token, seen, runs, returned, r, 
                          i, n, j >>

d_setup == /\ pc[0] = "d_setup"
           /\ jobValid' = TRUE
           /\ nTasks' = N
           /\ staticMode' = (r \in STATIC)
           /\ next' = (IF r \in STATIC THEN N ELSE 0)
           /\ done' = 0
           /\ pc' = [pc EXCEPT ![0] = "d_publish"]
           /\ UNCHANGED << epoch, parked, shutdown, token, seen, runs, 
                           returned, r, i, n, j >>

d_publish == /\ pc[0] = "d_publish"
             /\ epoch' = epoch + 1
             /\ pc' = [pc EXCEPT ![0] = "d_wake"]
             /\ UNCHANGED << nTasks, next, done, parked, staticMode, jobValid, 
                             shutdown, token, seen, runs, returned, r, i, n, j >>

d_wake == /\ pc[0] = "d_wake"
          /\ IF parked > 0
                THEN /\ token' = [w \in Workers |-> TRUE]
                ELSE /\ TRUE
                     /\ token' = token
          /\ pc' = [pc EXCEPT ![0] = "d_own"]
          /\ UNCHANGED << epoch, nTasks, next, done, parked, staticMode, 
                          jobValid, shutdown, seen, runs, returned, r, i, n, j >>

d_own == /\ pc[0] = "d_own"
         /\ IF staticMode
               THEN /\ runs' = [runs EXCEPT ![r][0] = runs[r][0] + 1]
                    /\ pc' = [pc EXCEPT ![0] = "d_wait"]
               ELSE /\ pc' = [pc EXCEPT ![0] = "d_dyn"]
                    /\ runs' = runs
         /\ UNCHANGED << epoch, nTasks, next, done, parked, staticMode, 
                         jobValid, shutdown, token, seen, returned, r, i, n, j >>

d_dyn == /\ pc[0] = "d_dyn"
         /\ i' = next
         /\ next' = next + 1
         /\ IF i' >= nTasks
               THEN /\ pc' = [pc EXCEPT ![0] = "d_wait"]
               ELSE /\ pc' = [pc EXCEPT ![0] = "d_task"]
         /\ UNCHANGED << epoch, nTasks, done, parked, staticMode, jobValid, 
                         shutdown, token, seen, runs, returned, r, n, j >>

d_task == /\ pc[0] = "d_task"
          /\ runs' = [runs EXCEPT ![r][i] = runs[r][i] + 1]
          /\ pc' = [pc EXCEPT ![0] = "d_dyn"]
          /\ UNCHANGED << epoch, nTasks, next, done, parked, staticMode, 
                          jobValid, shutdown, token, seen, returned, r, i, n, 
                          j >>

d_wait == /\ pc[0] = "d_wait"
          /\ done = W
          /\ pc' = [pc EXCEPT ![0] = "d_clear"]
          /\ UNCHANGED << epoch, nTasks, next, done, parked, staticMode, 
                          jobValid, shutdown, token, seen, runs, returned, r, 
                          i, n, j >>

d_clear == /\ pc[0] = "d_clear"
           /\ jobValid' = FALSE
           /\ returned' = r
           /\ r' = r + 1
           /\ pc' = [pc EXCEPT ![0] = "d_loop"]
           /\ UNCHANGED << epoch, nTasks, next, done, parked, staticMode, 
                           shutdown, token, seen, runs, i, n, j >>

d_shutdown == /\ pc[0] = "d_shutdown"
              /\ shutdown' = TRUE
              /\ pc' = [pc EXCEPT ![0] = "Done"]
              /\ UNCHANGED << epoch, nTasks, next, done, parked, staticMode, 
                              jobValid, token, seen, runs, returned, r, i, n, 
                              j >>

dispatcher == d_loop \/ d_setup \/ d_publish \/ d_wake \/ d_own \/ d_dyn
                 \/ d_task \/ d_wait \/ d_clear \/ d_shutdown

w_spin(self) == /\ pc[self] = "w_spin"
                /\ IF epoch /= seen[self]
                      THEN /\ seen' = [seen EXCEPT ![self] = epoch]
                           /\ pc' = [pc EXCEPT ![self] = "w_read"]
                      ELSE /\ IF shutdown
                                 THEN /\ pc' = [pc EXCEPT ![self] = "w_exit"]
                                 ELSE /\ pc' = [pc EXCEPT ![self] = "w_choose"]
                           /\ seen' = seen
                /\ UNCHANGED << epoch, nTasks, next, done, parked, staticMode, 
                                jobValid, shutdown, token, runs, returned, r, 
                                i, n, j >>

w_choose(self) == /\ pc[self] = "w_choose"
                  /\ \/ /\ TRUE
                        /\ pc' = [pc EXCEPT ![self] = "w_spin"]
                     \/ /\ IF BUG
                              THEN /\ IF epoch = seen[self]
                                         THEN /\ pc' = [pc EXCEPT ![self] = "w_bug_inc"]
                                         ELSE /\ pc' = [pc EXCEPT ![self] = "w_spin"]
                              ELSE /\ pc' = [pc EXCEPT ![self] = "w_parkinc"]
                  /\ UNCHANGED << epoch, nTasks, next, done, parked, 
                                  staticMode, jobValid, shutdown, token, seen, 
                                  runs, returned, r, i, n, j >>

w_parkinc(self) == /\ pc[self] = "w_parkinc"
                   /\ parked' = parked + 1
                   /\ pc' = [pc EXCEPT ![self] = "w_parkchk"]
                   /\ UNCHANGED << epoch, nTasks, next, done, staticMode, 
                                   jobValid, shutdown, token, seen, runs, 
                                   returned, r, i, n, j >>

w_parkchk(self) == /\ pc[self] = "w_parkchk"
                   /\ IF epoch = seen[self]
                         THEN /\ pc' = [pc EXCEPT ![self] = "w_park"]
                         ELSE /\ pc' = [pc EXCEPT ![self] = "w_parkdec"]
                   /\ UNCHANGED << epoch, nTasks, next, done, parked, 
                                   staticMode, jobValid, shutdown, token, seen, 
                                   runs, returned, r, i, n, j >>

w_park(self) == /\ pc[self] = "w_park"
                /\ token[self] \/ shutdown
                /\ token' = [token EXCEPT ![self] = FALSE]
                /\ pc' = [pc EXCEPT ![self] = "w_parkdec"]
                /\ UNCHANGED << epoch, nTasks, next, done, parked, staticMode, 
                                jobValid, shutdown, seen, runs, returned, r, i, 
                                n, j >>

w_parkdec(self) == /\ pc[self] = "w_parkdec"
                   /\ parked' = parked - 1
                   /\ pc' = [pc EXCEPT ![self] = "w_spin"]
                   /\ UNCHANGED << epoch, nTasks, next, done, staticMode, 
                                   jobValid, shutdown, token, seen, runs, 
                                   returned, r, i, n, j >>

w_bug_inc(self) == /\ pc[self] = "w_bug_inc"
                   /\ parked' = parked + 1
                   /\ pc' = [pc EXCEPT ![self] = "w_bug_park"]
                   /\ UNCHANGED << epoch, nTasks, next, done, staticMode, 
                                   jobValid, shutdown, token, seen, runs, 
                                   returned, r, i, n, j >>

w_bug_park(self) == /\ pc[self] = "w_bug_park"
                    /\ token[self] \/ shutdown
                    /\ token' = [token EXCEPT ![self] = FALSE]
                    /\ pc' = [pc EXCEPT ![self] = "w_bug_dec"]
                    /\ UNCHANGED << epoch, nTasks, next, done, parked, 
                                    staticMode, jobValid, shutdown, seen, runs, 
                                    returned, r, i, n, j >>

w_bug_dec(self) == /\ pc[self] = "w_bug_dec"
                   /\ parked' = parked - 1
                   /\ pc' = [pc EXCEPT ![self] = "w_spin"]
                   /\ UNCHANGED << epoch, nTasks, next, done, staticMode, 
                                   jobValid, shutdown, token, seen, runs, 
                                   returned, r, i, n, j >>

w_read(self) == /\ pc[self] = "w_read"
                /\ Assert(jobValid, 
                          "Failure of assertion at line 150, column 3.")
                /\ n' = [n EXCEPT ![self] = nTasks]
                /\ IF staticMode
                      THEN /\ pc' = [pc EXCEPT ![self] = "w_static"]
                      ELSE /\ pc' = [pc EXCEPT ![self] = "w_dyn"]
                /\ UNCHANGED << epoch, nTasks, next, done, parked, staticMode, 
                                jobValid, shutdown, token, seen, runs, 
                                returned, r, i, j >>

w_static(self) == /\ pc[self] = "w_static"
                  /\ IF self < n[self]
                        THEN /\ runs' = [runs EXCEPT ![seen[self]][self] = runs[seen[self]][self] + 1]
                        ELSE /\ TRUE
                             /\ runs' = runs
                  /\ pc' = [pc EXCEPT ![self] = "w_done"]
                  /\ UNCHANGED << epoch, nTasks, next, done, parked, 
                                  staticMode, jobValid, shutdown, token, seen, 
                                  returned, r, i, n, j >>

w_dyn(self) == /\ pc[self] = "w_dyn"
               /\ j' = [j EXCEPT ![self] = next]
               /\ next' = next + 1
               /\ IF j'[self] >= n[self]
                     THEN /\ pc' = [pc EXCEPT ![self] = "w_done"]
                     ELSE /\ pc' = [pc EXCEPT ![self] = "w_task"]
               /\ UNCHANGED << epoch, nTasks, done, parked, staticMode, 
                               jobValid, shutdown, token, seen, runs, returned, 
                               r, i, n >>

w_task(self) == /\ pc[self] = "w_task"
                /\ runs' = [runs EXCEPT ![seen[self]][j[self]] = runs[seen[self]][j[self]] + 1]
                /\ pc' = [pc EXCEPT ![self] = "w_dyn"]
                /\ UNCHANGED << epoch, nTasks, next, done, parked, staticMode, 
                                jobValid, shutdown, token, seen, returned, r, 
                                i, n, j >>

w_done(self) == /\ pc[self] = "w_done"
                /\ done' = done + 1
                /\ pc' = [pc EXCEPT ![self] = "w_spin"]
                /\ UNCHANGED << epoch, nTasks, next, parked, staticMode, 
                                jobValid, shutdown, token, seen, runs, 
                                returned, r, i, n, j >>

w_exit(self) == /\ pc[self] = "w_exit"
                /\ TRUE
                /\ pc' = [pc EXCEPT ![self] = "Done"]
                /\ UNCHANGED << epoch, nTasks, next, done, parked, staticMode, 
                                jobValid, shutdown, token, seen, runs, 
                                returned, r, i, n, j >>

worker(self) == w_spin(self) \/ w_choose(self) \/ w_parkinc(self)
                   \/ w_parkchk(self) \/ w_park(self) \/ w_parkdec(self)
                   \/ w_bug_inc(self) \/ w_bug_park(self)
                   \/ w_bug_dec(self) \/ w_read(self) \/ w_static(self)
                   \/ w_dyn(self) \/ w_task(self) \/ w_done(self)
                   \/ w_exit(self)

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == dispatcher
           \/ (\E self \in Workers: worker(self))
           \/ Terminating

Spec == /\ Init /\ [][Next]_vars
        /\ WF_vars(dispatcher)
        /\ \A self \in Workers : WF_vars(worker(self))

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 
=============================================================================
