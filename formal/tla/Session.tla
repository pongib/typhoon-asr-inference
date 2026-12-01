------------------------------ MODULE Session ------------------------------
(***************************************************************************)
(* A streaming session of an offline (full-context) checkpoint (`session`  *)
(* in engine/crates/typhoon-asr/src/bin/typhoon-asr-edge-server/           *)
(* stream.rs).                                                             *)
(*                                                                         *)
(* One task per connection.  The VAD splits the audio into segments; a     *)
(* segment that ends is queued for its final decode, and while a segment   *)
(* is open it is decoded again from its start every so often (a partial).  *)
(* The decodes are jobs for the server's worker pool, shared with every    *)
(* other request, and come back in whatever order the workers finish - so  *)
(* the task has one job in flight at a time (`busy`): the queued finals    *)
(* first, then a partial of the open segment.  Whenever no job is in       *)
(* flight the queue of finals is worked off until a job is out or it is    *)
(* empty; a final that is not decoded is passed over for the one behind    *)
(* it.  The queued finals are the session's backlog: while more than MAXP  *)
(* of them wait the socket is not read.  The client's end message closes   *)
(* the open segment, and so does the idle timer when the client sends      *)
(* nothing, and the server's stop; audio that arrives after that is        *)
(* dropped, and when nothing is queued or in flight the task sends `done`  *)
(* and closes.                                                             *)
(*                                                                         *)
(* Modelling: the audio and the VAD are choices (speech or not, a partial  *)
(* due or not, one cut or two in a message).  Any queued final may go      *)
(* undecoded - in the code that is a segment of one VAD frame, or a worker *)
(* pool that is gone.  The jobs in the pool are a set and a worker         *)
(* finishes any of them, which is what several workers and other sessions' *)
(* jobs amount to.  A send to a client that left fails.  Time is not       *)
(* modelled: the idle timer may fire whenever the socket is being read and *)
(* holds nothing.  The client sends at most N messages and then says end,  *)
(* leaves, or simply stops - connected and silent for ever.  Once the      *)
(* socket is closed every read of it returns the close again.  The server  *)
(* may be asked to stop at any moment, or never.                           *)
(*                                                                         *)
(* Three wrong variants, each of which TLC must reject:                    *)
(*   BUG = TRUE     a partial may be issued while another job is in        *)
(*                  flight: the results come back in any order - a partial *)
(*                  of the next segment before the final of the one before *)
(*                  it, or a partial after its own segment's final (Order);*)
(*   ONEPOP = TRUE  one queued final is looked at per turn of the loop, as *)
(*                  the code once did: a final that is passed over with    *)
(*                  another behind it and no job in flight leaves nothing  *)
(*                  to wake the loop when the socket is silent (the client *)
(*                  waits for `done`) or is not read (the backlog is over  *)
(*                  its limit) - a deadlock;                               *)
(*   IDLE = FALSE   no idle timer: the session of a client that stopped    *)
(*                  without a word never ends (a deadlock).                *)
(*                                                                         *)
(* Checked: one job in flight at most (OneInFlight); the queue of finals   *)
(* stays within the backlog plus what one message can add (Backlog); the   *)
(* events the client receives are in segment order and nothing of a        *)
(* segment follows its final (Order); `done` is the last event (DoneLast), *)
(* comes only after the client's end, the idle time or the server's stop   *)
(* (DoneAfterEnd) and reports the finals the client received, one for      *)
(* every final decode that was issued (DoneCounts); every session ends and *)
(* no job is left behind, whatever the client does (Termination, under     *)
(* weak fairness).                                                         *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets, TLC

CONSTANTS N,       \* messages of audio the client may send
          MAXP,    \* queued finals up to which the socket is read
          IDLE,    \* FALSE: no idle timer
          ONEPOP,  \* TRUE: one queued final per turn of the loop
          BUG      \* TRUE: a partial may be issued while a job is in flight

ASSUME N \in Nat /\ MAXP \in Nat /\ IDLE \in BOOLEAN /\ ONEPOP \in BOOLEAN /\ BUG \in BOOLEAN

(*--algorithm session
variables
  net = <<>>,          \* client -> server, in order: "audio", "end", "close"
  clientGone = FALSE,  \* the client closed the socket: a send to it fails
  jobs = {},           \* this session's jobs in the worker pool
  resq = <<>>,         \* results on their way back to the task
  njobs = 0,           \* jobs issued so far (their ids)
  issuedFinals = 0,    \* final decodes issued
  pending = <<>>,      \* the queue of finals: segments closed and not yet issued
  wsDone = FALSE,      \* the task returned
  sent = <<>>,         \* the events the client received, in order
  endSeen = FALSE,     \* the task read the client's end message
  idled = FALSE,       \* the idle timer ended the session
  stopping = FALSE,    \* the server was asked to stop
  stopped = FALSE;     \* ... and that ended the session

define
  HasSeg(e) == e.t \in {"partial", "final"}
  NFinals == Len(SelectSeq(sent, LAMBDA e : e.t = "final"))
  OneInFlight == Cardinality(jobs) + Len(resq) <= 1
  \* a message adds two finals at most and is only read with MAXP or fewer waiting; the stop of
  \* the server closes the open segment on top of that
  Backlog == Len(pending) <= MAXP + 3
  Order == \A i, j \in DOMAIN sent :
             (i < j /\ HasSeg(sent[i]) /\ HasSeg(sent[j])) =>
               /\ sent[i].seg <= sent[j].seg
               /\ (sent[i].t = "final" => sent[i].seg < sent[j].seg)
  DoneLast == \A i \in DOMAIN sent : sent[i].t = "done" => i = Len(sent)
  DoneAfterEnd == \A i \in DOMAIN sent : sent[i].t = "done" => (endSeen \/ idled \/ stopped)
  DoneCounts == \A i \in DOMAIN sent : sent[i].t = "done" =>
                  (sent[i].n = NFinals /\ NFinals = issuedFinals)
end define;

fair process client = "client"
variables left = N;
begin
c_send:
  while left > 0 do
    either
      net := Append(net, "audio");
      left := left - 1;
    or
      left := 0;
    end either;
  end while;
c_end:
  either
    net := Append(net, "end");        \* says end and waits for `done`
  or
    net := Append(net, "close");      \* leaves without a word
    clientGone := TRUE;
  or
    skip;                             \* stops: connected, and silent from here on
  end either;
c_leave:
  either
    skip;
  or
    \* one that said end, or stopped, may still leave later
    await ~clientGone;
    net := Append(net, "close");
    clientGone := TRUE;
  end either;
end process;

\* the shutdown signal: at any moment, or never
fair process signal = "signal"
begin
g_stop:
  either
    skip;
  or
    stopping := TRUE;
  end either;
end process;

fair process ws = "ws"
variables seg = 0, speech = FALSE, due = FALSE, busy = FALSE,
          ending = FALSE, finals = 0, msg = "", res = [t |-> "none"];
begin
s_select:
  either
    \* socket.recv(), if reading (the backlog is within its limit)
    await Len(pending) <= MAXP /\ net /= <<>>;
    msg := Head(net);
    if msg = "audio" then
      net := Tail(net);
      \* audio that arrives once the session is ending is not part of it
      if ~ending then
        \* seg.advance() over the new samples, until it finds no more pause
        either
          skip;
        or
          speech := TRUE;
        or
          speech := TRUE;
          due := TRUE;                \* 480 ms of new audio in a segment with speech
        or
          \* the segment (it has speech) ends in this message: its final is queued
          pending := Append(pending, seg);
          seg := seg + 1;
          speech := FALSE;
          due := FALSE;
        or
          \* two segments end in this message
          pending := pending \o <<seg, seg + 1>>;
          seg := seg + 2;
          speech := FALSE;
          due := FALSE;
        end either;
      end if;
    elsif msg = "end" then
      net := Tail(net);
      ending := TRUE;
      endSeen := TRUE;
      if speech then
        pending := Append(pending, seg);
        seg := seg + 1;
        speech := FALSE;
        due := FALSE;
      end if;
    else
      \* Close / None / an error (the close stays at the head of the socket)
      if speech /\ ~ending then
        pending := Append(pending, seg);
        seg := seg + 1;
        speech := FALSE;
        due := FALSE;
        ending := TRUE;
      else
        goto s_exit;                  \* break
      end if;
    end if;
  or
    \* res_rx.recv(): a decode came back
    await resq /= <<>>;
    res := Head(resq);
    resq := Tail(resq);
    busy := FALSE;
    if res.t = "final" then
      finals := finals + 1;
    end if;
    if clientGone then
      goto s_exit;                    \* socket.send failed: break
    else
      sent := Append(sent, [t |-> res.t, seg |-> res.seg]);
    end if;
  or
    \* the idle timer, while the socket is read and has nothing: as if the client had said end
    await IDLE /\ ~ending /\ Len(pending) <= MAXP /\ net = <<>>;
    ending := TRUE;
    idled := TRUE;
    if speech then
      pending := Append(pending, seg);
      seg := seg + 1;
      speech := FALSE;
      due := FALSE;
    end if;
  or
    \* the server is stopping: the same
    await stopping /\ ~ending;
    ending := TRUE;
    stopped := TRUE;
    if speech then
      pending := Append(pending, seg);
      seg := seg + 1;
      speech := FALSE;
      due := FALSE;
    end if;
  end either;
s_issue:
  \* one decode at a time: the queue of finals is worked off until a job is out or it is empty
  if ~busy /\ pending /= <<>> then
    \* `if cut > start + FRAME` and `submit`: this final may go undecoded
    with drop \in BOOLEAN do
      if ~drop then
        jobs := jobs \cup {[t |-> "final", seg |-> Head(pending), id |-> njobs]};
        njobs := njobs + 1;
        issuedFinals := issuedFinals + 1;
        busy := TRUE;
      end if;
    end with;
    pending := Tail(pending);
    if ONEPOP then
      goto s_check;                   \* wrong: one final per turn, whether it was issued or not
    else
      goto s_issue;                   \* the `while let` of the code
    end if;
  end if;
s_partial:
  \* then a partial of the open segment (none once the session is ending)
  if (~busy \/ BUG) /\ ~ending /\ pending = <<>> /\ speech /\ due then
    due := FALSE;
    jobs := jobs \cup {[t |-> "partial", seg |-> seg, id |-> njobs]};
    njobs := njobs + 1;
    busy := TRUE;
  end if;
s_check:
  if ending /\ ~busy /\ pending = <<>> then
    if ~clientGone then
      sent := Append(sent, [t |-> "done", n |-> finals]);
    end if;
  else
    goto s_select;
  end if;
s_exit:
  wsDone := TRUE;
end process;

fair process worker = "worker"
begin
k_loop:
  either
    \* any job of the pool finishes; its result is sent back (to nobody, once the task is gone)
    await jobs /= {};
    with j \in jobs do
      jobs := jobs \ {j};
      if ~wsDone then
        resq := Append(resq, j);
      end if;
    end with;
    goto k_loop;
  or
    await jobs = {} /\ wsDone;
  end either;
end process;
end algorithm; *)
\* BEGIN TRANSLATION (chksum(pcal) = "683f1b1a" /\ chksum(tla) = "6e9270f2")
VARIABLES net, clientGone, jobs, resq, njobs, issuedFinals, pending, wsDone, 
          sent, endSeen, idled, stopping, stopped, pc

(* define statement *)
HasSeg(e) == e.t \in {"partial", "final"}
NFinals == Len(SelectSeq(sent, LAMBDA e : e.t = "final"))
OneInFlight == Cardinality(jobs) + Len(resq) <= 1


Backlog == Len(pending) <= MAXP + 3
Order == \A i, j \in DOMAIN sent :
           (i < j /\ HasSeg(sent[i]) /\ HasSeg(sent[j])) =>
             /\ sent[i].seg <= sent[j].seg
             /\ (sent[i].t = "final" => sent[i].seg < sent[j].seg)
DoneLast == \A i \in DOMAIN sent : sent[i].t = "done" => i = Len(sent)
DoneAfterEnd == \A i \in DOMAIN sent : sent[i].t = "done" => (endSeen \/ idled \/ stopped)
DoneCounts == \A i \in DOMAIN sent : sent[i].t = "done" =>
                (sent[i].n = NFinals /\ NFinals = issuedFinals)

VARIABLES left, seg, speech, due, busy, ending, finals, msg, res

vars == << net, clientGone, jobs, resq, njobs, issuedFinals, pending, wsDone, 
           sent, endSeen, idled, stopping, stopped, pc, left, seg, speech, 
           due, busy, ending, finals, msg, res >>

ProcSet == {"client"} \cup {"signal"} \cup {"ws"} \cup {"worker"}

Init == (* Global variables *)
        /\ net = <<>>
        /\ clientGone = FALSE
        /\ jobs = {}
        /\ resq = <<>>
        /\ njobs = 0
        /\ issuedFinals = 0
        /\ pending = <<>>
        /\ wsDone = FALSE
        /\ sent = <<>>
        /\ endSeen = FALSE
        /\ idled = FALSE
        /\ stopping = FALSE
        /\ stopped = FALSE
        (* Process client *)
        /\ left = N
        (* Process ws *)
        /\ seg = 0
        /\ speech = FALSE
        /\ due = FALSE
        /\ busy = FALSE
        /\ ending = FALSE
        /\ finals = 0
        /\ msg = ""
        /\ res = [t |-> "none"]
        /\ pc = [self \in ProcSet |-> CASE self = "client" -> "c_send"
                                        [] self = "signal" -> "g_stop"
                                        [] self = "ws" -> "s_select"
                                        [] self = "worker" -> "k_loop"]

c_send == /\ pc["client"] = "c_send"
          /\ IF left > 0
                THEN /\ \/ /\ net' = Append(net, "audio")
                           /\ left' = left - 1
                        \/ /\ left' = 0
                           /\ net' = net
                     /\ pc' = [pc EXCEPT !["client"] = "c_send"]
                ELSE /\ pc' = [pc EXCEPT !["client"] = "c_end"]
                     /\ UNCHANGED << net, left >>
          /\ UNCHANGED << clientGone, jobs, resq, njobs, issuedFinals, pending, 
                          wsDone, sent, endSeen, idled, stopping, stopped, seg, 
                          speech, due, busy, ending, finals, msg, res >>

c_end == /\ pc["client"] = "c_end"
         /\ \/ /\ net' = Append(net, "end")
               /\ UNCHANGED clientGone
            \/ /\ net' = Append(net, "close")
               /\ clientGone' = TRUE
            \/ /\ TRUE
               /\ UNCHANGED <<net, clientGone>>
         /\ pc' = [pc EXCEPT !["client"] = "c_leave"]
         /\ UNCHANGED << jobs, resq, njobs, issuedFinals, pending, wsDone, 
                         sent, endSeen, idled, stopping, stopped, left, seg, 
                         speech, due, busy, ending, finals, msg, res >>

c_leave == /\ pc["client"] = "c_leave"
           /\ \/ /\ TRUE
                 /\ UNCHANGED <<net, clientGone>>
              \/ /\ ~clientGone
                 /\ net' = Append(net, "close")
                 /\ clientGone' = TRUE
           /\ pc' = [pc EXCEPT !["client"] = "Done"]
           /\ UNCHANGED << jobs, resq, njobs, issuedFinals, pending, wsDone, 
                           sent, endSeen, idled, stopping, stopped, left, seg, 
                           speech, due, busy, ending, finals, msg, res >>

client == c_send \/ c_end \/ c_leave

g_stop == /\ pc["signal"] = "g_stop"
          /\ \/ /\ TRUE
                /\ UNCHANGED stopping
             \/ /\ stopping' = TRUE
          /\ pc' = [pc EXCEPT !["signal"] = "Done"]
          /\ UNCHANGED << net, clientGone, jobs, resq, njobs, issuedFinals, 
                          pending, wsDone, sent, endSeen, idled, stopped, left, 
                          seg, speech, due, busy, ending, finals, msg, res >>

signal == g_stop

s_select == /\ pc["ws"] = "s_select"
            /\ \/ /\ Len(pending) <= MAXP /\ net /= <<>>
                  /\ msg' = Head(net)
                  /\ IF msg' = "audio"
                        THEN /\ net' = Tail(net)
                             /\ IF ~ending
                                   THEN /\ \/ /\ TRUE
                                              /\ UNCHANGED <<pending, seg, speech, due>>
                                           \/ /\ speech' = TRUE
                                              /\ UNCHANGED <<pending, seg, due>>
                                           \/ /\ speech' = TRUE
                                              /\ due' = TRUE
                                              /\ UNCHANGED <<pending, seg>>
                                           \/ /\ pending' = Append(pending, seg)
                                              /\ seg' = seg + 1
                                              /\ speech' = FALSE
                                              /\ due' = FALSE
                                           \/ /\ pending' = pending \o <<seg, seg + 1>>
                                              /\ seg' = seg + 2
                                              /\ speech' = FALSE
                                              /\ due' = FALSE
                                   ELSE /\ TRUE
                                        /\ UNCHANGED << pending, seg, speech, 
                                                        due >>
                             /\ pc' = [pc EXCEPT !["ws"] = "s_issue"]
                             /\ UNCHANGED << endSeen, ending >>
                        ELSE /\ IF msg' = "end"
                                   THEN /\ net' = Tail(net)
                                        /\ ending' = TRUE
                                        /\ endSeen' = TRUE
                                        /\ IF speech
                                              THEN /\ pending' = Append(pending, seg)
                                                   /\ seg' = seg + 1
                                                   /\ speech' = FALSE
                                                   /\ due' = FALSE
                                              ELSE /\ TRUE
                                                   /\ UNCHANGED << pending, 
                                                                   seg, speech, 
                                                                   due >>
                                        /\ pc' = [pc EXCEPT !["ws"] = "s_issue"]
                                   ELSE /\ IF speech /\ ~ending
                                              THEN /\ pending' = Append(pending, seg)
                                                   /\ seg' = seg + 1
                                                   /\ speech' = FALSE
                                                   /\ due' = FALSE
                                                   /\ ending' = TRUE
                                                   /\ pc' = [pc EXCEPT !["ws"] = "s_issue"]
                                              ELSE /\ pc' = [pc EXCEPT !["ws"] = "s_exit"]
                                                   /\ UNCHANGED << pending, 
                                                                   seg, speech, 
                                                                   due, ending >>
                                        /\ UNCHANGED << net, endSeen >>
                  /\ UNCHANGED <<resq, sent, idled, stopped, busy, finals, res>>
               \/ /\ resq /= <<>>
                  /\ res' = Head(resq)
                  /\ resq' = Tail(resq)
                  /\ busy' = FALSE
                  /\ IF res'.t = "final"
                        THEN /\ finals' = finals + 1
                        ELSE /\ TRUE
                             /\ UNCHANGED finals
                  /\ IF clientGone
                        THEN /\ pc' = [pc EXCEPT !["ws"] = "s_exit"]
                             /\ sent' = sent
                        ELSE /\ sent' = Append(sent, [t |-> res'.t, seg |-> res'.seg])
                             /\ pc' = [pc EXCEPT !["ws"] = "s_issue"]
                  /\ UNCHANGED <<net, pending, endSeen, idled, stopped, seg, speech, due, ending, msg>>
               \/ /\ IDLE /\ ~ending /\ Len(pending) <= MAXP /\ net = <<>>
                  /\ ending' = TRUE
                  /\ idled' = TRUE
                  /\ IF speech
                        THEN /\ pending' = Append(pending, seg)
                             /\ seg' = seg + 1
                             /\ speech' = FALSE
                             /\ due' = FALSE
                        ELSE /\ TRUE
                             /\ UNCHANGED << pending, seg, speech, due >>
                  /\ pc' = [pc EXCEPT !["ws"] = "s_issue"]
                  /\ UNCHANGED <<net, resq, sent, endSeen, stopped, busy, finals, msg, res>>
               \/ /\ stopping /\ ~ending
                  /\ ending' = TRUE
                  /\ stopped' = TRUE
                  /\ IF speech
                        THEN /\ pending' = Append(pending, seg)
                             /\ seg' = seg + 1
                             /\ speech' = FALSE
                             /\ due' = FALSE
                        ELSE /\ TRUE
                             /\ UNCHANGED << pending, seg, speech, due >>
                  /\ pc' = [pc EXCEPT !["ws"] = "s_issue"]
                  /\ UNCHANGED <<net, resq, sent, endSeen, idled, busy, finals, msg, res>>
            /\ UNCHANGED << clientGone, jobs, njobs, issuedFinals, wsDone, 
                            stopping, left >>

s_issue == /\ pc["ws"] = "s_issue"
           /\ IF ~busy /\ pending /= <<>>
                 THEN /\ \E drop \in BOOLEAN:
                           IF ~drop
                              THEN /\ jobs' = (jobs \cup {[t |-> "final", seg |-> Head(pending), id |-> njobs]})
                                   /\ njobs' = njobs + 1
                                   /\ issuedFinals' = issuedFinals + 1
                                   /\ busy' = TRUE
                              ELSE /\ TRUE
                                   /\ UNCHANGED << jobs, njobs, issuedFinals, 
                                                   busy >>
                      /\ pending' = Tail(pending)
                      /\ IF ONEPOP
                            THEN /\ pc' = [pc EXCEPT !["ws"] = "s_check"]
                            ELSE /\ pc' = [pc EXCEPT !["ws"] = "s_issue"]
                 ELSE /\ pc' = [pc EXCEPT !["ws"] = "s_partial"]
                      /\ UNCHANGED << jobs, njobs, issuedFinals, pending, busy >>
           /\ UNCHANGED << net, clientGone, resq, wsDone, sent, endSeen, idled, 
                           stopping, stopped, left, seg, speech, due, ending, 
                           finals, msg, res >>

s_partial == /\ pc["ws"] = "s_partial"
             /\ IF (~busy \/ BUG) /\ ~ending /\ pending = <<>> /\ speech /\ due
                   THEN /\ due' = FALSE
                        /\ jobs' = (jobs \cup {[t |-> "partial", seg |-> seg, id |-> njobs]})
                        /\ njobs' = njobs + 1
                        /\ busy' = TRUE
                   ELSE /\ TRUE
                        /\ UNCHANGED << jobs, njobs, due, busy >>
             /\ pc' = [pc EXCEPT !["ws"] = "s_check"]
             /\ UNCHANGED << net, clientGone, resq, issuedFinals, pending, 
                             wsDone, sent, endSeen, idled, stopping, stopped, 
                             left, seg, speech, ending, finals, msg, res >>

s_check == /\ pc["ws"] = "s_check"
           /\ IF ending /\ ~busy /\ pending = <<>>
                 THEN /\ IF ~clientGone
                            THEN /\ sent' = Append(sent, [t |-> "done", n |-> finals])
                            ELSE /\ TRUE
                                 /\ sent' = sent
                      /\ pc' = [pc EXCEPT !["ws"] = "s_exit"]
                 ELSE /\ pc' = [pc EXCEPT !["ws"] = "s_select"]
                      /\ sent' = sent
           /\ UNCHANGED << net, clientGone, jobs, resq, njobs, issuedFinals, 
                           pending, wsDone, endSeen, idled, stopping, stopped, 
                           left, seg, speech, due, busy, ending, finals, msg, 
                           res >>

s_exit == /\ pc["ws"] = "s_exit"
          /\ wsDone' = TRUE
          /\ pc' = [pc EXCEPT !["ws"] = "Done"]
          /\ UNCHANGED << net, clientGone, jobs, resq, njobs, issuedFinals, 
                          pending, sent, endSeen, idled, stopping, stopped, 
                          left, seg, speech, due, busy, ending, finals, msg, 
                          res >>

ws == s_select \/ s_issue \/ s_partial \/ s_check \/ s_exit

k_loop == /\ pc["worker"] = "k_loop"
          /\ \/ /\ jobs /= {}
                /\ \E j \in jobs:
                     /\ jobs' = jobs \ {j}
                     /\ IF ~wsDone
                           THEN /\ resq' = Append(resq, j)
                           ELSE /\ TRUE
                                /\ resq' = resq
                /\ pc' = [pc EXCEPT !["worker"] = "k_loop"]
             \/ /\ jobs = {} /\ wsDone
                /\ pc' = [pc EXCEPT !["worker"] = "Done"]
                /\ UNCHANGED <<jobs, resq>>
          /\ UNCHANGED << net, clientGone, njobs, issuedFinals, pending, 
                          wsDone, sent, endSeen, idled, stopping, stopped, 
                          left, seg, speech, due, busy, ending, finals, msg, 
                          res >>

worker == k_loop

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == client \/ signal \/ ws \/ worker
           \/ Terminating

Spec == /\ Init /\ [][Next]_vars
        /\ WF_vars(client)
        /\ WF_vars(signal)
        /\ WF_vars(ws)
        /\ WF_vars(worker)

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 
=============================================================================
