---------------------------- MODULE SessionCache ----------------------------
(***************************************************************************)
(* A streaming session of a cache-aware checkpoint (`session_cache` and    *)
(* `stream_thread` in engine/crates/typhoon-asr/src/bin/                   *)
(* typhoon-asr-edge-server/stream.rs).                                     *)
(*                                                                         *)
(* Two threads per connection.  The WebSocket task reads the socket; the   *)
(* audio of a message goes to the engine thread in packets, the VAD runs   *)
(* after each and may end the segment there (`Cut`), and the client's end  *)
(* message or its leaving sends `End`.  The packets wait in the task's     *)
(* outbox for room in the queue to the engine thread, which holds CAP      *)
(* commands and no more, and the socket is not read while one of them      *)
(* waits: a client that sends faster than the engine decodes is held back. *)
(* A client that sends nothing for the idle time is taken to have said     *)
(* end, and so is every client when the server is asked to stop.  The task *)
(* forwards every event of the engine thread to the client                 *)
(* and counts the finals.  The engine thread takes the commands in order:  *)
(* audio may give a partial, a cut or the end gives the final of the       *)
(* segment when it had speech; after `End` the thread returns.  When it is *)
(* gone and its events are all forwarded the task sends `done` and closes. *)
(*                                                                         *)
(* Modelling: the queue of events is unbounded, as in the code (the engine *)
(* thread never waits for the task).  Reserving room in the command queue  *)
(* fails when the engine thread is gone; a read from the event queue       *)
(* returns nothing when the engine thread is gone and the queue is empty;  *)
(* a send to a client that left fails.  `select!` takes any branch that is *)
(* ready.  The audio, the VAD and the decoder are choices: one or MAXPK    *)
(* packets in a message, speech or not, a cut or not, new tokens or not.   *)
(* Time is not modelled: the idle timer may fire whenever the socket is    *)
(* being read and holds nothing.  The client sends at most N messages and  *)
(* then says end, leaves, or simply stops - connected and silent for ever. *)
(* The server may be asked to stop at any moment, or never.                *)
(* FAIL = TRUE lets the creation of the engine's session fail (at the      *)
(* start and after each cut): an `error` event, and the thread returns.    *)
(*                                                                         *)
(* Three wrong variants, each of which TLC must reject:                    *)
(*   BUG = TRUE        `done` once the client said end and no event is     *)
(*                     waiting, without waiting for the engine thread: the *)
(*                     final of the last segment is lost (DoneCounts);     *)
(*   UNBOUNDED = TRUE  commands go to the queue whether it has room or     *)
(*                     not: it grows past its capacity (Bounded);          *)
(*   IDLE = FALSE      no idle timer: the session of a client that stopped *)
(*                     without a word never ends (a deadlock).             *)
(*                                                                         *)
(* Checked: the command queue never holds more than CAP commands           *)
(* (Bounded); the events the client receives are in segment order and      *)
(* nothing of a segment follows its final (Order); `done` is the last      *)
(* event (DoneLast), comes only after the client's end, the idle time, the *)
(* server's stop or an engine failure (DoneAfterEnd) and reports the       *)
(* finals the client                                                       *)
(* received, which are all the segments that had speech unless the engine  *)
(* failed (DoneCounts); every session ends and its engine thread returns,  *)
(* whatever the client does (Termination, under weak fairness).            *)
(***************************************************************************)
EXTENDS Naturals, Sequences, TLC

CONSTANTS N,          \* messages of audio the client may send
          MAXPK,      \* packets one message holds at most
          CAP,        \* commands the queue to the engine thread holds
          FAIL,       \* TRUE: creating the engine's session may fail
          IDLE,       \* FALSE: no idle timer
          UNBOUNDED,  \* TRUE: the command queue is not bounded
          BUG         \* TRUE: `done` without waiting for the engine thread

ASSUME /\ N \in Nat /\ MAXPK \in Nat \ {0} /\ CAP \in Nat \ {0}
       /\ FAIL \in BOOLEAN /\ IDLE \in BOOLEAN /\ UNBOUNDED \in BOOLEAN /\ BUG \in BOOLEAN

(*--algorithm session_cache
variables
  net = <<>>,          \* client -> server, in order: "audio", "end", "close"
  clientGone = FALSE,  \* the client closed the socket: a send to it fails
  cmdq = <<>>,         \* WebSocket task -> engine thread
  evq = <<>>,          \* engine thread -> WebSocket task
  wsDone = FALSE,      \* the task returned: its ends of both channels are dropped
  engDone = FALSE,     \* the engine thread returned
  sent = <<>>,         \* the events the client received, in order
  emits = 0,           \* Cut / End commands of a segment with speech
  endSeen = FALSE,     \* the task read the client's end (or its leaving)
  idled = FALSE,       \* the idle timer ended the session
  stopping = FALSE,    \* the server was asked to stop
  stopped = FALSE,     \* ... and that ended the session
  failed = FALSE;      \* the engine could not create a session

define
  HasSeg(e) == e.t \in {"partial", "final"}
  NFinals == Len(SelectSeq(sent, LAMBDA e : e.t = "final"))
  Bounded == Len(cmdq) <= CAP
  \* segment order, and nothing of a segment after its final
  Order == \A i, j \in DOMAIN sent :
             (i < j /\ HasSeg(sent[i]) /\ HasSeg(sent[j])) =>
               /\ sent[i].seg <= sent[j].seg
               /\ (sent[i].t = "final" => sent[i].seg < sent[j].seg)
  DoneLast == \A i \in DOMAIN sent : sent[i].t = "done" => i = Len(sent)
  DoneAfterEnd == \A i \in DOMAIN sent : sent[i].t = "done" => (endSeen \/ idled \/ stopped \/ failed)
  DoneCounts == \A i \in DOMAIN sent : sent[i].t = "done" =>
                  /\ sent[i].n = NFinals
                  /\ (~failed => NFinals = emits)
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
variables ended = FALSE, speech = FALSE, finals = 0, msg = "", ev = [t |-> "none"],
          outbox = <<>>, pk = 0;
begin
w_select:
  either
    \* socket.recv(), if reading (the session has not ended and nothing waits in the outbox)
    await ~ended /\ outbox = <<>> /\ net /= <<>>;
    msg := Head(net);
    net := Tail(net);
    if msg = "audio" then
      with n \in 1..MAXPK do
        pk := n;
      end with;
      goto w_packet;
    else
      \* the end message, or Close / None / an error: the same two lines
      ended := TRUE;
      endSeen := TRUE;
      outbox := <<[t |-> "end", emit |-> speech]>>;
      emits := emits + (IF speech THEN 1 ELSE 0);
      goto w_select;
    end if;
  or
    \* cmd_tx.reserve(), if a command waits: room in the queue, or the engine thread is gone
    await outbox /= <<>> /\ (Len(cmdq) < CAP \/ UNBOUNDED \/ engDone);
    if engDone then
      \* nothing more goes to it; what it said is forwarded and the session ends
      ended := TRUE;
      outbox := <<>>;
    else
      cmdq := Append(cmdq, Head(outbox));
      outbox := Tail(outbox);
    end if;
    goto w_select;
  or
    \* ev_rx.recv(): an event of the engine thread
    await evq /= <<>>;
    ev := Head(evq);
    evq := Tail(evq);
    goto w_forward;
  or
    \* ev_rx.recv(): None - the engine thread returned and nothing is left
    await evq = <<>> /\ engDone;
    goto w_done;
  or
    \* the idle timer, while the socket is read and has nothing: as if the client had said end
    await IDLE /\ ~ended /\ outbox = <<>> /\ net = <<>>;
    ended := TRUE;
    idled := TRUE;
    outbox := <<[t |-> "end", emit |-> speech]>>;
    emits := emits + (IF speech THEN 1 ELSE 0);
    goto w_select;
  or
    \* the server is stopping: the same, after the packets that still wait in the outbox
    await stopping /\ ~ended;
    ended := TRUE;
    stopped := TRUE;
    outbox := Append(outbox, [t |-> "end", emit |-> speech]);
    emits := emits + (IF speech THEN 1 ELSE 0);
    goto w_select;
  or
    await BUG /\ ended /\ evq = <<>>;   \* wrong: `done` without the engine thread
    goto w_done;
  end either;
w_packet:
  \* one packet of the message into the outbox, and seg.advance() over it
  either
    outbox := Append(outbox, [t |-> "audio"]);
  or
    speech := TRUE;
    outbox := Append(outbox, [t |-> "audio"]);
  or
    \* the segment (it has speech, from before or from this packet) ends here
    speech := FALSE;
    outbox := outbox \o <<[t |-> "audio"], [t |-> "cut", emit |-> TRUE]>>;
    emits := emits + 1;
  end either;
  pk := pk - 1;
  if pk > 0 then
    goto w_packet;
  else
    goto w_select;
  end if;
w_forward:
  if ev.t = "final" then
    finals := finals + 1;
  end if;
  if clientGone then
    goto w_exit;                      \* socket.send failed: break
  else
    sent := Append(sent, ev);
    goto w_select;
  end if;
w_done:
  if ~clientGone then
    sent := Append(sent, [t |-> "done", n |-> finals]);
  end if;
w_exit:
  wsDone := TRUE;
end process;

fair process engine = "engine"
variables seg = 0, cmd = [t |-> "none"];
begin
e_start:
  \* StreamSession::with_polish
  if FAIL then
    either
      skip;
    or
      failed := TRUE;
      evq := Append(evq, [t |-> "error"]);
      goto e_exit;
    end either;
  end if;
e_recv:
  \* rx.blocking_recv(): a command, or the end of the loop when the task is gone and nothing is left
  either
    await cmdq /= <<>>;
    cmd := Head(cmdq);
    cmdq := Tail(cmdq);
  or
    await cmdq = <<>> /\ wsDone;
    goto e_exit;
  end either;
e_run:
  if cmd.t = "audio" then
    \* ses.push: new tokens, or none
    either
      skip;
    or
      evq := Append(evq, [t |-> "partial", seg |-> seg]);
    end either;
    goto e_recv;
  else
    if cmd.emit then
      evq := Append(evq, [t |-> "final", seg |-> seg]);
    end if;
    seg := seg + 1;
    if cmd.t = "end" then
      goto e_exit;
    end if;
  end if;
e_renew:
  \* the next segment's session
  if FAIL then
    either
      goto e_recv;
    or
      failed := TRUE;
      evq := Append(evq, [t |-> "error"]);
    end either;
  else
    goto e_recv;
  end if;
e_exit:
  engDone := TRUE;
end process;
end algorithm; *)
\* BEGIN TRANSLATION (chksum(pcal) = "b1ffda4c" /\ chksum(tla) = "6e4f527")
VARIABLES net, clientGone, cmdq, evq, wsDone, engDone, sent, emits, endSeen, 
          idled, stopping, stopped, failed, pc

(* define statement *)
HasSeg(e) == e.t \in {"partial", "final"}
NFinals == Len(SelectSeq(sent, LAMBDA e : e.t = "final"))
Bounded == Len(cmdq) <= CAP

Order == \A i, j \in DOMAIN sent :
           (i < j /\ HasSeg(sent[i]) /\ HasSeg(sent[j])) =>
             /\ sent[i].seg <= sent[j].seg
             /\ (sent[i].t = "final" => sent[i].seg < sent[j].seg)
DoneLast == \A i \in DOMAIN sent : sent[i].t = "done" => i = Len(sent)
DoneAfterEnd == \A i \in DOMAIN sent : sent[i].t = "done" => (endSeen \/ idled \/ stopped \/ failed)
DoneCounts == \A i \in DOMAIN sent : sent[i].t = "done" =>
                /\ sent[i].n = NFinals
                /\ (~failed => NFinals = emits)

VARIABLES left, ended, speech, finals, msg, ev, outbox, pk, seg, cmd

vars == << net, clientGone, cmdq, evq, wsDone, engDone, sent, emits, endSeen, 
           idled, stopping, stopped, failed, pc, left, ended, speech, finals, 
           msg, ev, outbox, pk, seg, cmd >>

ProcSet == {"client"} \cup {"signal"} \cup {"ws"} \cup {"engine"}

Init == (* Global variables *)
        /\ net = <<>>
        /\ clientGone = FALSE
        /\ cmdq = <<>>
        /\ evq = <<>>
        /\ wsDone = FALSE
        /\ engDone = FALSE
        /\ sent = <<>>
        /\ emits = 0
        /\ endSeen = FALSE
        /\ idled = FALSE
        /\ stopping = FALSE
        /\ stopped = FALSE
        /\ failed = FALSE
        (* Process client *)
        /\ left = N
        (* Process ws *)
        /\ ended = FALSE
        /\ speech = FALSE
        /\ finals = 0
        /\ msg = ""
        /\ ev = [t |-> "none"]
        /\ outbox = <<>>
        /\ pk = 0
        (* Process engine *)
        /\ seg = 0
        /\ cmd = [t |-> "none"]
        /\ pc = [self \in ProcSet |-> CASE self = "client" -> "c_send"
                                        [] self = "signal" -> "g_stop"
                                        [] self = "ws" -> "w_select"
                                        [] self = "engine" -> "e_start"]

c_send == /\ pc["client"] = "c_send"
          /\ IF left > 0
                THEN /\ \/ /\ net' = Append(net, "audio")
                           /\ left' = left - 1
                        \/ /\ left' = 0
                           /\ net' = net
                     /\ pc' = [pc EXCEPT !["client"] = "c_send"]
                ELSE /\ pc' = [pc EXCEPT !["client"] = "c_end"]
                     /\ UNCHANGED << net, left >>
          /\ UNCHANGED << clientGone, cmdq, evq, wsDone, engDone, sent, emits, 
                          endSeen, idled, stopping, stopped, failed, ended, 
                          speech, finals, msg, ev, outbox, pk, seg, cmd >>

c_end == /\ pc["client"] = "c_end"
         /\ \/ /\ net' = Append(net, "end")
               /\ UNCHANGED clientGone
            \/ /\ net' = Append(net, "close")
               /\ clientGone' = TRUE
            \/ /\ TRUE
               /\ UNCHANGED <<net, clientGone>>
         /\ pc' = [pc EXCEPT !["client"] = "c_leave"]
         /\ UNCHANGED << cmdq, evq, wsDone, engDone, sent, emits, endSeen, 
                         idled, stopping, stopped, failed, left, ended, speech, 
                         finals, msg, ev, outbox, pk, seg, cmd >>

c_leave == /\ pc["client"] = "c_leave"
           /\ \/ /\ TRUE
                 /\ UNCHANGED <<net, clientGone>>
              \/ /\ ~clientGone
                 /\ net' = Append(net, "close")
                 /\ clientGone' = TRUE
           /\ pc' = [pc EXCEPT !["client"] = "Done"]
           /\ UNCHANGED << cmdq, evq, wsDone, engDone, sent, emits, endSeen, 
                           idled, stopping, stopped, failed, left, ended, 
                           speech, finals, msg, ev, outbox, pk, seg, cmd >>

client == c_send \/ c_end \/ c_leave

g_stop == /\ pc["signal"] = "g_stop"
          /\ \/ /\ TRUE
                /\ UNCHANGED stopping
             \/ /\ stopping' = TRUE
          /\ pc' = [pc EXCEPT !["signal"] = "Done"]
          /\ UNCHANGED << net, clientGone, cmdq, evq, wsDone, engDone, sent, 
                          emits, endSeen, idled, stopped, failed, left, ended, 
                          speech, finals, msg, ev, outbox, pk, seg, cmd >>

signal == g_stop

w_select == /\ pc["ws"] = "w_select"
            /\ \/ /\ ~ended /\ outbox = <<>> /\ net /= <<>>
                  /\ msg' = Head(net)
                  /\ net' = Tail(net)
                  /\ IF msg' = "audio"
                        THEN /\ \E n \in 1..MAXPK:
                                  pk' = n
                             /\ pc' = [pc EXCEPT !["ws"] = "w_packet"]
                             /\ UNCHANGED << emits, endSeen, ended, outbox >>
                        ELSE /\ ended' = TRUE
                             /\ endSeen' = TRUE
                             /\ outbox' = <<[t |-> "end", emit |-> speech]>>
                             /\ emits' = emits + (IF speech THEN 1 ELSE 0)
                             /\ pc' = [pc EXCEPT !["ws"] = "w_select"]
                             /\ pk' = pk
                  /\ UNCHANGED <<cmdq, evq, idled, stopped, ev>>
               \/ /\ outbox /= <<>> /\ (Len(cmdq) < CAP \/ UNBOUNDED \/ engDone)
                  /\ IF engDone
                        THEN /\ ended' = TRUE
                             /\ outbox' = <<>>
                             /\ cmdq' = cmdq
                        ELSE /\ cmdq' = Append(cmdq, Head(outbox))
                             /\ outbox' = Tail(outbox)
                             /\ ended' = ended
                  /\ pc' = [pc EXCEPT !["ws"] = "w_select"]
                  /\ UNCHANGED <<net, evq, emits, endSeen, idled, stopped, msg, ev, pk>>
               \/ /\ evq /= <<>>
                  /\ ev' = Head(evq)
                  /\ evq' = Tail(evq)
                  /\ pc' = [pc EXCEPT !["ws"] = "w_forward"]
                  /\ UNCHANGED <<net, cmdq, emits, endSeen, idled, stopped, ended, msg, outbox, pk>>
               \/ /\ evq = <<>> /\ engDone
                  /\ pc' = [pc EXCEPT !["ws"] = "w_done"]
                  /\ UNCHANGED <<net, cmdq, evq, emits, endSeen, idled, stopped, ended, msg, ev, outbox, pk>>
               \/ /\ IDLE /\ ~ended /\ outbox = <<>> /\ net = <<>>
                  /\ ended' = TRUE
                  /\ idled' = TRUE
                  /\ outbox' = <<[t |-> "end", emit |-> speech]>>
                  /\ emits' = emits + (IF speech THEN 1 ELSE 0)
                  /\ pc' = [pc EXCEPT !["ws"] = "w_select"]
                  /\ UNCHANGED <<net, cmdq, evq, endSeen, stopped, msg, ev, pk>>
               \/ /\ stopping /\ ~ended
                  /\ ended' = TRUE
                  /\ stopped' = TRUE
                  /\ outbox' = Append(outbox, [t |-> "end", emit |-> speech])
                  /\ emits' = emits + (IF speech THEN 1 ELSE 0)
                  /\ pc' = [pc EXCEPT !["ws"] = "w_select"]
                  /\ UNCHANGED <<net, cmdq, evq, endSeen, idled, msg, ev, pk>>
               \/ /\ BUG /\ ended /\ evq = <<>>
                  /\ pc' = [pc EXCEPT !["ws"] = "w_done"]
                  /\ UNCHANGED <<net, cmdq, evq, emits, endSeen, idled, stopped, ended, msg, ev, outbox, pk>>
            /\ UNCHANGED << clientGone, wsDone, engDone, sent, stopping, 
                            failed, left, speech, finals, seg, cmd >>

w_packet == /\ pc["ws"] = "w_packet"
            /\ \/ /\ outbox' = Append(outbox, [t |-> "audio"])
                  /\ UNCHANGED <<emits, speech>>
               \/ /\ speech' = TRUE
                  /\ outbox' = Append(outbox, [t |-> "audio"])
                  /\ emits' = emits
               \/ /\ speech' = FALSE
                  /\ outbox' = outbox \o <<[t |-> "audio"], [t |-> "cut", emit |-> TRUE]>>
                  /\ emits' = emits + 1
            /\ pk' = pk - 1
            /\ IF pk' > 0
                  THEN /\ pc' = [pc EXCEPT !["ws"] = "w_packet"]
                  ELSE /\ pc' = [pc EXCEPT !["ws"] = "w_select"]
            /\ UNCHANGED << net, clientGone, cmdq, evq, wsDone, engDone, sent, 
                            endSeen, idled, stopping, stopped, failed, left, 
                            ended, finals, msg, ev, seg, cmd >>

w_forward == /\ pc["ws"] = "w_forward"
             /\ IF ev.t = "final"
                   THEN /\ finals' = finals + 1
                   ELSE /\ TRUE
                        /\ UNCHANGED finals
             /\ IF clientGone
                   THEN /\ pc' = [pc EXCEPT !["ws"] = "w_exit"]
                        /\ sent' = sent
                   ELSE /\ sent' = Append(sent, ev)
                        /\ pc' = [pc EXCEPT !["ws"] = "w_select"]
             /\ UNCHANGED << net, clientGone, cmdq, evq, wsDone, engDone, 
                             emits, endSeen, idled, stopping, stopped, failed, 
                             left, ended, speech, msg, ev, outbox, pk, seg, 
                             cmd >>

w_done == /\ pc["ws"] = "w_done"
          /\ IF ~clientGone
                THEN /\ sent' = Append(sent, [t |-> "done", n |-> finals])
                ELSE /\ TRUE
                     /\ sent' = sent
          /\ pc' = [pc EXCEPT !["ws"] = "w_exit"]
          /\ UNCHANGED << net, clientGone, cmdq, evq, wsDone, engDone, emits, 
                          endSeen, idled, stopping, stopped, failed, left, 
                          ended, speech, finals, msg, ev, outbox, pk, seg, cmd >>

w_exit == /\ pc["ws"] = "w_exit"
          /\ wsDone' = TRUE
          /\ pc' = [pc EXCEPT !["ws"] = "Done"]
          /\ UNCHANGED << net, clientGone, cmdq, evq, engDone, sent, emits, 
                          endSeen, idled, stopping, stopped, failed, left, 
                          ended, speech, finals, msg, ev, outbox, pk, seg, cmd >>

ws == w_select \/ w_packet \/ w_forward \/ w_done \/ w_exit

e_start == /\ pc["engine"] = "e_start"
           /\ IF FAIL
                 THEN /\ \/ /\ TRUE
                            /\ pc' = [pc EXCEPT !["engine"] = "e_recv"]
                            /\ UNCHANGED <<evq, failed>>
                         \/ /\ failed' = TRUE
                            /\ evq' = Append(evq, [t |-> "error"])
                            /\ pc' = [pc EXCEPT !["engine"] = "e_exit"]
                 ELSE /\ pc' = [pc EXCEPT !["engine"] = "e_recv"]
                      /\ UNCHANGED << evq, failed >>
           /\ UNCHANGED << net, clientGone, cmdq, wsDone, engDone, sent, emits, 
                           endSeen, idled, stopping, stopped, left, ended, 
                           speech, finals, msg, ev, outbox, pk, seg, cmd >>

e_recv == /\ pc["engine"] = "e_recv"
          /\ \/ /\ cmdq /= <<>>
                /\ cmd' = Head(cmdq)
                /\ cmdq' = Tail(cmdq)
                /\ pc' = [pc EXCEPT !["engine"] = "e_run"]
             \/ /\ cmdq = <<>> /\ wsDone
                /\ pc' = [pc EXCEPT !["engine"] = "e_exit"]
                /\ UNCHANGED <<cmdq, cmd>>
          /\ UNCHANGED << net, clientGone, evq, wsDone, engDone, sent, emits, 
                          endSeen, idled, stopping, stopped, failed, left, 
                          ended, speech, finals, msg, ev, outbox, pk, seg >>

e_run == /\ pc["engine"] = "e_run"
         /\ IF cmd.t = "audio"
               THEN /\ \/ /\ TRUE
                          /\ evq' = evq
                       \/ /\ evq' = Append(evq, [t |-> "partial", seg |-> seg])
                    /\ pc' = [pc EXCEPT !["engine"] = "e_recv"]
                    /\ seg' = seg
               ELSE /\ IF cmd.emit
                          THEN /\ evq' = Append(evq, [t |-> "final", seg |-> seg])
                          ELSE /\ TRUE
                               /\ evq' = evq
                    /\ seg' = seg + 1
                    /\ IF cmd.t = "end"
                          THEN /\ pc' = [pc EXCEPT !["engine"] = "e_exit"]
                          ELSE /\ pc' = [pc EXCEPT !["engine"] = "e_renew"]
         /\ UNCHANGED << net, clientGone, cmdq, wsDone, engDone, sent, emits, 
                         endSeen, idled, stopping, stopped, failed, left, 
                         ended, speech, finals, msg, ev, outbox, pk, cmd >>

e_renew == /\ pc["engine"] = "e_renew"
           /\ IF FAIL
                 THEN /\ \/ /\ pc' = [pc EXCEPT !["engine"] = "e_recv"]
                            /\ UNCHANGED <<evq, failed>>
                         \/ /\ failed' = TRUE
                            /\ evq' = Append(evq, [t |-> "error"])
                            /\ pc' = [pc EXCEPT !["engine"] = "e_exit"]
                 ELSE /\ pc' = [pc EXCEPT !["engine"] = "e_recv"]
                      /\ UNCHANGED << evq, failed >>
           /\ UNCHANGED << net, clientGone, cmdq, wsDone, engDone, sent, emits, 
                           endSeen, idled, stopping, stopped, left, ended, 
                           speech, finals, msg, ev, outbox, pk, seg, cmd >>

e_exit == /\ pc["engine"] = "e_exit"
          /\ engDone' = TRUE
          /\ pc' = [pc EXCEPT !["engine"] = "Done"]
          /\ UNCHANGED << net, clientGone, cmdq, evq, wsDone, sent, emits, 
                          endSeen, idled, stopping, stopped, failed, left, 
                          ended, speech, finals, msg, ev, outbox, pk, seg, cmd >>

engine == e_start \/ e_recv \/ e_run \/ e_renew \/ e_exit

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == client \/ signal \/ ws \/ engine
           \/ Terminating

Spec == /\ Init /\ [][Next]_vars
        /\ WF_vars(client)
        /\ WF_vars(signal)
        /\ WF_vars(ws)
        /\ WF_vars(engine)

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION 
=============================================================================
