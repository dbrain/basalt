"""Turns (--turns, BASALT_TURNS=1): many requests share the engine's one session and give way to each other."""
from __future__ import annotations

import math
import threading
import time

from serve.engine.errors import EngineDied
from serve.engine.process_lines import LABELS_KEY, LABELS_OUT_KEY, capture_of
from serve.engine.turns import DECISION, LONG, SHORT, SHORT_FRESH, Job
from serve.prompt import PromptText


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


class EngineTurns:
    """ProcessEngine's turns over the one session (engine/turns.py)."""

    HELD_MAX = 48           # a prompt this many holds old is held again before its run: the engine keeps a bounded number

    def _hold_turn(self, ids, embeddings, held: dict) -> int:
        """Hold the prompt on this engine process for a turn (`held`: its handle, engine generation and hold count);
        its token count."""
        with self.slot_cv:
            self.hold_seq = self.__dict__.get("hold_seq", 0) + 1
            seq = self.hold_seq
        gen = self.gen
        handle, n = self._hold_prompt(ids, embeddings)
        held.update(handle=handle, gen=gen, seq=seq)
        return n

    def _take_turn_now(self) -> bool:
        """An engine command outside a request (an image encode) takes a turn like a short request."""
        job = Job(SHORT)
        wait = self.turns.wait(job, threading.Event(), self.alive)
        try:
            while True:
                next(wait)
        except StopIteration as e:
            if not e.value:
                raise EngineDied("the engine is not running")
        self._encode_job = job
        self.ctl.acquire()
        return True

    def generate_turns(self, ids, max_new, sampling, cancel, embeddings=None, stop_soon=None, stamps=None):
        """--turns: one request runs at a time on the one session, and gives way (YIELD, DONE finish `yield`) when the
        scheduler says so; it goes on later from its prompt and the tokens it wrote, which the engine still holds."""
        turns = self.turns
        if not self.alive():
            raise EngineDied("the engine is unavailable; this request was not sent")
        self.progress = None
        self._reset_read()
        self._reset_windows()
        self.read_ms = 0.0
        sampling = dict(sampling or {})
        out: list[int] = []
        pending: list[int] = []
        first, last0, carry = [], self.last, [0, 0, 0]
        held: dict = {}
        n = self._hold_turn(ids, embeddings, held)
        clip = ""
        if isinstance(ids, PromptText):                 # counted: an over-long prompt is refused here, before the stream starts
            max_new = ids.settle(n, int(max_new), self.max_context)
            clip = " clip=1" if ids.clip else ""
            yield None
        fresh = turns.seen.fresh(ids)
        rank = DECISION if sampling.get(LABELS_KEY) or capture_of(sampling) else SHORT if fresh <= SHORT_FRESH else LONG
        job = Job(rank)
        seed, slices = sampling.get("seed"), 0
        running, gave_way, phase, born = False, False, "none", self.gen
        have_ctl = False
        try:
            while True:
                got = yield from turns.wait(job, cancel, self.alive)
                if not got:
                    if not cancel.is_set():
                        raise EngineDied("the engine stopped while this request waited; it was not sent")
                    return
                running, gave_way = True, False
                while not self.ctl.acquire(timeout=0.5):
                    if cancel.is_set():
                        return
                have_ctl, born = True, self.gen
                if not self.alive():
                    raise EngineDied("the engine stopped while this request waited; it was not sent")
                if held["gen"] != self.gen or self.hold_seq - held["seq"] >= self.HELD_MAX:
                    if held["gen"] == self.gen:
                        self._send(f"PFREE {held['handle']}")
                    self._hold_turn(ids, embeddings, held)
                if slices and _number(seed) and seed == int(seed):
                    sampling["seed"] = int(seed) + 7919 * slices       # a new random stream per slice
                keys = self.sampling_keys(sampling) + clip
                if out and " grammar=" in keys and " gprompt=" not in keys:
                    keys += f" gprompt={n}"
                left = int(max_new) - len(out)
                head = f"GENI {left}{keys} {embeddings}" if embeddings else f"GEN {left}{keys}"
                self._send(f"{head} #{held['handle']}" + ("+" + ",".join(str(int(t)) for t in out) if out else ""))
                if stamps is not None:                  # the engine reads the prompt from here on
                    stamps.setdefault("admitted", time.time())
                phase = "solo"
                self._ctl_mode, self._ctl_result, self._yielded, self._ctl_erred, self._ctl_labels = "solo", None, None, False, None
                self._ctl_hid = self._ctl_clef = None
                run0, asked = len(out), 0.0

                def tick():
                    nonlocal asked
                    now = time.monotonic()
                    job.decoding = len(out) > run0
                    if now - asked >= 1.0 and not (embeddings and not job.decoding) and turns.should_yield(job):
                        self._send("YIELD")                 # (asked again: one that comes before the run begins is lost)
                        asked = now
                for x in self._control(cancel, pending.append, stop_soon=stop_soon, prompt_len=n + len(out), tick=tick):
                    while pending:
                        t = pending.pop(0)
                        out.append(t)
                        job.decoding = True
                        yield t
                    if x is None:
                        yield None
                phase = "none"
                while pending:
                    t = pending.pop(0)
                    out.append(t)
                    yield t
                self._note_first_reused(first, last0)
                turns.seen.add(ids)
                finish = (self.last or {}).get("finish") if isinstance(self.last, dict) else None
                soft = stop_soon is not None and stop_soon.is_set()
                gave_way = (finish == "yield" and not cancel.is_set() and not soft and len(out) < int(max_new)
                            and not (out and out[-1] in self.eos_ids()))
                self._carry_run(carry, first, last0, not gave_way)
                if isinstance(self.last, dict):
                    self.last["labels"] = self._ctl_labels
                if isinstance(sampling.get(LABELS_OUT_KEY), dict):
                    sampling[LABELS_OUT_KEY].update(labels=self._ctl_labels, hid=self._ctl_hid, clef_logits=self._ctl_clef,
                                                    reused=(self.last or {}).get("reused") if isinstance(self.last, dict) else None)
                self.ctl.release()
                have_ctl = False
                turns.done(job, gave_way)
                running = False
                if not gave_way:
                    return
                slices += 1
        finally:
            try:                                            # the consumer left early or errored: engine and server in step
                if phase == "solo" and (self.gen != born or not self.alive() or self._ctl_erred):
                    phase = "none"
                if phase == "solo":
                    self._send("STOP")
                    self._drain_control("DONE", born=born)
                    self._carry_run(carry, first, last0, True)
            except EngineDied:
                pass
            finally:
                if have_ctl:
                    self.ctl.release()
                if running:
                    turns.done(job)
                if held and held["gen"] == self.gen and self.alive():
                    try:
                        self._send(f"PFREE {held['handle']}")
                    except EngineDied:
                        pass
