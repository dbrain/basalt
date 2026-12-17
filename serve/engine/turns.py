"""Turns: many requests share the engine's one session, one running at a time.

With `--turns` a request does not own the engine until it ends. A read or a reply gives way (the engine's YIELD, which
keeps what was read and written) when another request should go first, and goes on later from where it stopped. Who
goes next: decisions, then short requests (few tokens the engine does not hold yet), then long ones, each in order of
arrival; a request that has waited AGE_S goes first whatever its class.
"""
from __future__ import annotations

import collections
import threading
import time
import zlib

from serve.prompt import PromptText

DECISION, SHORT, LONG = 0, 1, 2

SHORT_FRESH = 8192          # a request with at most this many tokens to read is short
AGE_S = 30.0                # a waiting request goes first after this long
QUANTUM_READ_S = 60.0       # one turn of a prompt read while others wait
QUANTUM_DECODE_S = 20.0     # one turn of a reply while others wait
MIN_SLICE_S = 5.0           # a turn's length before a shorter request may interrupt it
DECISION_SLICE_S = 1.0      # ... before a decision may
CHUNK_CHARS = 4096          # the step of the prefix estimate, in characters or (for ids) a quarter of it
SEEN_MAX = 65536            # prefix steps remembered
CHARS_PER_TOKEN = 3.0


class Seen:
    """Which prompt starts this server has run lately: an estimate of how much of a prompt the engine must still read.
    The engine's own matching decides what is reused; this only picks the request's class."""

    def __init__(self):
        self.steps: collections.OrderedDict[int, None] = collections.OrderedDict()
        self.mu = threading.Lock()

    @staticmethod
    def _keys(prompt):
        if isinstance(prompt, PromptText):
            data, step = prompt.text.encode("utf-8"), CHUNK_CHARS
        else:
            data, step = b"".join(int(t).to_bytes(4, "little") for t in prompt), CHUNK_CHARS
        h = 0
        for a in range(0, len(data), step):
            h = zlib.crc32(data[a:a + step], h) ^ (a << 32)
            yield h

    def fresh(self, prompt) -> int:
        """Tokens of `prompt` past the longest start seen (an estimate)."""
        n = len(prompt.text) if isinstance(prompt, PromptText) else len(prompt)
        per = CHUNK_CHARS if isinstance(prompt, PromptText) else CHUNK_CHARS // 4
        known = 0
        with self.mu:
            for i, k in enumerate(self._keys(prompt)):
                if k not in self.steps:
                    break
                self.steps.move_to_end(k)
                known = i + 1
        rest = max(0, n - known * per)
        return int(rest / CHARS_PER_TOKEN) if isinstance(prompt, PromptText) else rest

    def add(self, prompt) -> None:
        with self.mu:
            for k in self._keys(prompt):
                self.steps[k] = None
                self.steps.move_to_end(k)
            while len(self.steps) > SEEN_MAX:
                self.steps.popitem(last=False)


class Job:
    def __init__(self, rank: int):
        self.rank = rank
        self.at = time.monotonic()      # queued since
        self.t0 = 0.0                   # its turn began
        self.aged = False               # this turn came by age: only a quantum or a decision ends it
        self.decoding = False


class Turns:
    def __init__(self):
        self.cv = threading.Condition()
        self.queue: list[Job] = []
        self.running: Job | None = None
        self.seen = Seen()
        self.switches = 0               # turns that ended with the request unfinished

    def _best(self, now: float) -> Job | None:
        old = [j for j in self.queue if now - j.at >= AGE_S]
        if old:
            return min(old, key=lambda j: j.at)
        return min(self.queue, key=lambda j: (j.rank, j.at)) if self.queue else None

    def wait(self, job: Job, cancel, alive=lambda: True):
        """Wait for a turn, yielding None about every 10 s; True once `job` runs, False when cancelled."""
        with self.cv:
            job.at, job.aged = time.monotonic(), False
            self.queue.append(job)
            self.cv.notify_all()
        beat, got = time.monotonic(), False
        try:
            while True:
                with self.cv:
                    now = time.monotonic()
                    if self.running is None and self._best(now) is job:
                        self.queue.remove(job)
                        self.running, got = job, True
                        job.t0, job.aged, job.decoding = now, now - job.at >= AGE_S, False
                        return True
                    if cancel.is_set() or not alive():
                        return False
                    self.cv.wait(timeout=0.25)
                if time.monotonic() - beat >= 10.0:
                    beat = time.monotonic()
                    yield None
        finally:
            if not got:
                with self.cv:
                    if job in self.queue:
                        self.queue.remove(job)
                    self.cv.notify_all()

    def done(self, job: Job, gave_way: bool = False) -> None:
        with self.cv:
            if self.running is job:
                self.running = None
            if gave_way:
                self.switches += 1
                job.rank = max(job.rank, LONG if time.monotonic() - job.t0 >= MIN_SLICE_S else job.rank)
            self.cv.notify_all()

    def should_yield(self, job: Job) -> bool:
        """Whether the running `job` should give way now."""
        with self.cv:
            if not self.queue:
                return False
            now = time.monotonic()
            ran = now - job.t0
            over = ran >= (QUANTUM_DECODE_S if job.decoding else QUANTUM_READ_S)
            for w in self.queue:
                if w.rank == DECISION and job.rank > DECISION and ran >= DECISION_SLICE_S:
                    return True
                if over and w.rank <= job.rank:
                    return True
                if job.aged:
                    continue
                if w.rank < job.rank and ran >= MIN_SLICE_S:
                    return True
                if now - w.at >= AGE_S and ran >= MIN_SLICE_S:
                    return True
            return over and any(now - w.at >= AGE_S for w in self.queue)

    def depth(self) -> int:
        with self.cv:
            return len(self.queue)