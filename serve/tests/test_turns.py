"""The turn scheduler: who goes next and when the running request gives way (no engine)."""
import threading
import time
import unittest
from unittest import mock

from serve.engine import turns as T
from serve.engine.turns import DECISION, LONG, SHORT, Job, Seen, Turns


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class TurnsTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        p = mock.patch.object(T.time, "monotonic", self.clock)
        p.start()
        self.addCleanup(p.stop)
        self.t = Turns()

    def queue(self, rank, waited=0.0):
        job = Job(rank)
        job.at = self.clock.now - waited
        self.t.queue.append(job)
        return job

    def run_(self, rank, ran=0.0, decoding=False, aged=False):
        job = Job(rank)
        job.t0, job.decoding, job.aged = self.clock.now - ran, decoding, aged
        self.t.running = job
        return job

    def test_order(self):
        long, short, dec = self.queue(LONG), self.queue(SHORT), self.queue(DECISION)
        self.assertIs(self.t._best(self.clock.now), dec)
        self.t.queue.remove(dec)
        self.assertIs(self.t._best(self.clock.now), short)
        long.at -= T.AGE_S
        self.assertIs(self.t._best(self.clock.now), long)       # waited too long: first

    def test_alone_never_yields(self):
        self.assertFalse(self.t.should_yield(self.run_(LONG, 1e4)))

    def test_short_interrupts_after_the_minimum(self):
        self.queue(SHORT)
        self.assertFalse(self.t.should_yield(self.run_(LONG, T.MIN_SLICE_S - 1)))
        self.assertTrue(self.t.should_yield(self.run_(LONG, T.MIN_SLICE_S)))

    def test_decision_interrupts_sooner(self):
        self.queue(DECISION)
        self.assertTrue(self.t.should_yield(self.run_(LONG, T.DECISION_SLICE_S)))
        self.assertTrue(self.t.should_yield(self.run_(LONG, T.DECISION_SLICE_S, aged=True)))

    def test_same_class_takes_turns_by_quantum(self):
        self.queue(LONG)
        self.assertFalse(self.t.should_yield(self.run_(LONG, T.QUANTUM_DECODE_S - 1, decoding=True)))
        self.assertTrue(self.t.should_yield(self.run_(LONG, T.QUANTUM_DECODE_S, decoding=True)))
        self.assertFalse(self.t.should_yield(self.run_(LONG, T.QUANTUM_READ_S - 1)))
        self.assertTrue(self.t.should_yield(self.run_(LONG, T.QUANTUM_READ_S)))

    def test_aged_turn_is_protected_from_shorts(self):
        self.queue(SHORT)
        self.assertFalse(self.t.should_yield(self.run_(LONG, T.QUANTUM_READ_S - 1, aged=True)))
        self.assertTrue(self.t.should_yield(self.run_(LONG, T.QUANTUM_READ_S, aged=True)))

    def test_waiting_long_ends_a_short_stream(self):
        self.queue(LONG, waited=T.AGE_S)
        self.assertTrue(self.t.should_yield(self.run_(SHORT, T.MIN_SLICE_S)))

    def test_a_turn_that_gave_way_is_long(self):
        job = self.run_(SHORT, T.QUANTUM_DECODE_S)
        self.t.done(job, gave_way=True)
        self.assertEqual(job.rank, LONG)
        self.assertIsNone(self.t.running)

    def test_seen(self):
        s = Seen()
        a = list(range(10000))
        self.assertEqual(s.fresh(a), 10000)
        s.add(a)
        self.assertLess(s.fresh(a + [1] * 100), 2048)
        self.assertEqual(s.fresh([7] + a), 10001)


class WaitTest(unittest.TestCase):
    def test_cancel_and_handover(self):
        t = Turns()
        a, b = Job(LONG), Job(LONG)
        for w in t.wait(a, threading.Event()):
            pass
        self.assertIs(t.running, a)
        stop, got = threading.Event(), []

        def wait():
            g = t.wait(b, stop)
            try:
                while True:
                    next(g)
            except StopIteration as e:
                got.append(e.value)
        th = threading.Thread(target=wait)
        th.start()
        time.sleep(0.1)
        stop.set()
        th.join(5)
        self.assertEqual((got, t.queue), ([False], []))
        t.done(a)
        self.assertIsNone(t.running)


if __name__ == "__main__":
    unittest.main()