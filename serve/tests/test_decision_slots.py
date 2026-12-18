"""The decisions' batch slots (POST /v1/systemone): BASALT_SYSTEMONE_RESERVE_SLOT keeps some free of chats."""
import threading
import time
import unittest
from unittest import mock

from serve.engine.process import LABELS_KEY, LABELS_OUT_KEY
from serve.tests import test_parallel


class ReservedDecisionSlot(test_parallel.PickSlot):
    """BASALT_SYSTEMONE_RESERVE_SLOT: chats leave that many slots free; a decision (labels) may take them."""

    def test_chats_leave_the_reserved_slot_free(self):
        e = self.engine(3)
        e.reserve = 1
        self.hold(e, [[], [], []])
        self.assertEqual(self.pick(e, [7, 8]), 0)
        e.slot_busy = [True, True, False]
        self.assertIsNone(self.pick(e, [7, 8]))                     # the last free slot is the decisions'
        self.assertEqual(e.pick_slot([0, 0, 0], 2, decision=True), 2)
        e.slot_busy = [True, True, True]
        self.assertIsNone(e.pick_slot([0, 0, 0], 2, decision=True))

    def test_slot_0_is_the_decisions_on_a_solo_session_engine(self):
        e = self.engine(3)
        e.reserve = 1
        e.info = {"slot0_solo": 1}
        self.hold(e, [[], [], []])
        self.assertEqual(self.pick(e, [7, 8]), 1)                    # chats read where a long read can give way
        self.assertEqual(e.pick_slot([0, 0, 0], 2, decision=True), 0)
        e.slot_busy = [False, True, True]
        self.assertIsNone(self.pick(e, [7, 8]))                     # slot 0 alone is the reserve
        e.slot_busy = [True, False, False]
        self.assertIsNone(e.pick_slot([0, 0, 0], 2, decision=True))  # slots past 0 print no label logits: it waits
        e.reserve = 0
        self.assertIsNone(e.pick_slot([0, 0, 0], 2, decision=True))  # with no reserve as well
        e.slot_busy = [False, False, False]
        self.assertEqual(e.pick_slot([0, 0, 0], 2, decision=True), 0)

    def test_a_waiting_decision_is_shorter_and_a_chat_needs_a_free_unreserved_slot(self):
        e = self.engine(3)
        e.reserve = 1
        e.slot_busy = [True, True, False]
        e.wait_lens = [[100]]
        self.assertFalse(e._shorter_waiting(5000))                  # a short chat: only the reserved slot is free
        self.assertFalse(e._decision_waiting())
        e.wait_lens = [[100], [0]]
        self.assertTrue(e._shorter_waiting(5000))                   # a decision may run there
        self.assertTrue(e._decision_waiting())
        e.slot_busy = [True, False, False]
        e.wait_lens = [[100]]
        self.assertTrue(e._shorter_waiting(5000))


class DecisionService(test_parallel.ParallelCase):
    def test_a_decision_runs_beside_chats_in_the_reserved_slot(self):
        with mock.patch.dict("os.environ", {"BASALT_SYSTEMONE_RESERVE_SLOT": "1"}):
            self.start(3, continuous=True, multi=1)
        self.assertEqual(self.engine.reserve, 1)
        cancel = threading.Event()
        chats = [threading.Thread(target=lambda t=t: list(self.engine.generate(list(t), 200, {}, cancel)))
                 for t in (b"chat one LONGREPLY", b"chat two LONGREPLY", b"chat three LONGREPLY")]
        chats[0].start()
        chats[1].start()
        deadline = time.time() + 5
        while sum(self.engine.slot_busy) < 2 and time.time() < deadline:
            time.sleep(0.01)
        self.assertEqual(sum(self.engine.slot_busy), 2)
        chats[2].start()                                # waits: the free slot is the decisions'
        time.sleep(0.1)
        self.assertEqual(sum(self.engine.slot_busy), 2)
        holder = {}
        t0 = time.time()
        got = [t for t in self.engine.generate(list(b"decide this"), 1, {LABELS_KEY: [65, 66], LABELS_OUT_KEY: holder}, cancel)
               if t is not None]
        self.assertEqual(len(got), 1)
        self.assertLess(time.time() - t0, 1.0)          # not behind the chats
        self.assertEqual(holder["labels"]["logits"], {65: 0.0, 66: -0.5})
        self.assertEqual(holder["labels"]["top"], 65)
        for c in chats:
            c.join(timeout=20)
        self.assertFalse(any(c.is_alive() for c in chats))


if __name__ == "__main__":
    unittest.main()
