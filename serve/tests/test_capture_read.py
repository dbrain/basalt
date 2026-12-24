"""Capture reads (capture_adapter=1 hid=<path>): the request keys, the H line and the slot they take (no engine)."""
import types
import unittest

from serve.engine import process
from serve.engine.process_lines import PROTOCOL_LINES
from serve.engine.process import ProcessEngine


class CaptureReadTest(unittest.TestCase):
    def test_keys(self):
        self.assertEqual(process.capture_keys({process.HID_KEY: "/tmp/r.hid"}), " hid=/tmp/r.hid")
        self.assertEqual(process.capture_keys({process.HID_KEY: "/tmp/r.hid", process.CAPTURE_ADAPTER_KEY: True}),
                         " capture_adapter=1 hid=/tmp/r.hid")
        self.assertEqual(process.capture_keys({process.CAPTURE_ADAPTER_KEY: True}), "")   # the adapter alone is no capture
        self.assertIn(" capture_adapter=1 hid=/x", ProcessEngine.sampling_keys({process.HID_KEY: "/x", process.CAPTURE_ADAPTER_KEY: 1}))
        with self.assertRaises(ValueError):
            ProcessEngine.sampling_keys({process.HID_KEY: "/a b"})

    def test_capture_of(self):
        self.assertTrue(process.capture_of({process.HID_KEY: "/x"}))
        self.assertFalse(process.capture_of({process.CAPTURE_ADAPTER_KEY: True}))
        self.assertFalse(process.capture_of({}))
        self.assertFalse(process.capture_of(None))

    def test_h_line(self):
        self.assertEqual(process.hid_line("H 12 4096\n"), {"n": 12, "width": 4096})
        for bad in ("H", "H 1", "H x 2", "H 1 y"):
            self.assertIsNone(process.hid_line(bad), bad)
        self.assertTrue("H 1 2".startswith(PROTOCOL_LINES))

    def test_slot_zero_only(self):
        eng = types.SimpleNamespace(slot_order=[1, 0, 2], slot_busy=[False, False, False], slot_owner={}, info={},
                                    reserve=0)
        self.assertEqual(ProcessEngine.pick_slot(eng, [0, 0, 0], 10, decision=True, capture=True), 0)
        eng.slot_busy[0] = True
        self.assertIsNone(ProcessEngine.pick_slot(eng, [0, 0, 0], 10, decision=True, capture=True))


if __name__ == "__main__":
    unittest.main()
