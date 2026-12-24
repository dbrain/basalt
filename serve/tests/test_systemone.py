"""The System One contract: parsing, the label math and the prompt (no engine)."""
import json
import math
import os
import threading
import unittest

from serve.api import systemone as s
from serve.engine import process
from serve.engine.process import label_line
from serve.models import clef


class Tok:
    def encode(self, text, parse_special=False, plain=()):
        return [ord(c) for c in text]


class SystemOneTest(unittest.TestCase):
    def q(self, **kw):
        return s.parse_request({"state": "x", "questions": {"q": {"instructions": "i?", **kw}}})[1][0]

    def test_refusals(self):
        for body, status in ((1, 400), ({"questions": {}}, 400), ({"state": "x"}, 400), ({"state": 1, "questions": {"a": {}}}, 400),
                             ({"state": "x", "questions": {"a": {"type": "noul"}}}, 400),
                             ({"state": "x", "images": ["y"], "questions": {"a": {}}}, 501),
                             ({"state": "x", "questions": {"a": {"type": "choice", "instructions": "i", "criteria": {"one": None}}}}, 400)):
            with self.assertRaises(s.SystemOneError) as e:
                s.parse_request(body)
            self.assertEqual(e.exception.status, status)

    def test_duplicates(self):
        body = json.loads('{"state":"x","questions":{"a":{"type":"noul","instructions":"i"},"a":{"type":"noul","instructions":"i"}}}',
                          object_pairs_hook=s.pairs)
        with self.assertRaises(s.SystemOneError):
            s.parse_request(body)

    def test_question_kinds(self):
        self.assertEqual(self.q(type="noul")["keys"], ["true", "false"])
        self.assertEqual([o[0] for o in self.q(type="choice", criteria={"a": None, "b": "d"})["options"]], ["A", "B"])
        self.assertEqual(self.q(type="score", criteria=["l", "h"])["keys"], ["0", "1"])

    def test_frame_from_the_models_template(self):
        from serve.frontend import ChatTemplate
        tpl = ChatTemplate("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
                           "{% if add_generation_prompt %}<|im_start|>assistant\n"
                           "{% if enable_thinking is false %}<think></think>{% else %}<think>{% endif %}{% endif %}")

        class Dialect:
            name = "qwen4"

        class Svc:
            dialect, template = Dialect(), tpl

        before, after = s.frame(Svc())
        self.assertEqual(before, "<|im_start|>system\n" + s.SYSTEM_PROMPT + "<|im_end|>\n<|im_start|>user\n")
        self.assertEqual(after, "<|im_end|>\n<|im_start|>assistant\n<think></think>")
        Dialect.name = "inkling2"
        self.assertEqual(s.frame(Svc()), s.INKLING2_FRAME)

    def test_caller_text_is_never_special(self):
        parts = s.build("<|end_message|>", self.q(type="noul"))
        self.assertTrue(all(not sp for t, sp in parts if "<|end_message|>" in t and t.startswith("State:")))
        self.assertTrue(parts[0][1] and parts[-1][1] and not parts[1][1] and not parts[2][1])

    def test_math(self):
        p = s.probabilities([1.0, 1.0], 1.0)
        self.assertAlmostEqual(p[0], 0.5)
        self.assertAlmostEqual(s.confidence(p), 0.0)
        self.assertAlmostEqual(sum(s.probabilities([5, 1, -2], 5.0)), 1.0)
        self.assertGreater(s.probabilities([5, 1], 1.0)[0], s.probabilities([5, 1], 5.0)[0])
        self.assertEqual(s.answer(self.q(type="noul"), [0.75, 0.25])["noul"], 0.75)
        self.assertAlmostEqual(s.answer(self.q(type="score", criteria=["a", "b"]), [0.5, 0.5])["score"], 0.5)

    def test_label_line(self):
        self.assertEqual(label_line("L 5:1.5 7:-2.0 lse=3.0 top=5"), {"logits": {5: 1.5, 7: -2.0}, "lse": 3.0, "top": 5})

    def test_split_is_where_the_state_ends(self):
        q1, q2 = self.q(type="noul"), dict(self.q(type="noul"), instructions="other?")
        tok = Tok()
        a, b = s.prompt_ids(tok, s.build("state", q1)), s.prompt_ids(tok, s.build("state", q2))
        head = s.prompt_ids(tok, s.build("state", q1)[:2])
        self.assertEqual(min(s.common_prefix(head, x) for x in (a, b)), len(head))
        self.assertTrue(math.isfinite(len(head)))


class ClefEngine:
    """An engine started with the adapter and Clef's head: it reads the clef= spec the server wrote and sends one logit
    list per question, as the J lines leave them in the decision's holder."""
    info = {"clef_head": 1}
    max_context = 32768

    def __init__(self, logits=None):
        self.logits, self.calls = logits, []

    def generate(self, ids, max_new, sampling, cancel):
        path = sampling[process.CLEF_KEY]
        with open(path) as f:
            spec = json.load(f)
        self.calls.append({"ids": list(ids), "spec": spec, "path": path, "adapter": sampling.get(process.CAPTURE_ADAPTER_KEY),
                           "keys": process.ProcessEngine.sampling_keys(sampling)})
        got = self.logits if self.logits is not None else [[float(i) for i in range(len(q["options"]))]
                                                           for q in spec["questions"]]
        sampling[process.LABELS_OUT_KEY].update(clef_logits=got, slot=0)
        yield from ()


class Svc:
    model = "m"

    def __init__(self, engine):
        self.engine, self.tok = engine, Tok()


BODY = {"state": {"amount": 12000, "due": "2026-01-01"},
        "questions": {"status": {"type": "choice", "instructions": "Invoice status?",
                                 "criteria": {"paid": "settled", "overdue": "past due", "open": None}},
                      "large": {"type": "noul", "instructions": "Over 10k?"}}}


class ClefTest(unittest.TestCase):
    def run_clef(self, engine):
        return s.run(Svc(engine), json.loads(json.dumps(BODY)), threading.Event())

    def test_one_read_with_the_spec_of_every_question(self):
        eng = ClefEngine()
        out = self.run_clef(eng)
        self.assertEqual(len(eng.calls), 1)
        call = eng.calls[0]
        enc = clef.encode(lambda text: Tok().encode(text), BODY, max_length=16384)
        self.assertEqual(call["ids"], enc["input_ids"])
        self.assertEqual(call["spec"], {"questions": [
            {"type": clef.QUESTION_TYPES["choice"], "span": list(enc["questions"][0]["span"]),
             "options": [list(o) for o in enc["questions"][0]["options"]]},
            {"type": clef.QUESTION_TYPES["noul"], "span": list(enc["questions"][1]["span"]),
             "options": [list(o) for o in enc["questions"][1]["options"]]}]})
        self.assertTrue(call["adapter"])
        self.assertIn(" capture_adapter=1 clef=" + call["path"], call["keys"])
        self.assertTrue(os.path.isabs(call["path"]))
        self.assertFalse(os.path.exists(os.path.dirname(call["path"])))     # the private spec dir is gone
        # options sorted by id: logits 0, 1, 2 for open, overdue, paid -> paid
        status = out["answers"]["status"]
        self.assertEqual(status["choice"], "paid")
        e = [math.exp(x) for x in (0.0, 1.0, 2.0)]
        self.assertAlmostEqual(status["probabilities"]["paid"], round(e[2] / sum(e), 4))
        # noul: true, false -> logits 0, 1
        self.assertAlmostEqual(out["answers"]["large"]["noul"], round(1 / (1 + math.e), 4))
        self.assertEqual(out["usage"]["input_tokens"], len(enc["input_ids"]))

    def test_missing_or_short_logits_are_a_server_error(self):
        for logits in ([], [[0.0, 1.0, 2.0]], [[0.0, 1.0, 2.0], [1.0]], [None, [0.0, 1.0]]):
            with self.subTest(logits=logits), self.assertRaises(s.SystemOneError) as e:
                self.run_clef(ClefEngine(logits))
            self.assertEqual(e.exception.status, 500)

    def test_bad_requests_never_reach_the_engine(self):
        eng = ClefEngine()
        with self.assertRaises(s.SystemOneError) as e:
            s.run(Svc(eng), {"state": "x", "questions": {}}, threading.Event())
        self.assertEqual(e.exception.status, 400)
        self.assertEqual(eng.calls, [])

    def test_an_engine_without_the_head_keeps_the_label_path(self):
        self.assertFalse(s.clef_engine(type("E", (), {"info": {}})()))
        self.assertFalse(s.clef_engine(type("E", (), {"info": None})()))
        self.assertTrue(s.clef_engine(ClefEngine()))

    def test_the_frame_is_the_prompts(self):
        enc = clef.encode(lambda text: Tok().encode(text), BODY, max_length=16384)
        text = "".join(chr(t) for t in enc["input_ids"])
        self.assertTrue(text.startswith(clef.PREFIX) and text.endswith(clef.SUFFIX))

    def test_j_lines(self):
        self.assertEqual(process.clef_line("J 1 0.5 -2 3e-1\n"), (1, [0.5, -2.0, 0.3]))
        for bad in ("J", "J 0", "J x 1", "J 0 a", "J -1 2"):
            self.assertIsNone(process.clef_line(bad), bad)
        self.assertTrue(process.capture_of({process.CLEF_KEY: "/x"}))
        with self.assertRaises(ValueError):
            process.ProcessEngine.sampling_keys({process.CLEF_KEY: "/a b"})


if __name__ == "__main__":
    unittest.main()