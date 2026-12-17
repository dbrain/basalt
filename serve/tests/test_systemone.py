"""The System One contract: parsing, the label math and the prompt (no engine)."""
import json
import math
import unittest

from serve.api import systemone as s
from serve.engine.process import label_line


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


if __name__ == "__main__":
    unittest.main()