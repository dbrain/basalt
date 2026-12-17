"""Usage times beside the token counts; chat_template_kwargs.preserve_thinking as preserve_reasoning."""
import unittest

from serve.api.openai import usage_times
from serve.frontend import openai_to_messages


class UsageTest(unittest.TestCase):
    def test_times(self):
        u = usage_times({"prompt_ms": 1500.0, "predicted_ms": 500.0, "prompt_per_second": 10.0, "predicted_per_second": 20.0})
        self.assertEqual((u["prompt_time"], u["completion_time"], u["total_time"]), (1.5, 0.5, 2.0))

    def test_preserve_alias(self):
        def kw(**k):
            return openai_to_messages({"messages": [{"role": "user", "content": "x"}], "chat_template_kwargs": k})[2]
        self.assertEqual(kw(preserve_thinking=True), kw(preserve_reasoning=True))
        self.assertEqual(kw(preserve_thinking=False), kw(preserve_reasoning=False))
        self.assertNotEqual(kw(preserve_thinking=True), kw(preserve_thinking=False))


if __name__ == "__main__":
    unittest.main()