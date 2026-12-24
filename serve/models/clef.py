"""Clef-2 (Cloudflare/clef-2) decisions on the base Qwen4 pack + a decision-only LoRA: its prompt and its answers.

encode() builds the joint prompt and the question/option spans; the engine (--clef-adapter + --clef-head) reads the prompt with
the adapter and scores the spans with the joint schema head on the card (prefill/clef_head.hpp; its FP32 reference is the
release's joint_schema_model.py). answer() turns one question's option probabilities into the API's answer.
"""
from __future__ import annotations

import json

QUESTION_TYPES = {"noul": 0, "choice": 1, "score": 2}
SYSTEM_PROMPT = ("Read the complete state and schema. Decide every field jointly. Each answer "
                 "must be exactly one of that field's allowed options.")
PREFIX = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nSTATE:\n"
SUFFIX = "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:"


def render(value) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def question_options(q: dict) -> list[tuple[str, object]]:
    """A question's options in the order the head scores them: (id, description)."""
    t = str(q["type"])
    if t == "noul":
        c = {"true": "The proposition is true or the answer is yes.", "false": "The proposition is false or the answer is no."}
        c.update(q.get("criteria") or {})
        return [(k, c[k]) for k in ("true", "false")]
    if t == "choice":
        return sorted((str(k), v) for k, v in q["criteria"].items())
    return [(str(i), v) for i, v in enumerate(q["criteria"])]


def encode(tokenize, record: dict, max_length: int = 16384, max_state_tokens: int | None = None) -> dict:
    """The prompt's ids and per question its instruction span and its options' spans, token for token the reference's
    prompt.  tokenize(text) -> ids, with the model's own special-token handling (the reference tokenizes with
    add_special_tokens=False, which still parses <|im_start|> and the like).  The state is cut to fit max_length."""
    schema: list[int] = tokenize("\n\nSCHEMA FIELDS:\n")
    qs = []
    for qi, (qid, q) in enumerate(record["questions"].items()):
        schema += tokenize(f"\nFIELD {qi + 1}\nID: {qid}\nTYPE: {q['type']}\nINSTRUCTION: ")
        qa = len(schema)
        ins = q.get("instructions")
        schema += tokenize(render(str(qid) if ins is None or ins == "" else ins))
        qb = len(schema)
        schema += tokenize("\nALLOWED OPTIONS:\n")
        spans, ids = [], []
        for oi, (oid, desc) in enumerate(question_options(q)):
            schema += tokenize(f"OPTION {oi + 1}: ")
            a = len(schema)
            sem = {"option_id": oid}
            if desc is not None:
                sem["description"] = desc
            schema += tokenize(render(sem))
            spans.append((a, len(schema)))
            ids.append(oid)
            schema += tokenize("\n")
        schema += tokenize("END FIELD\n")
        qs.append({"id": str(qid), "type": QUESTION_TYPES[str(q["type"])], "span": (qa, qb), "options": spans,
                   "option_ids": ids})
    prefix = tokenize(PREFIX)
    suffix = tokenize(SUFFIX)
    state = tokenize(render(record["state"]))
    if max_state_tokens is not None:
        state = state[:max_state_tokens]
    fixed = len(prefix) + len(schema) + len(suffix)
    if fixed > max_length:
        raise ValueError(f"schema requires {fixed} tokens before state; maximum is {max_length}")
    state = state[: max_length - fixed]
    off = len(prefix) + len(state)
    for q in qs:
        q["span"] = (q["span"][0] + off, q["span"][1] + off)
        q["options"] = [(a + off, b + off) for a, b in q["options"]]
    return {"input_ids": prefix + state + schema + suffix, "questions": qs}


def answer(question: dict, probs: dict[str, float]) -> dict:
    """One question's API answer from its options' probabilities (by option id)."""
    if question["type"] == "noul":
        return {"type": "noul", "noul": round(probs["true"], 4)}
    if question["type"] == "choice":
        opts = [str(o) for o in question["criteria"]]
        c = max(opts, key=probs.__getitem__)
        return {"type": "choice", "choice": c, "confidence": round(probs[c], 4),
                "probabilities": {o: round(probs[o], 4) for o in opts}}
    lv = [str(i) for i in range(len(question["criteria"]))]
    return {"type": "score", "score": round(sum(i * probs[v] for i, v in enumerate(lv)), 4),
            "confidence": round(max(probs[v] for v in lv), 4), "legend": dict(zip(lv, question["criteria"])),
            "probabilities": {v: round(probs[v], 4) for v in lv}}
