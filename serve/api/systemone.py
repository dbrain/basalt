"""POST /v1/systemone: typed decision questions answered from one label token's logits.

Each question is a prompt of its own, all starting with the same state. The model reads the prompt and the logits of the
position after it are read at the option labels only: p = softmax(logit[label] / T), confidence = 1 - H(p) / ln(n).
The read of the first question leaves a checkpoint where the state ends, so the others read only their own text.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
import time

from serve.engine.process import ADAPTER_KEY, CKPT_KEY, CLEF_KEY, LABELS_KEY, LABELS_OUT_KEY
from serve.engine.turns import Turns
from serve.models import clef, inkling2

SYSTEM_PROMPT = ("You are a decision model. Read the state and answer the question with the label of one option only.")
CHOICE_LABELS = [chr(ord("A") + i) for i in range(26)]
MAX_SCORE_LEVELS = 10
LEAVE = 64          # tokens of a decision prompt that always stay free in the context


class ODict(dict):
    """A parsed JSON object that remembers which of its keys were repeated (json keeps the last)."""
    dups: set = frozenset()


def pairs(items):
    d, dups = ODict(), set()
    for k, v in items:
        if k in d:
            dups.add(k)
        d[k] = v
    d.dups = dups
    return d


class SystemOneError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message

    def body(self) -> dict:
        kind = {400: "invalid_request_error", 501: "not_supported_error", 503: "unavailable_error"}.get(
            self.status, "server_error")
        return {"error": {"code": self.status, "message": self.message, "type": kind}}


def as_text(value) -> str:
    """A string as is; anything else as compact JSON (key order kept, non-ASCII unescaped)."""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def parse_question(qid: str, q) -> dict:
    def bad(why):
        raise SystemOneError(400, f"questions.{qid}{why}")
    if not isinstance(q, dict):
        bad(" must be an object")
    kind = q.get("type")
    if kind not in ("choice", "score", "noul"):
        bad(".type must be one of choice, score, noul")
    if q.get("instructions") is None:
        bad(".instructions is required")
    criteria = q.get("criteria")
    if kind == "choice":
        if not isinstance(criteria, dict) or len(criteria) < 2:
            bad(".criteria must be an object with at least 2 options")
        if len(criteria) > len(CHOICE_LABELS):
            bad(f".criteria has {len(criteria)} options; at most {len(CHOICE_LABELS)} are supported")
        if getattr(criteria, "dups", None):
            bad(f".criteria has duplicate options: {sorted(criteria.dups)}")
        for name, desc in criteria.items():
            if desc is not None and not isinstance(desc, str):
                bad(f".criteria.{name} must be a string or null")
        options = [(label, name, desc) for label, (name, desc) in zip(CHOICE_LABELS, criteria.items())]
        keys = list(criteria)
    elif kind == "score":
        if not isinstance(criteria, list) or not 2 <= len(criteria) <= MAX_SCORE_LEVELS:
            bad(f".criteria must be an array of 2 to {MAX_SCORE_LEVELS} level descriptions")
        if not all(isinstance(level, str) for level in criteria):
            bad(".criteria levels must be strings")
        options = [(str(i), level, None) for i, level in enumerate(criteria)]
        keys = [str(i) for i in range(len(criteria))]
    else:
        criteria = {} if criteria is None else criteria
        if not isinstance(criteria, dict) or not set(criteria) <= {"true", "false"}:
            bad(".criteria must be an object with optional true/false descriptions")
        for k, v in criteria.items():
            if v is not None and not isinstance(v, str):
                bad(f".criteria.{k} must be a string or null")
        options = [("A", "Yes", criteria.get("true")), ("B", "No", criteria.get("false"))]
        keys = ["true", "false"]
    return {"id": qid, "type": kind, "instructions": as_text(q["instructions"]), "options": options, "keys": keys,
            "criteria": criteria}


def parse_request(body) -> tuple[str, list[dict]]:
    if not isinstance(body, dict):
        raise SystemOneError(400, "request body must be a JSON object")
    for field in ("files", "images"):
        if body.get(field):
            raise SystemOneError(501, "image input not supported yet")
    state, questions = body.get("state"), body.get("questions")
    if state is None:
        raise SystemOneError(400, "state is required")
    if not isinstance(state, (str, dict, list)):
        raise SystemOneError(400, "state must be a string, an object or an array")
    if not isinstance(questions, dict) or not questions:
        raise SystemOneError(400, "questions must be a non-empty object")
    if getattr(questions, "dups", None):
        raise SystemOneError(400, f"duplicate question ids: {sorted(questions.dups)}")
    return as_text(state), [parse_question(k, q) for k, q in questions.items()]


INKLING2_FRAME = ("<|message_system|>" + inkling2.TEXT + SYSTEM_PROMPT + inkling2.END + "<|message_system|>" + inkling2.TEXT
                  + "Thinking effort level: 0" + inkling2.END + "<|message_user|>" + inkling2.TEXT,
                  inkling2.END + inkling2.HEADER + inkling2.TEXT)
_MARK = "\x00systemone-question\x00"


def frame(svc) -> tuple[str, str]:
    """The control text before and after a decision's user turn, thinking off. Inkling 2's is written out (its
    temperature was fitted on exactly that text); any other model's comes from its own chat template."""
    dialect = getattr(svc, "dialect", None)
    if dialect is None or getattr(dialect, "name", "") == "inkling2":
        return INKLING2_FRAME
    text = svc.template.render([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": _MARK}],
                               add_generation_prompt=True, enable_thinking=False)
    if text.count(_MARK) != 1:
        raise SystemOneError(501, "this model's chat template cannot frame a decision")
    before, after = text.split(_MARK)
    if dialect.name == "mistral5":      # its template has no thinking-off: an empty block, so the next token is the label
        after += "[THINK][/THINK]"
    return before, after


def build(state: str, q: dict, fr: tuple[str, str] = INKLING2_FRAME) -> list[tuple[str, bool]]:
    """The prompt as (text, special-token text is special) parts: nothing a caller sends is read as a control token."""
    lines = "".join(f"{label}) {option}" + (f": {desc}" if desc else "") + "\n" for label, option, desc in q["options"])
    return [(fr[0], True),
            (f"State:\n{state}\n\nQuestion: ", False),
            (f"{q['instructions']}\nOptions:\n{lines}Answer with the label only.", False),
            (fr[1], True)]


def prompt_ids(tok, parts) -> list[int]:
    out: list[int] = []
    for text, special in parts:
        out += tok.encode(text, parse_special=special)
    return out


def probabilities(logits: list[float], temperature: float) -> list[float]:
    z = [x / temperature for x in logits]
    m = max(z)
    e = [math.exp(x - m) for x in z]
    s = sum(e)
    return [x / s for x in e]


def confidence(p: list[float]) -> float:
    h = -sum(x * math.log(x) for x in p if x > 0)
    return min(1.0, max(0.0, 1.0 - h / math.log(len(p))))


def answer(q: dict, p: list[float]) -> dict:
    if q["type"] == "noul":
        return {"type": "noul", "noul": p[0]}
    if q["type"] == "choice":
        return {"type": "choice", "choice": q["keys"][max(range(len(p)), key=lambda i: p[i])],
                "probabilities": dict(zip(q["keys"], p)), "confidence": confidence(p)}
    return {"type": "score", "score": sum(i * x for i, x in enumerate(p)),
            "legend": {str(i): level for i, level in enumerate(q["criteria"])},
            "probabilities": {str(i): x for i, x in enumerate(p)}, "confidence": confidence(p)}


def label_ids(tok, labels: list[str]) -> list[int]:
    out = []
    for label in labels:
        ids = tok.encode(label, parse_special=False)
        if len(ids) != 1:
            raise SystemOneError(500, f"label {label!r} is not a single token for this model")
        out.append(ids[0])
    return out


def common_prefix(a: list[int], b: list[int]) -> int:
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    return i


def clef_engine(engine) -> bool:
    """Whether /v1/systemone runs as Clef-2: the engine was started with the decision adapter and Clef's head
    (`adapter` + `clef-head` in its config entry; INFO clef_head=1)."""
    info = getattr(engine, "info", None) or {}
    return bool(info.get("clef_head"))


CLEF_FRAME = {clef.PREFIX, clef.SUFFIX}


def clef_spec(enc: dict) -> dict:
    """The engine's question spec (prefill/clef_head.hpp) from encode()'s spans."""
    return {"questions": [{"type": q["type"], "span": list(q["span"]), "options": [list(o) for o in q["options"]]}
                          for q in enc["questions"]]}


def softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    e = [math.exp(x - m) for x in logits]
    s = sum(e)
    return [x / s for x in e]


def run_clef(svc, body, cancel) -> dict:
    """Clef-2: one read of one prompt holding every question, with the decision adapter; the engine's head scores every
    question's options from the read's final hidden rows on the card and sends their logits (J lines)."""
    parse_request(body)                                   # same validation as the label path
    engine, tok = svc.engine, svc.tok
    # caller text is never read as control tokens; only the fixed frame is (the release parses specials everywhere,
    # which differs only when a caller's text contains a control token's spelling)
    try:
        enc = clef.encode(lambda text: tok.encode(text, parse_special=text in CLEF_FRAME), body,
                          max_length=min(16384, engine.max_context - LEAVE))
    except ValueError as e:
        raise SystemOneError(400, str(e))
    ids = enc["input_ids"]
    holder: dict = {}
    tmp = tempfile.mkdtemp(prefix="basalt-clef-")         # 0700: the spec is this request's
    path = os.path.join(tmp, "spec.json")
    t0 = time.monotonic()
    try:
        with open(path, "w") as f:
            json.dump(clef_spec(enc), f, separators=(",", ":"))
        for _ in engine.generate(ids, 1, {"temperature": 0.0, ADAPTER_KEY: True, CLEF_KEY: path, LABELS_OUT_KEY: holder},
                                 cancel):
            pass
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if cancel.is_set():
        return {"model": svc.model, "answers": {}, "usage": {"input_tokens": len(ids), "output_tokens": 0}}
    got = holder.get("clef_logits")
    want = [len(q["options"]) for q in enc["questions"]]
    if not got or len(got) != len(want) or any(g is None or len(g) != w for g, w in zip(got, want)):
        raise SystemOneError(500, f"the engine sent no clef logits for {len(want)} questions (slot {holder.get('slot')})")
    questions = body["questions"]
    answers = {}
    for q, lg in zip(enc["questions"], got):
        answers[q["id"]] = clef.answer(questions[q["id"]], dict(zip(q["option_ids"], softmax(lg))))
    print(f"[server] systemone clef {len(enc['questions'])}q {len(ids)} tok: {(time.monotonic() - t0) * 1000:.0f} ms "
          f"(engine read+head) s{holder.get('slot', '-')}", flush=True)
    return {"model": svc.model, "answers": answers, "usage": {"input_tokens": len(ids), "output_tokens": 0, "cached_tokens": 0}}


def run(svc, body, cancel, vocab: bool = False) -> dict:
    """The response body of a request (SystemOneError or an engine error otherwise); cancel.is_set() ends it early.
    An engine with Clef-2's adapter and head answers with one Clef read (run_clef), any other with the label path."""
    if clef_engine(svc.engine):
        return run_clef(svc, body, cancel)
    state, questions = parse_request(body)
    engine, tok = svc.engine, svc.tok
    # one slot: the turns schedule it; several: it is admitted to a batch slot (a reserved one, if set)
    if not isinstance(getattr(engine, "turns", None), Turns) and not int(getattr(engine, "batch", 0) or 0):
        raise SystemOneError(501, "decisions need the engine's turns (BASALT_TURNS=1) or its batch slots")
    try:
        temperature = float(os.environ.get("BASALT_SYSTEMONE_TEMPERATURE", "5.0"))
    except ValueError:
        temperature = 5.0
    if not temperature > 0:
        temperature = 5.0
    fr = frame(svc)
    prompts = [prompt_ids(tok, build(state, q, fr)) for q in questions]
    limit = engine.max_context - LEAVE
    for q, ids in zip(questions, prompts):
        if len(ids) > limit:
            raise SystemOneError(400, f"question {q['id']}: prompt is {len(ids)} tokens, more than the {limit} this model accepts")
    labels = [label_ids(tok, [label for label, _, _ in q["options"]]) for q in questions]
    head = prompt_ids(tok, build(state, questions[0], fr)[:2])
    split = min(common_prefix(head, ids) for ids in prompts)
    answers, diagnostics, cached = {}, {}, 0
    t_req, timings = time.monotonic(), []
    for q, ids, labs in zip(questions, prompts, labels):
        if cancel.is_set():
            break
        holder: dict = {}           # this decision's own results: `last` is shared once requests run side by side
        sampling = {"temperature": 0.0, LABELS_KEY: labs, CKPT_KEY: split if len(questions) > 1 else 0,
                    LABELS_OUT_KEY: holder}
        t0 = time.monotonic()
        for _ in engine.generate(ids, 1, sampling, cancel):
            pass
        t1 = time.monotonic()
        sent = holder.get("sent")       # absent on the solo path (one slot): all of it is then the run
        wait = (sent - t0) if sent else 0.0
        timings.append(f"{q['id']} s{holder.get('slot', '-')} wait {wait * 1000:.0f} run {(t1 - t0 - wait) * 1000:.0f} ms "
                       f"{len(ids)}/{int(holder.get('reused') or 0)}r")
        last = holder if "labels" in holder else engine.last if isinstance(engine.last, dict) else {}
        got = last.get("labels")
        if not got:
            if cancel.is_set():
                break
            raise SystemOneError(500, f"the engine sent no label logits (question {q['id']}, slot {holder.get('slot')})")
        cached += int(last.get("reused") or 0)
        logits = [got["logits"][t] for t in labs]
        if vocab:
            diagnostics[q["id"]] = {"label_mass": sum(math.exp(x - got["lse"]) for x in logits),
                                    "argmax_is_label": got["top"] in labs}
        answers[q["id"]] = answer(q, probabilities(logits, temperature))
    print(f"[server] systemone {len(questions)}q {(time.monotonic() - t_req) * 1000:.0f} ms: " + "; ".join(timings), flush=True)
    out = {"model": svc.model, "answers": answers,
           "usage": {"input_tokens": sum(len(i) for i in prompts), "output_tokens": 0, "cached_tokens": cached}}
    if vocab:
        out["diagnostics"] = diagnostics
    return out