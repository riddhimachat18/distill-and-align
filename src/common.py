"""Lightweight, dependency-free helpers (no torch): IO, prompts, parsing, canonicalisation.

Everything here is importable on a CPU-only machine so it can be unit-tested and reused in the server.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = (
    "You are a helpful assistant with access to tools. Call a tool only when the request needs one, "
    "using the exact tool name and arguments from the schema. If a required value is missing from the "
    "request, ask the user for it instead of guessing. When tool results arrive, answer concisely "
    "using them."
)

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
SPECIAL_STRINGS = ("<|im_end|>", "<|endoftext|>", "<|im_start|>")


# ----------------------------------------------------------------------------- IO / seeds
def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def read_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(path: str | Path, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------- parsing
def clean_text(text: str) -> str:
    for s in SPECIAL_STRINGS:
        text = text.replace(s, "")
    return text.strip()


def parse_output(text: str) -> dict:
    """Parse a model completion.

    Returns {"calls": [{"name", "arguments"}], "errors": [str], "text": str (content outside tags)}.
    A call whose JSON does not parse, or lacks name/arguments(dict), adds an error and is dropped.
    """
    text = clean_text(text)
    calls: list[dict] = []
    errors: list[str] = []
    for m in TOOL_CALL_RE.finditer(text):
        raw = m.group(1)
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as e:
            errors.append(f"malformed_json: {e.msg}")
            continue
        if not isinstance(obj, dict) or "name" not in obj:
            errors.append("malformed_call: missing 'name'")
            continue
        args = obj.get("arguments", {})
        if isinstance(args, str):  # some models double-encode
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                errors.append("malformed_json: arguments string")
                continue
        if not isinstance(args, dict):
            errors.append("malformed_call: arguments not an object")
            continue
        calls.append({"name": obj["name"], "arguments": args})
    # an opened-but-unclosed tag is also a malformed call
    if text.count("<tool_call>") > text.count("</tool_call>"):
        errors.append("malformed_call: unclosed <tool_call>")
    content = TOOL_CALL_RE.sub("", text).replace("<tool_call>", "").strip()
    return {"calls": calls, "errors": errors, "text": content}


def format_tool_call(name: str, arguments: dict) -> str:
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False) + "\n</tool_call>"


# ----------------------------------------------------------------------------- canonicalisation
def canon_value(v: Any) -> Any:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 6)
    if isinstance(v, str):
        return v.strip().casefold()
    if isinstance(v, dict):
        return {k: canon_value(x) for k, x in sorted(v.items())}
    if isinstance(v, (list, tuple)):
        return [canon_value(x) for x in v]
    return v


# Fields the teacher sometimes invents (a title the user never gave, a date resolved from "tomorrow").
# They are only compared when the gold value literally appears in the user's request.
GROUNDED_FIELDS = {"create_event": ["title", "date"], "todo_add": ["task"]}
FREE_TEXT_FIELDS = {"search_docs": ["query"]}  # paraphrased keywords: never compared


def _drop_ungrounded(name: str, args: dict, gold_args: dict | None, query: str | None) -> dict:
    if query is None or gold_args is None:
        return args
    q = query.casefold()
    drop = set(FREE_TEXT_FIELDS.get(name, []))
    for k in GROUNDED_FIELDS.get(name, []):
        v = gold_args.get(k)
        if v is None or str(v).casefold() not in q:
            drop.add(k)
    return {k: v for k, v in args.items() if k not in drop}


def canon_args(name: str, arguments: dict, gold_args: dict | None = None, query: str | None = None) -> dict:
    # Validate through Pydantic (fills defaults), evaluate calculator expressions, drop ungrounded fields, canonicalise.
    from . import tools as T

    args = arguments
    if name in T.TOOLS:
        try:
            args = T.TOOLS[name].Args.model_validate(arguments).model_dump()
        except Exception:
            args = arguments
    if name == "calculator" and isinstance(args.get("expression"), str):
        try:
            val = T._eval(T.ast.parse(args["expression"].strip(), mode="eval").body)
            args = {**args, "expression": round(float(val), 6)}
        except Exception:
            pass
    args = _drop_ungrounded(name, args, gold_args, query)
    return canon_value(args)


def canon_call(call: dict, gold_args: dict | None = None, query: str | None = None) -> str:
    return json.dumps(
        {"name": call["name"], "arguments": canon_args(call["name"], call["arguments"], gold_args, query)},
        sort_keys=True,
    )


# ----------------------------------------------------------------------------- answer consistency
_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def value_in_text(value: Any, text: str) -> bool:
    """Is a tool's primary `value` reflected in the assistant's text?"""
    if isinstance(value, bool):
        return str(value).lower() in text.lower()
    if isinstance(value, (int, float)):
        for m in _NUM_RE.findall(text):
            try:
                x = float(m.replace(",", "").rstrip("."))
            except ValueError:
                continue
            if math.isclose(x, float(value), rel_tol=0.01, abs_tol=0.01):
                return True
        return False
    return str(value).casefold() in text.casefold()


def normalise_query(q: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", q.lower()).strip()


def near_dup_key(q: str) -> str:
    return " ".join(sorted(set(normalise_query(q).split())))
