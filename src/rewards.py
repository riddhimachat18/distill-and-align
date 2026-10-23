"""Verifiable (rule-based) rewards for first-turn tool calling. Pure Python (no torch) so they are unit-testable.

TRL signature: reward_fn(completions, **dataset_columns) -> list[float]. Our GRPO dataset passes prompts as
pre-rendered strings, so `completions` are plain strings (conversational form is also tolerated).
Dataset column used: gold_calls_json (JSON list of {"name","arguments"}; [] means "no tool call expected").
"""
from __future__ import annotations

import collections
import json

from .common import canon_args, parse_output
from .tools import validate_call

MAX_CHARS = 700  # tool calls are short; longer than this is penalised


def _text(c) -> str:
    if isinstance(c, list):  # conversational completion: [{"role": "assistant", "content": ...}]
        return c[-1]["content"] if c else ""
    return c


def _valid(p: dict) -> bool:
    return not p["errors"] and all(validate_call(c)[0] for c in p["calls"]) and bool(p["calls"] or p["text"])


def _gold(g) -> list[dict]:
    return json.loads(g) if isinstance(g, str) else g


def reward_format(completions, gold_calls_json=None, **kw) -> list[float]:
    """1 if the output is a well-formed answer: valid tool call(s) (JSON + schema) or non-empty plain text."""
    return [1.0 if _valid(parse_output(_text(c))) else 0.0 for c in completions]


def reward_tool(completions, gold_calls_json, **kw) -> list[float]:
    """1 if the set of tools called equals the gold set (both empty = correctly no call)."""
    out = []
    for c, g in zip(completions, gold_calls_json):
        p = parse_output(_text(c))
        if not _valid(p):
            out.append(0.0)
            continue
        out.append(1.0 if sorted(x["name"] for x in p["calls"]) == sorted(x["name"] for x in _gold(g)) else 0.0)
    return out


def _arg_score(pred_calls: list[dict], gold_calls: list[dict], query: str | None = None) -> float:
    if not gold_calls:
        return 1.0 if not pred_calls else 0.0
    if not pred_calls:
        return 0.0
    gold_by_name = {g["name"]: g["arguments"] for g in gold_calls}
    pool = collections.defaultdict(list)
    for pc in pred_calls:
        pool[pc["name"]].append(canon_args(pc["name"], pc["arguments"], gold_by_name.get(pc["name"]), query))
    scores = []
    for gc in gold_calls:
        gargs = canon_args(gc["name"], gc["arguments"], gc["arguments"], query)
        if not pool[gc["name"]]:
            scores.append(0.0)
            continue
        best_i, best = 0, -1.0
        for i, pargs in enumerate(pool[gc["name"]]):
            keys = set(gargs) | set(pargs)
            s = sum(1 for k in keys if k in gargs and k in pargs and gargs[k] == pargs[k]) / max(1, len(keys))
            if s > best:
                best_i, best = i, s
        pool[gc["name"]].pop(best_i)
        scores.append(best)
    return sum(scores) / len(scores)


def reward_args(completions, gold_calls_json, query=None, **kw) -> list[float]:
    # Fraction of argument key/values matching gold (canonicalised, defaults filled, ungrounded fields ignored).
    qs = query if query is not None else [None] * len(completions)
    out = []
    for c, g, q in zip(completions, gold_calls_json, qs):
        p = parse_output(_text(c))
        out.append(_arg_score(p["calls"], _gold(g), q) if _valid(p) else 0.0)
    return out


def reward_efficiency(completions, gold_calls_json, **kw) -> list[float]:
    """Small penalty for extra/unneeded calls (-0.1 each) and for over-long output (-0.2)."""
    out = []
    for c, g in zip(completions, gold_calls_json):
        t = _text(c)
        p = parse_output(t)
        extra = max(0, len(p["calls"]) - len(_gold(g)))
        pen = -0.1 * extra - (0.2 if len(t) > MAX_CHARS else 0.0)
        out.append(pen)
    return out


RULE_REWARDS = [reward_format, reward_tool, reward_args, reward_efficiency]
