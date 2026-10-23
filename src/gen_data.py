"""Teacher trajectory generation, validation/filtering, dedup and splitting.

Run (GPU):  python -m src.gen_data --teacher Qwen/Qwen2.5-3B-Instruct --n 6000 --heldout_n 600
Resumable: accepted rows go to data/raw_accepted.jsonl, rejects to data/raw_rejected.jsonl; re-running skips done ids.
Trajectory shape: system, user, assistant(turn 1) [, tool*, assistant(final)]  (calls are made in parallel in turn 1)
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

from .common import (SYSTEM_PROMPT, append_jsonl, near_dup_key, parse_output, read_jsonl,
                     clean_text, set_seed, value_in_text, write_jsonl)
from .tools import HELDOUT_TOOLS, SEEN_TOOLS, describe_tool, execute, get_schemas, result_to_message, validate_call

CATEGORIES = [("single", 0.55), ("multi", 0.33), ("none", 0.08), ("ambiguous", 0.04)]
STYLES = ["casual", "formal", "terse", "chatty with some context", "polite", "slightly hurried", "all lowercase", "very specific"]

QUERY_INSTR = {
    "single": "Write ONE realistic user request that clearly needs this tool: {tools}. Include every concrete value needed (numbers, names, dates as YYYY-MM-DD, times as HH:MM, and use only the allowed values listed). Ask only for what the tool can actually return (current values; no historical dates or extra details the tool lacks).",
    "multi": "Write ONE realistic user message containing TWO independent asks that can be handled at the same time, one needing each of these tools: {tools}. Include every concrete value needed (numbers, names, dates as YYYY-MM-DD, times as HH:MM, and use only the allowed values listed).",
    "none": "Write ONE realistic user message (small talk, general knowledge, advice, or writing help) that does NOT need any of these tools: {tools}.",
    "ambiguous": "Write ONE realistic user request that is about this tool: {tools}, but deliberately leaves out a required value so the assistant would have to ask a follow-up question.",
}


def plan_item(i: int, seed: int, heldout: bool) -> dict:
    rng = random.Random(f"{seed}-{heldout}-{i}")
    cat = rng.choices([c for c, _ in CATEGORIES], [w for _, w in CATEGORIES])[0]
    pool_all = SEEN_TOOLS + HELDOUT_TOOLS
    if heldout:
        first = rng.choice(HELDOUT_TOOLS)
        others = [t for t in pool_all if t != first]
    else:
        first = rng.choice(SEEN_TOOLS)
        others = [t for t in SEEN_TOOLS if t != first]
    if cat == "single":
        required = [first]
    elif cat == "multi":
        required = [first, rng.choice(others)]
    elif cat == "ambiguous":
        required = []
    else:
        required = []
    target = [first] if cat in ("ambiguous", "none") else required  # tool(s) the request is about / distractors
    n_extra = rng.randint(1, 3)
    distractors = [t for t in others if t not in target]
    avail = list(dict.fromkeys(target + rng.sample(distractors, min(n_extra, len(distractors)))))
    rng.shuffle(avail)
    return {"id": f"{'h' if heldout else 's'}{i:06d}", "category": cat, "required_tools": required,
            "target_tools": target, "tools_available": avail, "style": rng.choice(STYLES), "heldout": heldout}


def query_messages(plan: dict) -> list[dict]:
    desc = "\n".join(describe_tool(t) for t in plan["target_tools"])
    instr = QUERY_INSTR[plan["category"]].format(tools="\n" + desc)
    return [
        {"role": "system", "content": "You write realistic user requests for testing an AI assistant. Output only the request text, nothing else."},
        {"role": "user", "content": f"{instr}\nStyle: {plan['style']}. Do not mention tool names."},
    ]


def clean_query(q: str) -> str | None:
    q = q.strip().strip('"').strip()
    if not q or len(q) > 400 or q.lower().startswith(("sure", "here")):
        return None
    return q


def validate_and_build(plan: dict, query: str, turn1: str, finals: list[str] | None) -> tuple[dict | None, str]:
    """Return (example, reason). `finals` is the teacher's final answer (generated after tool results)."""
    p = parse_output(turn1)
    if p["errors"]:
        return None, "malformed_json"
    for c in p["calls"]:
        ok, kind = validate_call(c)
        if not ok:
            return None, kind
        if c["name"] not in plan["tools_available"]:
            return None, "tool_not_available"
    names = sorted(c["name"] for c in p["calls"])
    if plan["category"] in ("none", "ambiguous"):
        if p["calls"]:
            return None, "unexpected_call"
        if not p["text"]:
            return None, "empty"
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": query},
                {"role": "assistant", "content": p["text"]}]
        return _pack(plan, query, msgs, []), ""
    if names != sorted(plan["required_tools"]):
        return None, "wrong_tool_set"
    results = []
    for c in p["calls"]:
        ok, res = execute(c)
        if not ok:
            return None, "tool_error"
        results.append(res)
    if finals is None:
        return None, "needs_final"
    fp = parse_output(finals[0])
    if fp["calls"] or fp["errors"]:
        return None, "multi_round"
    if not fp["text"]:
        return None, "empty"
    if not all(value_in_text(r["value"], fp["text"]) for r in results):
        return None, "answer_inconsistent"
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": query},
            {"role": "assistant", "content": clean_text(turn1)}]
    msgs += [{"role": "tool", "content": result_to_message(r)} for r in results]
    msgs.append({"role": "assistant", "content": fp["text"]})
    return _pack(plan, query, msgs, p["calls"]), ""


def _pack(plan, query, msgs, calls):
    return {**plan, "query": query, "messages": msgs, "gold_calls": calls}


def generate(args) -> None:
    from .hf_utils import HFGenerator

    out = Path(args.out)
    acc_path, rej_path = out / "raw_accepted.jsonl", out / "raw_rejected.jsonl"
    done = {r["id"] for r in read_jsonl(acc_path)} | {r["id"] for r in read_jsonl(rej_path)}
    plans = [plan_item(i, args.seed, False) for i in range(args.n)] + [plan_item(i, args.seed, True) for i in range(args.heldout_n)]
    plans = [p for p in plans if p["id"] not in done]
    print(f"{len(plans)} items to generate ({len(done)} already done)")
    if not plans:
        return
    gen = HFGenerator(args.teacher, dtype=args.dtype)
    for s in range(0, len(plans), args.chunk):
        chunk = plans[s : s + args.chunk]
        qs = gen.generate([(query_messages(p), None) for p in chunk], max_new_tokens=100, temperature=1.0,
                          batch_size=args.batch)
        live, rejected = [], []
        for p, q in zip(chunk, qs):
            q = clean_query(q)
            (live if q else rejected).append((p, q) if q else {"id": p["id"], "reason": "bad_query", "heldout": p["heldout"]})
        base = lambda p, q: [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": q}]
        t1 = gen.generate([(base(p, q), get_schemas(p["tools_available"])) for p, q in live],
                          max_new_tokens=256, batch_size=args.batch)
        need_final, finals = [], {}
        for (p, q), t in zip(live, t1):
            pr = parse_output(t)
            if p["category"] in ("single", "multi") and pr["calls"] and not pr["errors"] and all(validate_call(c)[0] for c in pr["calls"]):
                results = []
                for c in pr["calls"]:
                    ok, r = execute(c)
                    results.append(r if ok else None)
                if all(r is not None for r in results):
                    m = base(p, q) + [{"role": "assistant", "content": clean_text(t)}] + [
                        {"role": "tool", "content": result_to_message(r)} for r in results]
                    need_final.append((p["id"], m, get_schemas(p["tools_available"])))
        if need_final:
            fo = gen.generate([(m, tl) for _, m, tl in need_final], max_new_tokens=256, batch_size=args.batch)
            finals = {i: [f] for (i, _, _), f in zip(need_final, fo)}
        accepted = []
        for (p, q), t in zip(live, t1):
            ex, why = validate_and_build(p, q, t, finals.get(p["id"]))
            if ex:
                accepted.append(ex)
            else:
                rejected.append({"id": p["id"], "reason": why, "heldout": p["heldout"]})
        append_jsonl(acc_path, accepted)
        append_jsonl(rej_path, rejected)
        print(f"chunk {s // args.chunk}: accepted {len(accepted)} / {len(chunk)}")


def finalize(args) -> None:
    """Deduplicate near-identical queries, then split.
    train/rl/val/test_seen from seen-tool examples; test_heldout_tools from held-out examples."""
    out = Path(args.out)
    rows = read_jsonl(out / "raw_accepted.jsonl")
    rej = read_jsonl(out / "raw_rejected.jsonl")
    seen_keys, uniq, dup = set(), [], 0
    for r in sorted(rows, key=lambda r: r["id"]):
        k = near_dup_key(r["query"])
        if k in seen_keys:
            dup += 1
            continue
        seen_keys.add(k)
        r["heldout_tools_in_prompt"] = any(t in HELDOUT_TOOLS for t in r["tools_available"])
        uniq.append(r)
    split_of = {}
    held = [r for r in uniq if r["heldout"]]
    seen = [r for r in uniq if not r["heldout"]]
    for r in held:
        split_of[r["id"]] = "test_heldout_tools"
    for r in seen:  # stable hash split
        h = int(hashlib.md5(r["query"].encode()).hexdigest(), 16) % 100
        split_of[r["id"]] = "train" if h < 70 else "rl" if h < 80 else "val" if h < 90 else "test_seen"
    splits = collections.defaultdict(list)
    for r in uniq:
        r["split"] = split_of[r["id"]]
        splits[r["split"]].append(r)
    for name, rs in splits.items():
        write_jsonl(out / f"{name}.jsonl", rs)
    stats = {
        "raw_accepted": len(rows), "near_duplicates_removed": dup,
        "rejections_by_reason": dict(collections.Counter(r["reason"] for r in rej)),
        "rejection_rate": len(rej) / max(1, len(rej) + len(rows)),
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "category_by_split": {k: dict(collections.Counter(r["category"] for r in v)) for k, v in splits.items()},
        "seen_tools": SEEN_TOOLS, "heldout_tools": HELDOUT_TOOLS,
    }
    (out / "data_card.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--n", type=int, default=6000, help="planned seen-tool examples")
    ap.add_argument("--heldout_n", type=int, default=600, help="planned held-out-tool examples")
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=256, help="items per resumable chunk")
    ap.add_argument("--dtype", default="fp16")
    ap.add_argument("--finalize_only", action="store_true")
    a = ap.parse_args()
    set_seed(a.seed)
    if not a.finalize_only:
        generate(a)
    finalize(a)
