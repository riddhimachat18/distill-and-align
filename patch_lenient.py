# Applies the "lenient argument matching" patch to src/common.py, src/rewards.py, src/eval.py.
# Run once from the repo root:  python patch_lenient.py   (idempotent)
from pathlib import Path


def sub(path, old, new, count=1):
    p = Path(path)
    s = p.read_text()
    assert old in s, f"anchor not found in {path}: {old[:60]!r}"
    p.write_text(s.replace(old, new, count))


# ---------------------------------------------------------------- common.py
p = Path("src/common.py")
s = p.read_text()
if "GROUNDED_FIELDS" in s:
    print("already patched")
    raise SystemExit
a = s.index("def canon_args(")
b = s.index("# ----------------------------------------------------------------------------- answer consistency")
new_block = '''# Fields the teacher sometimes invents (a title the user never gave, a date resolved from "tomorrow").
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


'''
p.write_text(s[:a] + new_block + s[b:])

# ---------------------------------------------------------------- rewards.py
p = Path("src/rewards.py")
s = p.read_text()
a = s.index("def _arg_score(")
b = s.index("def reward_efficiency(")
new_block = '''def _arg_score(pred_calls: list[dict], gold_calls: list[dict], query: str | None = None) -> float:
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


'''
p.write_text(s[:a] + new_block + s[b:])

# ---------------------------------------------------------------- eval.py
sub("src/eval.py",
    "def classify_first_turn(pred: dict, gold_calls: list[dict], tools_available: list[str]) -> str:",
    "def classify_first_turn(pred: dict, gold_calls: list[dict], tools_available: list[str], query: str | None = None) -> str:")
sub("src/eval.py",
    '    if sorted(map(canon_call, pred["calls"])) != sorted(map(canon_call, gold_calls)):',
    '    gold_by_name = {c["name"]: c["arguments"] for c in gold_calls}\n'
    '    pred_c = sorted(canon_call(c, gold_by_name.get(c["name"]), query) for c in pred["calls"])\n'
    '    gold_c = sorted(canon_call(c, c["arguments"], query) for c in gold_calls)\n'
    '    if pred_c != gold_c:')
sub("src/eval.py",
    'label = classify_first_turn(pred, gold, ex["tools_available"])',
    'label = classify_first_turn(pred, gold, ex["tools_available"], ex.get("query"))')

rescore = '''
def cmd_rescore(args) -> None:
    # Recompute first-turn metrics from the saved model outputs with the current matching rules (CPU only).
    import shutil

    for path in args.files:
        path = Path(path)
        d = json.loads(path.read_text())
        bak = path.with_name(path.name + ".strict.bak")
        if not bak.exists():
            shutil.copy(path, bak)
        gold = {r["id"]: r for r in read_jsonl(Path(args.data_dir) / f"{d['split']}.jsonl")}
        per = d["per_example"]
        for rec in per:
            rec.update(first_turn_scores(rec["output"], gold[rec["id"]]))
        summary = {}
        for m in METRICS:
            xs = [p[m] for p in per if m in p]
            if xs:
                mean, lo, hi = bootstrap_ci(xs)
                summary[m] = {"mean": mean, "ci95": [lo, hi], "n": len(xs)}
        summary["failures"] = dict(collections.Counter(p["failure"] for p in per))
        summary["by_category"] = {c: {m: sum(p[m] for p in per if p["category"] == c and m in p) /
                                      max(1, sum(1 for p in per if p["category"] == c and m in p)) for m in METRICS}
                                  for c in sorted({p["category"] for p in per})}
        if "injection" in d.get("summary", {}):
            summary["injection"] = d["summary"]["injection"]
        d["summary"] = summary
        path.write_text(json.dumps(d, indent=1))
        print(path.name, {m: round(summary[m]["mean"], 3) for m in METRICS if m in summary}, summary["failures"])

'''
sub("src/eval.py", "\ndef main():\n", rescore + "\ndef main():\n")
sub("src/eval.py", '    t = sub.add_parser("table")\n',
    '    rs = sub.add_parser("rescore")\n    rs.add_argument("files", nargs="+")\n    rs.add_argument("--data_dir", default="data")\n    t = sub.add_parser("table")\n')
sub("src/eval.py",
    '{"run": cmd_run, "compare": cmd_compare, "table": cmd_table}[a.cmd](a)',
    '{"run": cmd_run, "compare": cmd_compare, "table": cmd_table, "rescore": cmd_rescore}[a.cmd](a)')
print("patched common.py, rewards.py, eval.py")
