# Makes the agent's repair message say WHICH argument is wrong, and adds src/repair_failed.py
# (re-runs only the examples that failed before). Run once from the repo root: python patch_repair.py
from pathlib import Path

p = Path("src/agent.py")
s = p.read_text()
if "Fill in every required argument" in s:
    print("agent.py already patched")
else:
    old1 = '                errors.append(f"{kind}: {c.get(\'name\')}")'
    new1 = ('                if kind == "bad_args":\n'
            '                    detail = execute(c)[1].get("error", kind)\n'
            '                else:\n'
            '                    detail = f"unknown tool, available: {sorted(names)}"\n'
            '                errors.append(f"{c.get(\'name\')}: {detail}")')
    old2 = '"Reply with a corrected <tool_call> or answer directly.")'
    new2 = ('"Fill in every required argument using values from the user\'s request. "\n'
            '               "Reply with a corrected <tool_call> (repeat all the calls, not only the failed one) or answer directly.")')
    assert old1 in s and old2 in s, "anchors not found in src/agent.py"
    p.write_text(s.replace(old1, new1, 1).replace(old2, new2, 1))
    print("patched src/agent.py")

Path("src/repair_failed.py").write_text(r'''# Re-run the agent WITH repair only on examples that failed in a previous eval file (fast).
# Valid because repair only triggers after an error, so examples that succeeded cannot change.
#   python -m src.repair_failed --prev outputs/eval/sft_s0_repair_test_heldout_tools.json \
#       --model Qwen/Qwen2.5-0.5B-Instruct --adapter outputs/sft_s0
import argparse
import json
from pathlib import Path

from .agent import run_agent
from .common import read_jsonl
from .eval import episode_success
from .hf_utils import HFGenerator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prev", required=True, help="eval JSON that has task_success (agent loop was run)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", action="append", default=[])
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--dtype", default="fp16")
    ap.add_argument("--max_steps", type=int, default=4)
    ap.add_argument("--show", type=int, default=3, help="print this many repair transcripts")
    a = ap.parse_args()

    prev = json.loads(Path(a.prev).read_text())
    rows = {r["id"]: r for r in read_jsonl(Path(a.data_dir) / f"{prev['split']}.jsonl")}
    per = prev["per_example"]
    failed = [e for e in per if e.get("task_success") == 0]
    gen = HFGenerator(a.model, adapters=a.adapter, dtype=a.dtype)
    recovered, shown = 0, 0
    for e in failed:
        r = rows[e["id"]]
        st = run_agent(lambda m, s: gen.generate_one(m, s, max_new_tokens=256), r["query"], r["tools_available"],
                       max_steps=a.max_steps, max_retries=1)
        ok = episode_success(st, r)
        recovered += ok
        if shown < a.show:
            shown += 1
            outs = [t["output"] for t in st["trace"] if t["node"] == "model"]
            msgs = [t["message"] for t in st["trace"] if t["node"] == "repair"]
            print("Q:", r["query"][:160])
            print("  first output :", outs[0].replace(chr(10), " ")[:200])
            print("  repair prompt:", msgs[0][:240] if msgs else "(repair node never ran)")
            if len(outs) > 1:
                print("  second output:", outs[1].replace(chr(10), " ")[:200])
            print("  recovered:", bool(ok), chr(10))
    n = len(per)
    base_ok = sum(e.get("task_success", 0) for e in per)
    print(f"{prev['name']}: task_success {base_ok}/{n} = {base_ok / n:.3f} -> {(base_ok + recovered) / n:.3f}"
          f"  ({recovered} of {len(failed)} failed examples recovered)")


if __name__ == "__main__":
    main()
''')
print("wrote src/repair_failed.py")
