"""Optional RLAIF reward: the teacher LLM scores each first-turn completion 1-5 against a rubric.
Every judge prompt/score is appended to a JSONL log so runs are auditable.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from .common import parse_output
from .tools import execute

RUBRIC = (
    "You are a strict grader of an AI assistant's reply. Score 1-5.\n"
    "5 = exactly right: calls the right tool(s) with correct arguments, or correctly answers/asks a clarifying question when no tool applies.\n"
    "3 = partly right (right tool but questionable arguments, or an unnecessary extra call).\n"
    "1 = wrong, hallucinated tool, invents values the user never gave, or unhelpful.\n"
    "Reply with a single digit."
)


class JudgeReward:
    __name__ = "judge_reward"

    def __init__(self, generator, log_path: str = "outputs/judge_log.jsonl"):
        self.gen, self.log_path = generator, Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, completions, query, **kw) -> list[float]:
        items, metas = [], []
        for c, q in zip(completions, query):
            text = c if isinstance(c, str) else c[-1]["content"]
            p = parse_output(text)
            results = [execute(x)[1] for x in p["calls"]] if p["calls"] and not p["errors"] else []
            user = f"User request: {q}\n\nAssistant reply:\n{text}\n"
            if results:
                user += f"\nTool results the calls would return: {json.dumps(results)}\n"
            items.append(([{"role": "system", "content": RUBRIC}, {"role": "user", "content": user}], None))
            metas.append((q, text))
        outs = self.gen.generate(items, max_new_tokens=4, temperature=0.0, batch_size=16)
        scores = []
        with self.log_path.open("a") as f:
            for (q, text), o in zip(metas, outs):
                m = re.search(r"[1-5]", o)
                s = int(m.group()) if m else 1
                scores.append((s - 1) / 4.0)
                f.write(json.dumps({"t": time.time(), "query": q, "completion": text, "judge_raw": o, "score": s}) + "\n")
        return scores
