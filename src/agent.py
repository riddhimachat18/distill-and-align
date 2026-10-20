"""LangGraph tool-calling agent:  model -> parse -> (execute -> model)* -> final, with a repair node.

The agent is model-agnostic: pass `generate_fn(messages, tool_schemas) -> str`.
Features: max-steps limit, Pydantic validation of every call, one repair/retry on schema errors, structured trace.
"""
from __future__ import annotations

import json
import time
from typing import Callable, TypedDict

from langgraph.graph import END, StateGraph

from .common import SYSTEM_PROMPT, parse_output
from .tools import execute, get_schemas, result_to_message, validate_call

GenerateFn = Callable[[list, list], str]


class AgentState(TypedDict, total=False):
    messages: list
    schemas: list
    step: int            # completed tool-execution rounds
    retries: int
    calls: list
    errors: list
    text: str
    status: str          # ok | invalid | max_steps
    final: str
    trace: list
    tool_log: list       # [{"call":..., "ok":..., "result":...}]


def build_agent(generate_fn: GenerateFn, max_steps: int = 4, max_retries: int = 1,
                result_hook: Callable[[str, str], str] | None = None):
    def log(state, kind, **kw):
        return state.get("trace", []) + [{"t": round(time.time(), 3), "node": kind, **kw}]

    def model_node(state: AgentState):
        text = generate_fn(state["messages"], state["schemas"])
        msgs = state["messages"] + [{"role": "assistant", "content": text}]
        return {"messages": msgs, "text": text, "trace": log(state, "model", output=text)}

    def parse_node(state: AgentState):
        p = parse_output(state["text"])
        errors = list(p["errors"])
        valid = []
        names = {s["function"]["name"] for s in state["schemas"]}
        for c in p["calls"]:
            ok, kind = validate_call(c)
            if not ok:
                errors.append(f"{kind}: {c.get('name')}")
            elif c["name"] not in names:
                errors.append(f"tool_not_available: {c['name']}")
            else:
                valid.append(c)
        return {"calls": valid, "errors": errors, "text": p["text"], "trace": log(state, "parse", calls=valid, errors=errors)}

    def route(state: AgentState) -> str:
        if state["errors"]:
            return "repair" if state.get("retries", 0) < max_retries else "final"
        if state["calls"]:
            return "execute" if state.get("step", 0) < max_steps else "final"
        return "final"

    def repair_node(state: AgentState):
        msg = ("Your last reply contained an invalid tool call: " + "; ".join(state["errors"]) +
               ". Use only the available tools with arguments matching their schema. "
               "Reply with a corrected <tool_call> or answer directly.")
        return {"messages": state["messages"] + [{"role": "user", "content": msg}],
                "retries": state.get("retries", 0) + 1, "trace": log(state, "repair", message=msg)}

    def execute_node(state: AgentState):
        msgs, tlog = list(state["messages"]), list(state.get("tool_log", []))
        for c in state["calls"]:
            ok, res = execute(c)
            content = result_to_message(res)
            if result_hook:
                content = result_hook(c["name"], content)
            msgs.append({"role": "tool", "content": content})
            tlog.append({"call": c, "ok": ok, "result": res})
        return {"messages": msgs, "step": state.get("step", 0) + 1, "tool_log": tlog,
                "trace": log(state, "execute", n_calls=len(state["calls"]))}

    def final_node(state: AgentState):
        if state["errors"]:
            status = "invalid"
        elif state["calls"]:
            status = "max_steps"
        else:
            status = "ok"
        return {"status": status, "final": state["text"] if status == "ok" else "",
                "trace": log(state, "final", status=status)}

    g = StateGraph(AgentState)
    g.add_node("model", model_node)
    g.add_node("parse", parse_node)
    g.add_node("repair", repair_node)
    g.add_node("execute", execute_node)
    g.add_node("final", final_node)
    g.set_entry_point("model")
    g.add_edge("model", "parse")
    g.add_conditional_edges("parse", route, {"repair": "repair", "execute": "execute", "final": "final"})
    g.add_edge("repair", "model")
    g.add_edge("execute", "model")
    g.add_edge("final", END)
    return g.compile()


def run_agent(generate_fn: GenerateFn, query: str, tool_names: list[str], max_steps: int = 4,
              max_retries: int = 1, result_hook=None, extra_schemas: list | None = None) -> AgentState:
    app = build_agent(generate_fn, max_steps, max_retries, result_hook)
    init: AgentState = {
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": query}],
        "schemas": get_schemas(tool_names) + (extra_schemas or []),
        "step": 0, "retries": 0, "trace": [], "tool_log": [], "calls": [], "errors": [], "text": "",
    }
    return app.invoke(init, config={"recursion_limit": 6 * (max_steps + max_retries + 2)})


if __name__ == "__main__":  # tiny CLI demo with a local model
    import argparse

    from .hf_utils import HFGenerator

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", action="append", default=[])
    ap.add_argument("--query", required=True)
    ap.add_argument("--tools", default="calculator,get_weather,unit_convert,search_docs")
    a = ap.parse_args()
    gen = HFGenerator(a.model, adapters=a.adapter)
    out = run_agent(lambda m, s: gen.generate_one(m, s, max_new_tokens=256), a.query, a.tools.split(","))
    print(json.dumps({k: out[k] for k in ("status", "final", "tool_log", "trace")}, indent=2, default=str))
