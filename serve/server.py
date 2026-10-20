"""FastAPI service: /health, /generate, /agent/run. Config via env (see k8s/configmap.yaml)."""
import os
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_DIR = os.getenv("MODEL_DIR", "/app/model")
DTYPE = os.getenv("DTYPE", "fp32")  # CPU: fp32 is fastest/safest for a 0.5B model
MAX_STEPS = int(os.getenv("MAX_STEPS", "4"))
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "192"))
NUM_THREADS = int(os.getenv("NUM_THREADS", "2"))

state: dict = {}
lock = threading.Lock()  # one generation at a time per replica


@asynccontextmanager
async def lifespan(app: FastAPI):
    import torch

    from src.hf_utils import HFGenerator

    torch.set_num_threads(NUM_THREADS)
    state["gen"] = HFGenerator(MODEL_DIR, dtype=DTYPE, device="cpu")
    yield


app = FastAPI(title="distill-and-align", lifespan=lifespan)


class GenerateReq(BaseModel):
    messages: list[dict]
    tools: list[str] = []
    max_new_tokens: int = Field(default=MAX_NEW_TOKENS, le=512)


class AgentReq(BaseModel):
    query: str
    tools: list[str] = ["calculator", "get_weather", "unit_convert", "search_docs"]
    max_steps: int = Field(default=MAX_STEPS, le=8)


@app.get("/health")
def health():
    return {"status": "ok" if "gen" in state else "loading"}


@app.post("/generate")
def generate(req: GenerateReq):
    from src.tools import TOOLS, get_schemas

    if any(t not in TOOLS for t in req.tools):
        raise HTTPException(400, "unknown tool")
    with lock:
        text = state["gen"].generate_one(req.messages, get_schemas(req.tools), max_new_tokens=req.max_new_tokens)
    return {"text": text}


@app.post("/agent/run")
def agent_run(req: AgentReq):
    from src.agent import run_agent
    from src.tools import TOOLS

    if any(t not in TOOLS for t in req.tools):
        raise HTTPException(400, "unknown tool")
    with lock:
        out = run_agent(lambda m, s: state["gen"].generate_one(m, s, max_new_tokens=MAX_NEW_TOKENS),
                        req.query, req.tools, max_steps=req.max_steps)
    return {"status": out["status"], "final": out["final"], "tool_log": out["tool_log"], "trace": out["trace"]}
