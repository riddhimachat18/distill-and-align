# Distill-and-Align: small tool-calling agent LM

Distill tool calling from Qwen2.5-3B-Instruct into Qwen2.5-0.5B-Instruct, improve with LoRA SFT / KD / GRPO
(verifiable rewards), a fused Triton RMSNorm kernel, and a LangGraph agent served on Kubernetes/OpenShift.

**Research question:** does GRPO after distillation beat GRPO after plain SFT for small-model tool calling,
and how does each stage generalise to tools never seen in training (`test_heldout_tools`)?

## What needs a GPU
Needs a GPU (free Colab/Kaggle T4 is fine): `gen_data`, `train_sft`, `train_kd`, `train_grpo`, `eval run`,
`kernels` (CUDA + Triton). CPU only: `pytest tests/ --ignore=tests/test_triton_rmsnorm.py`, `export`, `serve`.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip freeze > requirements.lock.txt          # commit this once it works (versions are ranges until then)
python -c "import triton; print(triton.__version__)"
wandb login                                  # optional; otherwise pass --report_to none / tensorboard
pytest                                       # CPU tests (GPU kernel test skips itself without CUDA)
```
Colab: `!git clone <your repo> && cd distill-and-align && pip install -r requirements.txt`, then run commands with `!python -m ...`.
T4 has no bf16: everything defaults to `--precision fp16` (student weights stay fp32, fp16 autocast).

## Repo map
| file | role |
|---|---|
| `src/tools.py` | 10 mock tools, Pydantic arg models, schemas. **Seen (7):** calculator, unit_convert, get_weather, search_docs, create_event, get_stock_price, todo_add. **Held out (3):** translate_word, currency_convert, get_time |
| `src/gen_data.py` | teacher query + trajectory generation, validator/filter, dedup, splits, data card |
| `src/train_sft.py` / `train_kd.py` | LoRA SFT / own KD loss (`kd_loss`), completion-only loss |
| `src/rewards.py`, `judge.py`, `train_grpo.py` | rule rewards, optional LLM-judge (RLAIF), TRL GRPO |
| `src/eval.py` | metrics, failure taxonomy, injection test, bootstrap CI, paired bootstrap, McNemar, results table |
| `src/agent.py` | LangGraph agent (max steps, validation, repair node, trace) |
| `src/kernels/` | Triton RMSNorm, benchmark, patching |
| `src/export.py`, `serve/` | merge adapters, FastAPI server, Dockerfile, K8s + OpenShift manifests |

## Run it stage by stage (all commands from the repo root)
**1. Data** (resumable; ~6.6k planned items, expect a 40-60% acceptance rate; a 3B teacher on a T4 takes a few hours, so
run in several sessions or lower `--n`):
```bash
python -m src.gen_data --n 6000 --heldout_n 600
cat data/data_card.json        # counts, rejection reasons, tool split -> paste into README "Data card"
python -m src.gen_data --finalize_only    # re-split/re-dedup without regenerating
```
Splits: `train` 70% / `rl` 10% / `val` 10% / `test_seen` 10% (seen tools) and `test_heldout_tools` (training never shows those tool schemas).

**2. Baselines**
```bash
python -m src.eval run --model Qwen/Qwen2.5-0.5B-Instruct --name base    --split test_seen
python -m src.eval run --model Qwen/Qwen2.5-0.5B-Instruct --name base    --split test_heldout_tools
python -m src.eval run --model Qwen/Qwen2.5-3B-Instruct   --name teacher --split test_seen
python -m src.eval run --model Qwen/Qwen2.5-3B-Instruct   --name teacher --split test_heldout_tools
```
Add `--skip_agent` for fast first-turn-only metrics, `--repair` to enable the agent retry node, `--injection` for the
prompt-injection test, `--save_traces` to dump agent traces for failure analysis. Results: `outputs/eval/<name>_<split>.json`.

**3. LoRA SFT** `python -m src.train_sft --out outputs/sft_s0 --seed 0` (prints and stores trainable-param fraction in `train_info.json`).
Name seeds `_s0 _s1 _s2` so `eval table` aggregates mean ± std.

**4. Distillation** `python -m src.train_kd --out outputs/kd_s0 --seed 0 --T 2 --kd_alpha 0.5` (`--kd_alpha 1.0` = SFT control).
Note: the eval loss logged during KD training is the mixed KD loss, not comparable with SFT eval loss; compare via `src.eval`.

**5. GRPO** (research question)
```bash
python -m src.train_grpo --init_adapter outputs/sft_s0 --out outputs/sft_grpo_s0
python -m src.train_grpo --init_adapter outputs/kd_s0  --out outputs/kd_grpo_s0
python -m src.train_grpo --init_adapter outputs/sft_s0 --judge --out outputs/rlaif_s0   # optional RLAIF
```
Watch `reward`, `reward_std` (near 0 => no learning signal), `kl`, completion length and the logged completions.
Evaluate a chained model with both adapters in order:
`python -m src.eval run --model Qwen/Qwen2.5-0.5B-Instruct --adapter outputs/kd_s0 --adapter outputs/kd_grpo_s0 --name kd_grpo_s0 --split test_seen`

**6. Triton**
```bash
pytest tests/test_triton_rmsnorm.py -v
python -m src.kernels.bench_rmsnorm                 # CSV + PNG in outputs/triton/
python -m src.kernels.bench_rmsnorm --e2e           # tokens/sec with the kernel patched in (report honestly if small)
```

**7. Comparison + statistics**
```bash
python -m src.eval table outputs/eval/*.json | tee outputs/results_table.md
python -m src.eval compare outputs/eval/kd_grpo_s0_test_heldout_tools.json outputs/eval/sft_grpo_s0_test_heldout_tools.json --metric task_success
```
Don't claim a win that is within the CI / McNemar noise.

**One command for everything:** `bash scripts/run_pipeline.sh` (3 seeds) and `bash scripts/run_ablations.sh`.

**8. Export + deploy** (details and exact commands in `serve/DEPLOY.md`)
```bash
python -m src.export --adapter outputs/kd_s0 --adapter outputs/kd_grpo_s0 --out export/model
docker build -f serve/Dockerfile -t distill-align:latest .
```

## Metrics
valid_call (parses + schema-valid), tool_acc (right tool set, or correctly none), arg_exact (all args equal gold after
canonicalisation/defaults), task_success (agent loop: correct tools, tools succeed, final answer contains every tool value).
Failure labels: malformed_json, hallucinated_tool, bad_args, wrong_tool, wrong_args, unneeded_call, missed_call.

## Design decisions / limitations (put these in the report)
- Trajectories are one parallel tool round then a final answer; "gold" first-turn calls are the teacher's validated calls (and must match the intended tool set), so gold args inherit teacher errors.
- GRPO rewards the first assistant turn only (the tool-call/clarify decision); the final-answer turn is not RL-trained.
- RLAIF judge scores the first-turn reply (plus the real tool results), not a multi-turn rollout.
- GRPO runs on a fresh LoRA over the merged SFT/KD model; always evaluate/export with the adapter chain in order.
- TRL/PEFT/Transformers APIs drift: config kwargs unsupported by your installed version are dropped with a warning (`filter_kwargs`); check those warnings.
- Reward hacking to look for: always emitting a minimal valid call (blocked by tool/args rewards and no-tool examples) and over-calling tools (efficiency penalty).

## Seeds / data card / results
Fill in after running: seeds table (0,1,2), `data/data_card.json`, `outputs/results_table.md`, W&B links, known issues.
