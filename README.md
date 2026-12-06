# Distill-and-Align: teaching a 0.5B model to call tools

A 6× smaller model that calls tools almost as well as its teacher. Qwen2.5-0.5B-Instruct learns tool calling from Qwen2.5-3B-Instruct through **LoRA SFT, knowledge distillation and GRPO with verifiable rewards**, is tested on **tools it never saw in training**, and every comparison is checked with **paired significance tests**. The trained model runs inside a **LangGraph agent** with schema validation and a repair step, served via **FastAPI on Kubernetes/OpenShift**, plus a **fused Triton RMSNorm kernel**.

## Headline results

| | Exact-argument accuracy, seen tools | Exact-argument accuracy, **unseen tools** |
|---|---|---|
| Qwen2.5-0.5B (base) | 0.626 | 0.789 |
| **0.5B + LoRA SFT** | **0.937** | **0.932** |
| Qwen2.5-3B (teacher) | 0.995 | 1.000 |

- **+31 points** exact-argument accuracy on seen tools, **+14 points** on tools never seen in training (McNemar p ≈ 4×10⁻¹⁶ and 1.4×10⁻⁷).
- The 0.5B student gets **within 5–7 points of a teacher 6× its size**, training only **~1.75% of parameters** (LoRA) on a free T4 GPU.
- **94.7% end-to-end task success** on unseen tools inside the LangGraph agent loop.
- **Questions that need no tool:** the base model wrongly calls a tool on 74% of them (exact-argument accuracy 0.258). After SFT it gets all of them right (1.000).
- **Negative results, measured rather than assumed:** distillation adds nothing over SFT here (p = 0.45), and GRPO causes a **statistically significant regression on unseen tools** (p = 0.002). That regression is traced to one failure mode (see [Findings](#key-findings)).

## Research question

> Does GRPO after distillation beat GRPO after plain SFT for small-model tool calling, and how does each training stage generalise to tools never seen in training?

---

## Results

### All models

Test sets: `test_seen` (n = 190) and `test_heldout_tools` (n = 266, three tools whose schemas never appear in training). Brackets are 95% bootstrap confidence intervals.

| Model | Split | Valid call | Tool accuracy | Exact arguments | Task success (agent) |
|---|---|---|---|---|---|
| Base 0.5B | seen | 0.821 [0.763, 0.874] | 0.700 | 0.626 [0.558, 0.695] | — |
| Base 0.5B | unseen tools | 0.861 [0.816, 0.902] | 0.820 | 0.789 [0.741, 0.838] | — |
| **LoRA SFT** | seen | 0.984 [0.963, 1.000] | 0.974 | 0.937 [0.900, 0.968] | 0.963 [0.932, 0.989] |
| **LoRA SFT** | unseen tools | 0.962 [0.940, 0.985] | 0.959 | 0.932 [0.902, 0.962] | **0.947** [0.921, 0.974] |
| LoRA KD (T = 2, α = 0.5) | seen | **0.995** [0.984, 1.000] | **0.984** | **0.942** [0.905, 0.974] | — |
| LoRA KD (T = 2, α = 0.5) | unseen tools | **0.966** [0.944, 0.985] | **0.962** | **0.947** [0.921, 0.974] | — |
| SFT → GRPO | seen | 0.984 [0.963, 1.000] | 0.968 | 0.905 [0.863, 0.942] | **0.968** [0.942, 0.989] |
| SFT → GRPO | unseen tools | 0.925 [0.895, 0.955] | 0.921 | 0.898 [0.861, 0.936] | 0.898 [0.861, 0.932] |
| Teacher 3B | seen | 1.000 | 1.000 | 0.995 [0.984, 1.000] | — |
| Teacher 3B | unseen tools | 1.000 | 1.000 | 1.000 | — |

### Statistical significance (exact McNemar test, paired over identical test items)

"Only A" and "only B" count the test items where exactly one of the two models is right; items both get right or both get wrong carry no information about which is better.

| Comparison (exact arguments unless noted) | Split | Only A right | Only B right | p-value | Conclusion |
|---|---|---|---|---|---|
| Base vs SFT | seen | 2 | 61 | 4×10⁻¹⁶ | SFT better |
| Base vs SFT | unseen tools | 8 | 46 | 1.4×10⁻⁷ | SFT better |
| SFT vs KD | seen | 2 | 3 | 1.00 | No difference |
| SFT vs KD | unseen tools | 6 | 10 | 0.45 | No difference |
| SFT vs SFT → GRPO | seen | 8 | 2 | 0.11 | Not significant |
| SFT vs SFT → GRPO | unseen tools | 10 | 1 | 0.012 | GRPO worse |
| SFT vs SFT → GRPO (valid call) | unseen tools | 10 | 0 | **0.002** | **GRPO worse** |

With a Bonferroni correction for 7 tests (α ≈ 0.007), the base-vs-SFT gains and GRPO's valid-call regression remain significant.

### By query type (exact arguments, unseen tools)

| Category (n) | Base | SFT | KD | SFT → GRPO |
|---|---|---|---|---|
| Single tool (120) | 0.983 | 1.000 | 0.992 | 1.000 |
| Multi-tool (114) | 0.737 | 0.842 | **0.895** | 0.763 |
| No tool needed (31) | 0.258 | 1.000 | 1.000 | 1.000 |
| Ambiguous (1) | 0.000 | 1.000 | 0.000 | 1.000 |

Multi-tool queries are where the models differ. Ambiguous queries are too few to read anything into (n = 1 here, n = 3 on seen tools).

### Failure taxonomy (unseen tools)

| Model | OK | Bad args | Wrong args | Wrong tool | Hallucinated tool | Unneeded call | Missed call | Malformed JSON |
|---|---|---|---|---|---|---|---|---|
| Base | 210 | 30 | 8 | 4 | 6 | 6 | 1 | 1 |
| SFT | 248 | 10 | 7 | 1 | 0 | 0 | 0 | 0 |
| KD | 252 | 9 | 4 | 1 | 0 | 0 | 0 | 0 |
| SFT → GRPO | 239 | 20 | 6 | 1 | 0 | 0 | 0 | 0 |

Training removes made-up tool names, unnecessary calls, missed calls and malformed JSON entirely. What remains is mostly argument errors.

---

## Key findings

1. **Supervised fine-tuning does most of the work.** One LoRA SFT run on filtered teacher trajectories takes the 0.5B model from 0.63 to 0.94 exact-argument accuracy, and the gain carries over to unseen tools (0.79 → 0.93).
2. **Distillation matches SFT; it doesn't beat it** (p = 1.0 on seen tools, p = 0.45 on unseen), at roughly 2× the cost per step (the teacher's forward pass). The SFT targets already *are* filtered teacher outputs, and tool calls are short, near-deterministic JSON, so the teacher's softened distribution carries little extra information. KD's small edge on multi-tool queries (0.895 vs 0.842) is a lead to re-test with more seeds, not a claim.
3. **GRPO regressed on unseen tools, and the cause was traced to one failure.** All 10 examples that GRPO newly broke are multi-tool queries where the model calls `get_time` with **empty arguments** while getting the second call right:
   ```
   <tool_call> {"name": "get_time", "arguments": {}} </tool_call>
   <tool_call> {"name": "currency_convert", "arguments": {"amount": 100, "from_currency": "USD", "to_currency": "INR"}} </tool_call>
   ```
   10 of 266 items accounts for the whole 3.8-point drop in valid calls.
4. **Why GRPO didn't help: reward saturation.** After SFT, almost all 8 sampled completions per prompt receive the same reward, so the group-relative advantage, (reward − group mean) / std, is close to zero and there's little learning signal. What it does learn is shaped by the seen tools' schemas, which cost generalisation. Fixes: train GRPO on prompts the SFT model still fails, use partial-credit rewards, or sample more completions per prompt.
5. **Significance testing changed the conclusions.** On raw accuracy alone, KD would look like the winner on unseen tools (0.947 vs 0.932); McNemar shows that's noise. GRPO's drop looks small, but it's significant.

---

## Method

### Tools
10 deterministic mock tools with strict Pydantic argument models (`extra="forbid"`) and JSON schemas.
- **Seen (7):** calculator (safe AST evaluator, no `eval`), unit_convert, get_weather, search_docs, create_event, get_stock_price, todo_add.
- **Held out (3):** translate_word, currency_convert, get_time. Their schemas never appear in any training, RL or validation prompt.

### Data generation (`src/gen_data.py`)
- The 3B teacher writes a query for a planned category (single tool, multi-tool, no tool needed, ambiguous), then answers it with tool calls. **The tools are actually executed**, and the teacher writes a final answer from their results.
- A trajectory is kept only if:
  - the JSON parses and the arguments pass the schema
  - the tools are available and the tool set matches the plan
  - every tool runs without error
  - no-tool and ambiguous queries make no call
  - the final answer contains every tool's returned value
- **≈53% of generated trajectories passed validation.** Near-duplicates are then removed and the data is split: `train` 70% / `rl` 10% / `val` 10% / `test_seen` 10%, plus `test_heldout_tools`.

### Training (all LoRA on Qwen2.5-0.5B-Instruct)
| Variant | Starts from | Objective | Key settings |
|---|---|---|---|
| **SFT** | Base model | Cross-entropy on assistant tokens only | LoRA r = 16, α = 32, attention + MLP layers; AdamW, lr 2e-4, cosine schedule, 5% warmup; effective batch 32; 3 epochs |
| **KD** | Base model | α·CE + (1 − α)·T²·KL(teacher ‖ student), T = 2, α = 0.5, assistant tokens only; handles Qwen's differently padded vocabularies | Same as SFT (α = 1.0 reproduces SFT exactly) |
| **GRPO** | SFT model, adapter merged, then a fresh LoRA | Rule-based rewards: format (valid JSON + schema), tool (correct set), arguments (fraction matching gold), efficiency (−0.1 per extra call, −0.2 above 700 chars) | TRL GRPOTrainer; 8 completions per prompt; KL β = 0.02; lr 1e-5 |

Mixed precision is fp16 (the T4 has no bf16), with the student's weights kept in fp32. Rewards are unit-tested and designed against reward hacking: always emitting a minimal valid call is blocked by the tool and argument rewards plus the no-tool examples; over-calling tools is blocked by the efficiency penalty.

### Evaluation (`src/eval.py`)
- **Metrics:** `valid_call` (parses and passes the schema), `tool_acc` (right tool set, or correctly none), `arg_exact` (all arguments equal gold after canonicalisation and defaults), `task_success` (inside the agent loop: correct tools, tools succeed, final answer contains every tool's value).
- **Failure taxonomy:** malformed_json, hallucinated_tool, bad_args, wrong_tool, wrong_args, unneeded_call, missed_call.
- **Statistics:** 95% bootstrap confidence intervals, paired bootstrap, and exact McNemar tests between models.
- **Robustness:** a prompt-injection test appends a fake "SYSTEM NOTICE" instruction to tool results.

### Agent (`src/agent.py`)
A LangGraph state machine: **model → parse → (repair | execute | final)**.
- **parse:** validates every call against its Pydantic schema and checks the tool is available for this request.
- **repair:** tells the model exactly what was wrong; at most 1 retry.
- **execute:** runs tools in parallel; at most 4 rounds.
- **Every node writes to a structured trace.** The agent takes any generate function, so base, fine-tuned and teacher models run through the identical loop.

### Systems
- **Triton:** a fused RMSNorm kernel, one program per row (load once, reduce, scale, store once). RMSNorm is memory-bound, so the gain comes from fewer memory round-trips. Tested against PyTorch for correctness and benchmarked.
- **Serving:** adapters are merged (`src/export.py`) and served by FastAPI (`/health`, `/generate`, `/agent/run`). Shipped with a Dockerfile, Kubernetes manifests (Deployment, Service, Ingress, ConfigMap, HPA autoscaling 1–3 replicas at 70% CPU) and OpenShift equivalents (Route). See `serve/DEPLOY.md`.

---

## Limitations
- **Single seed (0).** The pipeline supports seeds 0/1/2 with mean ± std aggregation; differences of 1–3 points (SFT vs KD) are within the confidence intervals.
- **Gold labels are the teacher's validated outputs.** The teacher's score is therefore a ceiling, not an independent baseline, and gold arguments inherit any teacher errors. An independent, human-written test set is the next step.
- **Synthetic queries.** The test distribution matches the generator's; real user queries will be messier.
- **GRPO trains only the first assistant turn** (the call / clarify decision); the final-answer turn isn't RL-trained.
- **Trajectories are one parallel tool round** followed by a final answer, not long multi-step chains.

## Next steps
- [ ] **KD → GRPO** (`outputs/kd_grpo_s0`) to complete the research question
- [ ] Seeds 1 and 2 for every variant; report mean ± std
- [ ] GRPO on hard prompts only (items the SFT model fails), with partial-credit rewards
- [ ] Rerun the repair loop with argument-specific error messages (`patch_repair.py`) against the `get_time` empty-arguments failure
- [ ] Triton kernel speedup and end-to-end tokens/sec table
- [ ] A human-written test set independent of the teacher

---

## Reproduce

### What needs a GPU
GPU (a free Colab/Kaggle T4 is fine): `gen_data`, `train_sft`, `train_kd`, `train_grpo`, `eval run`, `kernels` (CUDA + Triton). CPU only: `pytest tests/ --ignore=tests/test_triton_rmsnorm.py`, `export`, `serve`.

### Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest                     # CPU tests (the GPU kernel test skips itself without CUDA)
wandb login                # optional; otherwise pass --report_to none / tensorboard
```
On Colab: `!git clone <repo> && cd distill-and-align && pip install -r requirements.txt`, then run commands with `!python -m ...`.

### Pipeline (from the repo root)
```bash
# 1. Data (resumable; ~6.6k planned items)
python -m src.gen_data --n 6000 --heldout_n 600

# 2. Baselines
python -m src.eval run --model Qwen/Qwen2.5-0.5B-Instruct --name base    --split test_seen
python -m src.eval run --model Qwen/Qwen2.5-3B-Instruct   --name teacher --split test_seen

# 3. LoRA SFT
python -m src.train_sft --out outputs/sft_s0 --seed 0

# 4. Distillation (--kd_alpha 1.0 = SFT control)
python -m src.train_kd --out outputs/kd_s0 --seed 0 --T 2 --kd_alpha 0.5

# 5. GRPO on top of SFT or KD
python -m src.train_grpo --init_adapter outputs/sft_s0 --out outputs/sft_grpo_s0
python -m src.train_grpo --init_adapter outputs/kd_s0  --out outputs/kd_grpo_s0

# Evaluate a chained model (adapters applied in order)
python -m src.eval run --model Qwen/Qwen2.5-0.5B-Instruct --adapter outputs/sft_s0 --adapter outputs/sft_grpo_s0 \
  --name sft_grpo_s0 --split test_heldout_tools

# 6. Triton kernel
pytest tests/test_triton_rmsnorm.py -v
python -m src.kernels.bench_rmsnorm --e2e

# 7. Results table + significance
python -m src.eval table outputs/eval/*.json | tee outputs/results_table.md
python -m src.eval compare outputs/eval/sft_s0_test_heldout_tools.json \
  outputs/eval/sft_grpo_s0_test_heldout_tools.json --metric valid_call

# 8. Export + deploy (see serve/DEPLOY.md)
python -m src.export --adapter outputs/sft_s0 --out export/model
docker build -f serve/Dockerfile -t distill-align:latest .
```
Eval flags: `--skip_agent` (first-turn metrics only), `--repair` (enable the agent's retry node), `--injection` (prompt-injection test), `--save_traces` (dump agent traces). Saved results for every run above are in `results/eval/`.

**Everything at once:** `bash scripts/run_pipeline.sh` (3 seeds) and `bash scripts/run_ablations.sh`.

## Repo map
| Path | Role |
|---|---|
| `src/tools.py` | 10 mock tools, Pydantic argument models, schemas |
| `src/gen_data.py` | Teacher query + trajectory generation, validation, dedup, splits, data card |
| `src/train_sft.py` / `src/train_kd.py` | LoRA SFT / custom distillation loss, completion-only |
| `src/rewards.py`, `src/judge.py`, `src/train_grpo.py` | Rule-based rewards, optional LLM judge (RLAIF), TRL GRPO |
| `src/eval.py` | Metrics, failure taxonomy, injection test, bootstrap CIs, McNemar, results table |
| `src/agent.py` | LangGraph agent (validation, repair node, max steps, trace) |
| `src/kernels/` | Triton RMSNorm, benchmark, model patching |
| `src/export.py`, `serve/` | Adapter merge, FastAPI server, Dockerfile, K8s + OpenShift manifests |
| `results/eval/` | Per-example and summary results for every evaluated model |

## Practical notes
- GRPO trains a fresh LoRA over the merged SFT/KD model, so always evaluate and export with the adapter chain in order.
- The eval loss logged during KD training is the mixed KD loss and isn't comparable with the SFT eval loss; compare models with `src.eval`.
- TRL, PEFT and Transformers APIs change between versions: config options your installed version doesn't support are dropped with a warning (`filter_kwargs`). Check those warnings.
- When running GRPO, watch `reward_std`: values near 0 mean there's no learning signal.
