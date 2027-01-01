# mac-llm-finetune

Scripts from the blog post **"Fine-tuning a 35B model on a Mac, explained for software developers"**: merging a published LoRA into a 4-bit MLX build, benchmarking it with paired tests, the experiments I threw away (FP16, DPO, GRPO), and the night-only coding SFT run on one Mac Studio (M1 Ultra, 64 GB).

These are working scripts from a one-week project, not a library. They are written for one model family (Qwen4-35B-A3B and its oQ4e-mtp MLX build) and one server (oMLX). Expect to read the code and adjust paths, model names and hyperparameters before running anything.

## Setup

- **Apple Silicon Mac** with a lot of unified memory. Everything here ran on 64 GB; a 35B MoE in 4 bit needs about 35 GB to serve and peaked at 48 GiB during training.
- **MLX** ([mlx](https://github.com/ml-explore/mlx)), **mlx-lm** and **mlx-vlm**. Training loads the model through mlx-vlm with oMLX's patched Qwen4 model code (`train/qwen4_train_common.py`).
- **[oMLX](https://github.com/jundot/omlx)** as the local OpenAI-compatible server. Every script that talks to a model uses it over HTTP:
  - `OMLX_BASE_URL` (default `http://127.0.0.1:8000`, oMLX's default port; the article uses 1234 because that is my port)
  - `OMLX_API_KEY` (sent as a bearer token; never stored in this repo)
  - `OMLX_LOG` (default `~/.omlx/logs/server.log`), read by the speed scripts for the MTP acceptance lines
  - `build_pi.py` and `train/qwen4_train_common.py` also import the `omlx` Python package (its oQ quantizer and model patches). With a Homebrew install it is found automatically; otherwise set `OMLX_SITE_PACKAGES`.
- **Docker** (I use [OrbStack](https://orbstack.dev)) for the SWE tasks. Each task runs in its own container with `--network none`. SWE-Gym images are amd64 and run emulated; the SWE-bench Verified mini images used by `swe_eval.py` are arm64. Images are several GB each, so disk space is the real limit.
- Python packages: `pip install -r requirements.txt` (grouped by part; install only what you need).

```bash
export OMLX_API_KEY=...            # your oMLX key
export OMLX_BASE_URL=http://127.0.0.1:8000

# smoke test: one short answer, thinking off
curl -s $OMLX_BASE_URL/v1/chat/completions \
  -H "Authorization: Bearer $OMLX_API_KEY" -H "Content-Type: application/json" -d '{
  "model": "Qwen4-35B-A3B-Pi-Agent-v4-oQ4e-mtp",
  "messages": [{"role": "user", "content": "Say OK"}],
  "max_tokens": 8,
  "chat_template_kwargs": {"enable_thinking": false}
}'
```

## Scripts by article section

### Step 1: someone else's patch, applied carefully

| Script | What it does |
|---|---|
| `hfrange.py` | Reads single tensors from Hugging Face safetensors shards with HTTP range requests (8-byte header length, JSON header, raw bytes). Repo and revision via `HF_BASE_REPO` / `HF_BASE_REV`. |
| `build_pi.py` | Merges the Pi-Agent LoRA into the 310 target tensors in FP32 (`W + alpha/r · B·A`), rounds to BF16, re-quantizes with oMLX's oQ quantizer and writes them into an APFS clone of the MLX build (`cp -c -R`). Writes an audit JSON with the relative change per tensor (the 1.004% check). |

```bash
cp -c -R models/Qwen4-35B-A3B-oQ4e-mtp models/Qwen4-35B-A3B-Pi-Agent-v4-oQ4e-mtp
python build_pi.py models/Qwen4-35B-A3B-Pi-Agent-v4-oQ4e-mtp pi_v4_peft base_index.json merge_audit.json
```

### Step 2: benchmarks

| Script | What it does |
|---|---|
| `evals/harness/gen.py` | Generates answers against the local API at temperature 0, thinking off, one JSONL line per item. Resumable. Suites: `bfcl`, `ifeval`, `humaneval`, `mbpp`, `math`, `gpqa`. `THINK=medium:4096` turns thinking on with a budget. |
| `evals/harness/grade.py` | Grades a run with the official graders: BFCL AST checker, IFEval strict, EvalPlus (HumanEval+/MBPP+), math-verify, GPQA answer letter. Writes `graded.json`. |
| `evals/harness/compare.py` | Pairs `runs/base` with `runs/pi`, prints the table with McNemar p-values, writes `summary.json`. |
| `evals/harness/code_grade.py` | Sanitizes and runs EvalPlus for one suite (called by `grade.py`). |
| `evals/harness/bfcl_shim.py` | Imports BFCL's checker without its provider SDK dependencies. |
| `evals/harness/gpqa_data.py` | GPQA-Diamond item construction with a fixed per-question answer shuffle (shared by `gen.py` and `grade.py`). |
| `bench.py` | Speed and tool-call smoke test: decode tok/s, prefill tok/s, MTP acceptance from the server log, ten small tool tasks. |

```bash
cd evals/harness
SUITES=bfcl,ifeval,humaneval,mbpp,math
python gen.py Qwen4-35B-A3B-Pi-Agent-v4-oQ4e-mtp runs/pi   $SUITES
python gen.py Qwen4-35B-A3B-oQ4e-mtp             runs/base $SUITES   # only one 35B model fits in RAM at a time
python grade.py runs/pi && python grade.py runs/base
python compare.py .                                # pairs runs/pi with runs/base
```

Data the harness expects (not included, download them yourself):
- `EVALS_DATA` (default `evals/data/`): `math500_test.jsonl` and `gpqa/gpqa_diamond.csv` (GPQA is gated on Hugging Face).
- `evals/harness/instruction_following_eval/`: Google's IFEval code and data from [google-research](https://github.com/google-research/google-research/tree/master/instruction_following_eval).
- BFCL data comes with the `bfcl-eval` package. Optional: `BFCL_IDS` / `MBPP_IDS` / `AUTHOR_DIR` point to the LoRA author's published per-item results, to run exactly their subsets and show their numbers next to yours.

### Step 3: things I tried and threw away

| Script | What it does |
|---|---|
| `fp16/make_fp16.py` | Converts every BF16 tensor of an MLX build (scales, biases, norms, embeddings) to FP16 in place on an APFS clone, with an overflow / flush-to-zero report. The packed 4- and 8-bit weights stay as they are, so the FP16 build is still a quantized model; training LoRA on it is the QLoRA idea. |
| `fp16/fp16_test.py` | Long-prompt sanity, prefill/decode speed, peak memory and 300 greedy probes with top-20 log-probs for one build. |
| `fp16/compare_fp16.py` | Compares two `fp16_test.py` outputs: KL, top-1 agreement, speed, plus paired subset evals. |
| `fp16/decode_ab.py` | Decode-speed A/B: 8 prompts x 3 repetitions. |
| `train/train_dpo.py` | DPO LoRA (two backward passes per pair, combined exactly), resumable, FP16 loss scaling. |
| `train/make_pairs.py` | Builds DPO pairs (fully passing vs failing sample with the closest length). |
| `train/train_grpo.py` | One on-policy GRPO round from sampled rollouts with group-normalized advantages and a k3 KL to the reference. |
| `train/tool_reward.py` | Rule reward for tool calls: format, name F1, exact arguments. |
| `train/smoke_train.py` | Checks that forward + backward work on the quantized MoE: train vs inference path agreement, memory, step time. |
| `train/qwen4_train_common.py` | Shared training helpers: loading through mlx-vlm with oMLX's runtime, LoRA on the 310 Pi-Agent targets, layer freezing, log-probs. |
| `train/ckpt.py` | Atomic checkpoints (adapters, optimizer, data cursor, loss scale) and the SIGTERM stop flag. |

### Step 4: teaching it to code

| Script | What it does |
|---|---|
| `coding/scripts/swegym_gen.py` | Rejection sampling on SWE-Gym: the model solves real issues in a container, hidden FAIL_TO_PASS + PASS_TO_PASS tests decide, only resolved runs are kept. `--easy` keeps tasks whose reference fix touches one file and at most 20 lines. The data runs used `AGENT_GUIDE=1` (an extra system prompt with working hints) and `AGENT_RESAMPLE=1` (re-sample a turn at temperature 0.8 when the model repeats the same tool call). Needs `SWEGYM_PARQUET`. |
| `coding/scripts/agent.py` | The minimal agent loop (read_file, edit_file, write_file, bash inside the container). |
| `coding/scripts/build_gym.py` | Resolved runs -> training trajectories (shortest per task, secret filter). Puts the plain system prompt back, so the hint prompt from generation is not in the training data. |
| `coding/scripts/build_commitpack.py` | Permissively licensed CommitPackFT commits -> read/edit trajectories in the same tool format. |
| `coding/scripts/commit_lib.py` | Shared tool schema, diff -> `edit_file` calls, secret filter. |
| `coding/scripts/prep_sft.py` | Cuts each sample into training windows of at most 2,000 tokens (`--maxtok`). Inside a window older tool output is replaced with "(earlier output omitted)" and the oldest turns are dropped if needed. The loss mask covers only the assistant turns, never the issue text or tool output. |
| `train/train_sft.py` | The masked SFT LoRA run on the FP16 build: LoRA on layers 24 and up only, gradient accumulation over 8 windows per optimizer step (`--accum`), FP16 loss scaling, pause on SIGTERM and resume. |
| `coding/scripts/night.sh` | The night schedule: stops serving at 17:00, trains, sends SIGTERM at 08:00 and brings the server back up. Settings via env (see the header). |
| `coding/scripts/om.sh` | Small curl wrapper for the oMLX API (used by `night.sh`). |
| `coding/scripts/swe_eval.py` | SWE-bench Verified (mini) with the same agent, scored by the official SWE-bench harness. Needs `SWEBV_MINI_PARQUET`. |
| `coding/scripts/export_peft.py` | Exports the trained MLX adapter as a PEFT LoRA. |

```bash
cd coding
AGENT_GUIDE=1 AGENT_RESAMPLE=1 python scripts/swegym_gen.py Qwen4-35B-A3B-Pi-Agent-v4-oQ4e-mtp runs/gym_pi --easy --limit 400
python scripts/build_gym.py data/gym_train.jsonl runs/gym_pi
python scripts/prep_sft.py /path/to/Qwen4-35B-A3B-Pi-Agent-v4-oQ4e-mtp-fp16 data/sft_v2.jsonl data/gym_train.jsonl data/commitpack_train.jsonl
python ../train/train_sft.py --model /path/to/Qwen4-35B-A3B-Pi-Agent-v4-oQ4e-mtp-fp16 --data data/sft_v2.jsonl --ckpt runs/sft_v2 --save-every 20
python scripts/swe_eval.py Qwen4-35B-A3B-Pi-Agent-v4-oQ4e-mtp runs/swe_pi
```

## Not included

- **Model weights and adapters**: the base model, the MLX builds, the third-party Pi-Agent LoRA (get it from its author) and my own adapters.
- **Datasets**: BFCL, IFEval, HumanEval+/MBPP+, MATH-500, GPQA-Diamond, SWE-Gym, SWE-bench Verified, CommitPackFT. All public; download them under their own licences.
- **Run outputs**: generations, graded results, trajectories, logs, checkpoints.
- **Private data and the scripts that only make sense with it**: the training and test data from my own app's repository, the private data for the GRPO experiment, and the generators for them.
- **Sampling scripts for the DPO and GRPO pools** (`make_pairs.py` and `train_grpo.py` expect their JSONL formats; see the docstrings).

## Chat
Questions or ideas? Join the Matrix room for all bostrot projects: [#bostrot:matrix.aachen.dev](https://matrix.to/#/#bostrot:matrix.aachen.dev). Please report bugs as issues.

## Licence

MIT, see [LICENSE](LICENSE). The datasets, models and tools these scripts use have their own licences.
