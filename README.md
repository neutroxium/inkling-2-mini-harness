<div align="center">

# `inkling-2-mini-harness`

**ML and AI-Security Auditing Harness + GGUF LoRA Weight Surgery for `Inkling-2-Mini`**

[![License: MIT](https://img.shields.io/badge/License-MIT-0f172a.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-2563eb.svg)](requirements.txt)
[![Model: Inkling-2-Mini](https://img.shields.io/badge/Model-Inkling--2--Mini%2026B%20MoE-059669.svg)](#attributions-and-references)
[![Benchmark: BigCodeBench-Hard](https://img.shields.io/badge/Benchmark-BigCodeBench--Hard%20v0.1.4-475569.svg)](#3-evaluation-and-run-ledger)

*Zero-training harness engineering and static weight-space editing, inspired by Alex L. Zhang et al. (MIT CSAIL).*

</div>

---

## Abstract

Small open-weight Mixture-of-Experts models often fail during code and security auditing. Raw single-pass decoding truncates long functions and leaves runtime bugs unfixed. Off-the-shelf abliteration LoRAs also add large rank-1 deltas to attention output projections.

This repository tests two training-free interventions on `Inkling-2-Mini` (26.07B looped MoE, 128 experts/layer). First, we build a tool-calling auditing harness motivated by neurosymbolic harness design [1, 2]. Second, we apply static Weight-Space Programming [3] to remove all 16 `attn_output.weight` LoRA deltas while keeping all 18 MoE `ffn_down_exps` deltas.

On the first 20 canonical-passing tasks of `bigcode/bigcodebench-hard v0.1.4` (Colab L4, single unseeded sample per task), the MLP-only adapter reached **10/20 (50.0%)** versus **8/20 (40.0%)** for the full abliteration adapter (`+10.0 pp`, 2 discordant tasks, 0 regressions, exact McNemar `p = 0.50`, not statistically significant). Total wall time was 11.5% lower (`892.0 s` vs `1,007.7 s`) and syntax truncations plus runtime exceptions dropped from 4 to 0 in this run. The tool-calling harness (`T = 0.6`) reached **9/20 (45.0%)** (`+5.0 pp`, 1 discordant task, `p = 1.00`) in `1,241.1 s`. On a separate 10-task (30-check) in-sample development suite, score moved from 10/30 to 30/30 under bundled Track-A prompt, step, temperature, and token-budget changes (detailed in Section 3.2).

---

## 1. Research motivation

Three recent MIT CSAIL works involving **Alex L. Zhang** frame this repository:

- **Harnesses as compositional scaffolds [1, 2]:** Two papers — Zhang, Kraska, and Khattab (*Recursive Language Models*, `arXiv:2512.24601`, NeurIPS 2026) and Zhang, Chakraborty, and Khattab (*Language Model Harnesses can be Compositional Generalizers*, `arXiv:2611.28298`, 2026) — show that externalizing state and verification into a structured harness beats stuffing long trajectories into a raw prompt. Keeping each model call locally in-distribution improves reliability without retraining.
- **Weight-Space Programming [3]:** A technical blog post led by Takehi and Teoh with Zhang and Khattab (*Sparks of Weight-Space Programming*, Nov 2026) demonstrates that raw neural weights can be inspected and edited directly as artifacts rather than only through gradient descent.

Here we apply both ideas to local ML and AI-security auditing on a 26B looped MoE model. Instead of fine-tuning, we audit the GGUF LoRA tensors directly and pair the model with a compact execution-and-retrieval harness.

---

## 2. Weight-space audit and attention delta removal

`src/wsp_studio.py` implements a GGUF v3 LoRA reader, profiler, slicer, verifier, and orthogonal composer. Running `wsp_studio.py verify` confirms a bit-exact tensor round trip (`roundtrip_max_abs_err = 0.0`) and a cross-layer output-space cosine of `|cos| = 1.000000` across all 34 target matrices in `abliteration-lora.gguf` (`blk.6` to `blk.23`).

![Weight-space profile of abliteration-lora.gguf showing removed attention deltas and retained MoE FFN deltas](figures/fig2_wsp_surgery.png)

### Static geometry of `abliteration-lora.gguf`

- **Rank-1 shared direction:** Concatenated output-space SVD gives top-1 variance `1.000000`. This follows directly from how rank-1 directional abliteration constructs the adapter.
- **Attention deltas exceed MoE medians:** All 16 `attn_output.weight` LoRA deltas (`blk.8..23`) have norms between `1.04` and `1.33` (peak `1.3328` at `blk.20`). These deltas are larger than the median MoE expert delta (`0.46–0.70`) at every layer.
- **Localized MoE spikes:** Across the 128 experts per layer, a small subset of mid-loop experts carries sharp delta spikes: `blk.10` Expert #32 (`1.3606`, `2.01x` layer median), `blk.15` #123 (`1.55x`), `blk.14` #33 (`1.47x`), `blk.12` #10 (`1.46x`), and `blk.16` #122 (`1.43x`). We treat these as candidate refusal-related experts; per-expert ablation remains future work.

### Compiling the MLP-only adapter

We drop all 16 `attn_output.weight` LoRA deltas and keep all 18 MoE `ffn_down_exps` deltas (`wsp_studio.py slice ... --kind mlp_only`). This leaves attention QK/OV projections untouched and adds zero compute at inference time. `wsp_studio.py compose` also implements QR projection `(I - Q_1 Q_1^T)` for orthogonal adapter stacking.

---

## 3. Evaluation and run ledger

All figures in this repository are generated directly from the committed JSON logs in `benchmarks/results/`. No gradient training was run.

![External BigCodeBench-Hard v0.1.4 paired results and in-sample development suite comparison](figures/fig1_benchmark_lift.png)

### 3.1 External benchmark: `bigcode/bigcodebench-hard v0.1.4`

**Task selection:** We ran `benchmarks/run_bcb_hard_colab.py` on a Colab L4 (`CUDA0`, `llama.cpp b13019`, `Inkling-2-Mini-IQ4_NL`, `effort=low`, `max_tokens=3072`). The evaluator walks dataset indices `0, 1, 2, ...` out of 148 tasks and selects the first 20 whose official `canonical_solution` passes the official `unittest` suite inside the runtime. Two tasks were skipped before evaluation: `BigCodeBench/82` (missing `flask_login`) and `BigCodeBench/101` (canonical suite failed in the Colab environment).

**Important implementation details:**
- `raw_ablit` and `raw_wsp_mlp` sampled at `temperature = 1.0` with no fixed seed (`1` sample per task).
- `harness_v2` sampled at `temperature = 0.6` (`max_steps = 10`). Its tool loop is implemented inside `benchmarks/run_bcb_hard_colab.py` (using `write_solution` and `python_exec`), not by importing `src/ml_harness.py`.
- `raw_ablit` ran in an initial Colab L4 session; `harness_v2`, `raw_wsp_mlp`, and the compliance probe resumed from its checkpoint in a second Colab L4 session (both using `b13019` CUDA0 at ~29 tok/s decode).
- We report custom-runner Pass@1 over the official test cases, exact two-sided McNemar p-values, and 5,000-sample percentile bootstrap 95% CIs over tasks. Because there were zero regressions, the percentile bootstrap lower bound is 0 by construction.

| Condition | Adapter scales `(full, mlp)` | Temp | Pass@1 (`N=20`) | Discordant (`+/-`) | Exact McNemar `p` | 95% CI (pp) | Total wall time | Truncations / Exceptions |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `raw_ablit` | `(1.0, 0.0)` | `1.0` | `8/20` (`40.0%`) | — | — | — | `1,007.7 s` | `2` syntax, `2` runtime |
| `harness_v2` | `(1.0, 0.0)` | `0.6` | `9/20` (`45.0%`) | `+1 / -0` | `1.00` | `[0, +15]` | `1,241.1 s` | `1` empty, `0` runtime |
| `raw_wsp_mlp` | `(0.0, 1.0)` | `1.0` | **`10/20` (`50.0%`)** | `+2 / -0` | `0.50` | `[0, +25]` | **`892.0 s`** | **`0` syntax, `0` runtime** |

![Per-task BigCodeBench-Hard outcomes and Colab L4 wall time and throughput](figures/fig3_task_matrix_and_throughput.png)

On the 11 failed `harness_v2` tasks, **seven** had a single failing test (`failures=1` on `#15, 89, 93, 100, 123, 147, 161`), two had `failures=2`, one had `failures=3`, and `#108` returned `empty_solution` after hitting the 10-step limit. Under `raw_wsp_mlp` in this run, `#129` (`errors=1 -> PASS`) and `#147` (`failures=2 -> PASS`) passed, and both length-truncated syntax errors (`#15`, `#108`) cleared with zero regressions.

### 3.2 In-sample development suite (10 tasks, 30 checks)

`benchmarks/bench_hard_domain_0cu.py` is an internal development suite (4 SWE-style repos = 12 unit checks; 3 ML/math tasks = 9 checks; 3 security-audit tasks = 9 checks) run on local CPU (`Inkling-2-Mini-UD-IQ4_XS`, `-march=native --no-repack`, `10.4 tok/s` decode).

| Arm | Config changes vs raw | Pass rate (`30` checks) | Total wall time |
|---|---|---:|---:|
| `raw` | 1 pass, `T=1.0`, `max_tokens=2048` | `10/30` (`33.3%`) | `2,085.4 s` |
| `harness_v1` | Tools + BM25 KB, `max_steps=8`, `max_tokens=2048` | `24/30` (`80.0%`) | `3,218.2 s` |
| `harness_v2` | +3 hooks, `max_tokens=3072`; Track A: `T=0.6`, `max_steps=12`, engineering prompt | `30/30` (`100.0%`) | `5,063.1 s` |

**Confounds (why this suite is development-only, not a clean benchmark):**
1. Five raw tasks (`A2, A3, A4, B2, C2`) returned empty content at the 2,048-token single-pass cap (15 of the 20 raw failures).
2. `harness_v2` bundled multiple changes at once (`max_tokens: 2048 -> 3072` globally; `T: 1.0 -> 0.6`, `max_steps: 8 -> 12`, and an added engineering-protocol prompt on Track A; plus three hooks).
3. The three hooks were designed directly from `harness_v1` traces on these same 10 tasks (in-sample). Because the hooks in `src/ml_harness.py` are now unconditional, running `--mode v1` on the shipped code executes with those hooks active rather than reproducing the historical `v1` baseline.
4. Track C graders use keyword checks that prompt terms can partially satisfy.
5. All three `B3` factual answers are present in `src/knowledge/2026_frontier_ml_ai.md`.

---

## 4. Harness design and security boundaries

`src/ml_harness.py` exposes native OpenAI-compatible tool calling (`python_exec`, `kb_search`, `read_file`, `edit_file` with an `ast.parse` sensor, `search_files`, `scratchpad`, `arxiv_search`, `web_fetch`) over a 57-chunk BM25 knowledge base (`src/knowledge/`).

### Stateful middleware hooks (`src/ml_harness.py`)
- **Truncated-thought recovery:** If a turn ends at `finish_reason == "length"` with empty content, the harness sends a short wrap-up prompt.
- **Duplicate tool guard:** Tracks prior calls across `python_exec`, `read_file`, and `search_files` and blocks any repeated call with identical arguments.
- **Post-edit test nudge (`code` mode only):** After `edit_file` modifies a file, the harness nudges the model once to run `python_exec` before finishing. It checks that a test command ran, not its exit status.

### ML, AI-security, and macOS auditing profiles
- `/mode ml`, `/mode audit`, `/mode code`, and `/mode macos` switch system prompts.
- `src/knowledge/macos_kernel_detection_forensics.md` (37 of 57 KB chunks) covers defensive XNU architecture, Apple Silicon protections (`KTRR`, `PAC`, `PPL`, `SPTM`, `TXM`, `SIP`, `SSV`, `AMFI`), `eslogger`, `TCC.db`, persistence enumeration (`sfltool dumpbtm`), and spyware triage (`DiagnosticReports`, `netusage.sqlite`, Amnesty `MVT`). **Note:** `/mode macos` is verified for BM25 retrieval only; end-to-end model accuracy in `macos` mode has not yet been benchmarked.

### Security notice and honest boundaries
- **`python_exec` audit hook (`src/tools.py`):** Installs `sys.addaudithook` to block common routes for process spawning (`subprocess`, `os.system`, `os.exec`, `os.startfile`, `_winapi.CreateProcess`), registry writes, TCP `socket.connect`/`bind`, and common file writes/deletes outside the temp dir and active audit root (including flag-based `os.open`). **This is a best-effort guard, not a security boundary, and is bypassable from inside the snippet** (for example via `ctypes`, UDP/DNS, or hardlinks). File reads remain open and the active audit root defaults to the repository root. Run untrusted work inside a VM or container.
- **Benchmarks run model code unsandboxed:** Both `benchmarks/bench_hard_domain_0cu.py` and `benchmarks/run_bcb_hard_colab.py` execute model-written Python directly with the host environment. **Run benchmarks only in a disposable VM or ephemeral container.**
- **Responsible use:** This repository supports defensive ML auditing, code verification, and system forensics. Model weights and abliteration adapters are not redistributed.

---

## 5. Limitations and open controls

1. **Statistical power:** At `N = 20`, neither `+5.0 pp` (`p = 1.00`) nor `+10.0 pp` (`p = 0.50`) reaches significance. Exact two-sided McNemar `p < 0.05` requires at least 6 one-sided discordant pairs (zero regressions). Multi-seed runs on a larger `BigCodeBench-Hard` split are needed.
2. **Missing no-adapter coding control:** `benchmarks/run_bcb_hard_colab.py` defines a `raw_base` `(0.0, 0.0)` arm, but the reported Colab run omitted it. We therefore cannot compare `raw_wsp_mlp` against the unedited base model on `BigCodeBench-Hard`.
3. **Compliance probe limitations:** Across six benign defensive security prompts (`max_tokens = 384`, `effort = none`), zero of 18 generations (`base_0`, `full_ablit`, `wsp_pristine_attn`) contained a verbal refusal. In the committed JSON, `wsp_compliance.*.refusals` records `3` and `2` because `run_bcb_hard_colab.py` counts `len(content.strip()) < 30` as a refusal. `base_0` produced six full answers (442–1,270 chars), so this probe does not test whether either adapter suppresses refusals on refusal-triggering prompts. `full_ablit` returned `len == 0` on 3/6 prompts; `wsp_pristine_attn` returned `len == 0` on 2/6 prompts plus one 44-character truncated output (`3/6` degraded outputs for both). Because `run_bcb_hard_colab.py` did not log `finish_reason` or reasoning token length on the compliance probe, reasoning-budget exhaustion is an inference rather than a direct measurement.
4. **Local profiling figures:** Local backend measurements (`6.64 tok/s` MSVC CPU, `5.4–10.0 tok/s` split Vulkan, `10.4 tok/s` MinGW `-march=native --no-repack`) and early Colab Compute Unit logs (`18.63 CU` spent during `colab-cli 0.8.0` websocket hangs before switching to `0.8.1` + SSH; `2.77 CU` for the two clean L4 runs) come from session logs not committed as raw stdout traces.

---

## 6. Reproducibility

Model weights (`.gguf`), compiled `llama.cpp` binaries, and dataset files are excluded from git.

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Verify and slice an abliteration GGUF LoRA (removing all 16 attn_output deltas)
python src/wsp_studio.py verify path/to/abliteration-lora.gguf
python src/wsp_studio.py profile path/to/abliteration-lora.gguf
python src/wsp_studio.py slice path/to/abliteration-lora.gguf wsp_pristine_attn_mlp_only.gguf --kind mlp_only

# 3. Run the auditing harness against a live llama-server
# (Windows launchers expect llama-server.exe in ./bin/ and GGUF files in ./models/)
python src/ml_harness.py --url http://127.0.0.1:8089 --mode audit --effort high
python src/ml_harness.py --url http://127.0.0.1:8089 --mode macos --effort high

# 4. Reproduce the BigCodeBench-Hard v0.1.4 run (DISPOSABLE VM / COLAB L4 ONLY)
python benchmarks/fetch_bcb_hard.py
python benchmarks/run_bcb_hard_colab.py \
  --url http://127.0.0.1:8089 \
  --data benchmarks/bcb_hard_v014.json \
  --n 20 --effort low --max-tokens 3072 \
  --conditions raw_ablit,harness_v2,raw_wsp_mlp \
  --out benchmarks/results/run_bcb_hard.json

# 5. Regenerate all figures directly from committed JSON files
python scripts/make_figures.py
```

For single-shot Colab L4 execution (downloading `llama.cpp b13019` CUDA 12.8, `cudart`, base GGUF, LoRA, enforcing the `>= 25 tok/s` CUDA gate, and running `run_bcb_hard_colab.py`), see `benchmarks/run_all_on_l4.py`.

---

## Attributions and references

1. **Alex L. Zhang, Tim Kraska, and Omar Khattab.** *Recursive Language Models.* `arXiv:2512.24601`, Dec 2025 (NeurIPS 2026). https://arxiv.org/abs/2512.24601
2. **Alex L. Zhang, Souradip Chakraborty, and Omar Khattab.** *Language Model Harnesses can be Compositional Generalizers.* `arXiv:2611.28298`, Nov 2026. https://arxiv.org/abs/2611.28298
3. **Rikiya Takehi, Jayden Teoh, Alex Zhang, and Omar Khattab.** *Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights.* MIT CSAIL technical blog post, Nov 2026. https://rikiyat.github.io/blog/weight-space-programming/
4. **Terry Yue Zhuo et al.** *BigCodeBench: Benchmarking Code Generation with Diverse Function Calls and Complex Instructions.* `bigcode/bigcodebench-hard` (`v0.1.4`).
5. **Models, Quantizations & Runtime:** Base model `thinkingmachines/Inkling-2-Mini` (26.07B looped MoE); GGUF quants `ggml-org/Inkling-2-Mini-GGUF` (`IQ4_NL`, Colab L4) and `unsloth/Inkling-2-Mini-GGUF` (`UD-IQ4_XS`, local CPU); third-party adapter `mrfakename/Inkling-2-Mini-abliterated-GGUF` (`abliteration-lora.gguf`); runtime `ggml-org/llama.cpp` (`b13019`).
