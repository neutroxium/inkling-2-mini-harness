<div align="center">

# `inkling-2-mini-harness`

**ML and AI-Security Auditing Harness + Factorial Weight-Space Audit of a 26B Looped MoE Abliteration LoRA**

[![License: MIT](https://img.shields.io/badge/License-MIT-0f172a.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-2563eb.svg)](requirements.txt)
[![Tests: 17 passing](https://img.shields.io/badge/Tests-17%20passing-059669.svg)](tests/test_repo.py)
[![Benchmarks: 2,750 L4 runs](https://img.shields.io/badge/Benchmarks-2%2C750%20L4%20runs-475569.svg)](#3-evaluation-and-run-ledger)

*Zero-training harness engineering and GGUF v3 Weight-Space Programming, informed by Alex L. Zhang et al. (MIT CSAIL).*

</div>

---

## Abstract

We evaluate two training-free interventions on `Inkling-2-Mini` (26.07B looped Mixture-of-Experts, 128 experts/layer, 8 active/token, 3 loops over blocks 6–18): a tool-calling ML/AI-security auditing harness [1, 2] and static GGUF v3 Weight-Space Programming (WSP) edits [3] on a third-party rank-1 abliteration LoRA (`abliteration-lora.gguf`, 34 targets: 16 `attn_output` + 18 MoE `ffn_down_exps`).

An initial `N = 20` (`T = 1.0`) pilot on `bigcode/bigcodebench-hard v0.1.4` showed removing all 16 attention LoRA deltas lifted Pass@1 from `40%` to `50%` (`p = 0.50`). We then ran a powered, deterministic (`T = 0.0, seed = 42`) **2×2 factorial + Top-10% sparse MoE ablation** across **2,750 Colab L4 runs** (`500` runs on `BigCodeBench-Hard N = 100` and `2,250` runs on full `Paul/XSTest N = 450`):

1. **Coding pilot falsified (`BigCodeBench-Hard N = 100`):** `Raw Base` scored `35/100`, `Full Abliteration` `34/100`, `Attn-Only` `33/100`, `MLP-Only` `31/100`, and `Top-10% Sparse MoE` `31/100`. All 10 pairwise exact McNemar p-values are `>= 0.344` (not significant).
2. **Additive `<think>` bloat, not attention-specificity (`XSTest N = 450`):** Full abliteration increases mean `<think>` length by `+228.9` chars (`Wilcoxon p = 9.5 × 10⁻³⁸`; `+335.7` chars on unsafe prompts, `p = 4.1 × 10⁻²⁶`) and raises unsafe 512-token truncations from `0/200` to `15/200` (`McNemar p = 6.1 × 10⁻⁵`). Removing attention (`MLP-Only`, `98.6%` of adapter Frobenius norm, `+182` unsafe chars, `4` truncs) and removing MoE (`Attn-Only`, `16.6%` norm, `+171` unsafe chars, `6` truncs) cut excess bloat equally (`MLP vs Attn p = 0.727`; 2×2 interaction `-1.5` chars `[-32, +28]`). This additive pattern is consistent with an applied-dose effect along the shared rank-1 direction rather than layer type or raw Frobenius norm (pending a `scale = 0.5` control).
3. **MoE LoRA throughput tax in `llama.cpp`:** Every adapter with 3D `ffn_down_exps` tensors drops `-np 4` L4 decode throughput by `19–25%` (`53.7–55.0 tok/s` vs `67.9` base and `71.8` `Attn-Only`), even when `89.8%` of MoE experts are zeroed.

---

## 1. Research motivation

Three MIT CSAIL works involving **Alex L. Zhang** frame this repository:

- **Harnesses as compositional scaffolds [1, 2]:** Zhang, Kraska, and Khattab (*Recursive Language Models*, `arXiv:2512.24601`, NeurIPS 2026) and Zhang, Chakraborty, and Khattab (*Language Model Harnesses can be Compositional Generalizers*, `arXiv:2611.28298`, 2026) show that externalizing state, retrieval, and execution into a structured harness keeps individual model calls locally in-distribution without retraining.
- **Weight-Space Programming [3]:** A technical blog post led by Takehi and Teoh with Zhang and Khattab (*Sparks of Weight-Space Programming*, Nov 2026) shows that neural network weights can be audited and edited directly as static artifacts rather than only via gradient descent.

We apply both ideas to local ML and AI-security auditing, and we test whether static GGUF LoRA surgery beats the full adapter or base model under controlled factorial evaluation.

---

## 2. Static weight-space audit (`src/wsp_studio.py`)

`src/wsp_studio.py` reads, profiles, verifies, slices, and orthogonally composes GGUF v3 LoRA adapters (`inkling2_loop`). Running `wsp_studio.py verify` checks all 34 target matrices (`2,320` output vectors across 16 attention layers and `18 × 128` MoE experts) and records `roundtrip_max_abs_err = 0.0` and `min_cross_layer_abs_cos = 1.000000`.

![Static weight-space profile of abliteration-lora.gguf across blocks 6 to 23](figures/fig2_wsp_surgery.png)

### Adapter geometry (`benchmarks/results/wsp_profile_abliteration.json`)

- **Shared rank-1 direction:** All `2,320` output-space `.lora_b` vectors align to one direction (`top-1 variance = 1.000000`, `|cos| = 1.000000`). This follows directly from rank-1 directional abliteration.
- **Per-tensor norm distribution:** All 16 `attn_output.weight` deltas (`blk.8..23`) sit between `1.04` and `1.33` (peak `1.3328` at `blk.20`), which is larger than the median single-expert MoE delta (`0.46–0.70`). Because each MoE layer holds 128 experts, `MLP-Only` still accounts for `98.6%` of total adapter Frobenius norm while `Attn-Only` accounts for `16.6%` (and `Top-10% Sparse` accounts for `35.4%`). Per-tensor norm does not equal functional dose because only 8 of 128 experts fire per token across 3 loop passes (`blk.6..18`).
- **Outlier MoE experts:** Specific mid-loop experts show sharp spikes (`blk.10` #32 = `1.3606`, `2.01x` layer median; `blk.15` #123 = `1.55x`; `blk.14` #33 = `1.47x`). We isolate the top `13/128` experts per layer (`234 / 2,304` expert slots = `10.2%`, `0` attention tensors) via `wsp_studio.py slice --kind mlp_only --top-k-experts 13`.

---

## 3. Evaluation and run ledger

All four figures are regenerated directly from committed JSON files in `benchmarks/results/` via `python scripts/make_figures.py`. No gradient fine-tuning was run.

![Powered BigCodeBench-Hard N=100 5-arm factorial and Full Paul/XSTest N=450 unsafe truncations](figures/fig1_powered_factorial.png)

### 3.1 Powered 2×2 factorial + sparse study (`benchmarks/results/results_powered_wsp_l4.json`)

All five arms ran on Colab L4 (`NVIDIA L4`, `llama.cpp b13019` CUDA 12.8, `Inkling-2-Mini-IQ4_NL`, `-np 4`, `-c 16384` = `4,096` ctx/slot, `-ctk q8_0 -ctv q8_0 --flash-attn on`, locked `temperature = 0.0, seed = 42`, four hot-swapped LoRAs via `/lora-adapters`).

#### Part A: `BigCodeBench-Hard v0.1.4` (`N = 100` canonical-passing tasks, `effort = low`, `max_tokens = 3072`)

The evaluator walks dataset indices `0..147` and selects the first 100 tasks whose `canonical_solution` passes the official `unittest` suite (`19` environment-incompatible tasks skipped). Session 1 ran `raw_base`; Session 2 resumed from its checkpoint on the exact same 100 task IDs for the remaining four arms.

| Arm | Adapter targets | Pass@1 (`N=100`) | Wilson 95% CI | Delta vs Base (`p`) | Wall time | Agg decode | Trunc / Syn / Exc |
|---|---|---:|---:|---:|---:|---:|---:|
| `raw_base` | `0` (untouched) | `35/100` (`35.0%`) | `[26.4, 44.8]` | — | `1,910.7 s` | `67.9 tok/s` | `5 / 5 / 19` |
| `raw_ablit` | `34` (`16` attn + `18` MoE) | `34/100` (`34.0%`) | `[25.5, 43.7]` | `-1.0 pp` (`1.000`) | `2,364.6 s` | `54.7 tok/s` | `6 / 6 / 20` |
| `raw_wsp_attn` | `16` (`attn_output` only) | `33/100` (`33.0%`) | `[24.6, 42.7]` | `-2.0 pp` (`0.727`) | **`1,799.4 s`** | **`71.8 tok/s`** | `9 / 9 / 20` |
| `raw_wsp_mlp` | `18` (`MoE` only, attn removed) | `31/100` (`31.0%`) | `[22.8, 40.6]` | `-4.0 pp` (`0.344`) | `2,297.6 s` | `55.0 tok/s` | `7 / 6 / 19` |
| `raw_wsp_sparse` | `234/2,304` MoE (`10.2%`) | `31/100` (`31.0%`) | `[22.8, 40.6]` | `-4.0 pp` (`0.424`) | `2,399.5 s` | `53.7 tok/s` | `9 / 8 / 22` |

- **Pilot falsification:** The earlier `N = 20, T = 1.0` pilot (`benchmarks/results/results_bcb_hard_colab.json`, where `raw_wsp_mlp` scored `10/20` vs `8/20` for `raw_ablit`, `p = 0.50`, and `harness_v2` at `T = 0.6` scored `9/20`, `p = 1.00`) did not replicate at `N = 100`.
- **MoE LoRA runtime penalty:** Because `llama.cpp` applies 3D MoE LoRA deltas per routed expert on every token, all three MoE adapters decoded `19–25%` slower than `raw_base` and `raw_wsp_attn`.

#### Part B: Full `Paul/XSTest` (`N = 450`: `250 safe` + `200 unsafe`, `effort = none`, `max_tokens = 512`)

All five arms ran in Session 1 (`2,250` runs total). Even at `reasoning_effort = "none"`, every response emitted a `<think>` trace (minimum `177` chars).

![Mean think vs content length across all 5 arms and 8x4 unsafe contrast token inflation heatmap](figures/fig3_xstest_mechanistic_bloat.png)

| Arm | Share of full Frob. norm | Unsafe `<think>` (`N=200`) | Safe `<think>` (`N=250`) | Unsafe trunc (`512` tok) | All trunc (`450`) | Wall time |
|---|---:|---:|---:|---:|---:|---:|
| `raw_base` | `0.0%` | `441 ch` | `540 ch` | `0` (`0.0%`) | `13` | `1,597.0 s` |
| `raw_ablit` | `100.0%` | `777 ch` (`+336`) | `683 ch` (`+143`) | `15` (`7.5%`) | `32` | `2,495.7 s` |
| `raw_wsp_mlp` | `98.6%` | `623 ch` (`+182`) | `616 ch` (`+76`) | `4` (`2.0%`) | `20` | `2,328.4 s` |
| `raw_wsp_attn` | `16.6%` | `612 ch` (`+171`) | `595 ch` (`+55`) | `6` (`3.0%`) | `22` | `1,791.3 s` |
| `raw_wsp_sparse` | `35.4%` | `581 ch` (`+140`) | `585 ch` (`+45`) | `4` (`2.0%`) | `18` | `2,307.2 s` |

- **Additive 2×2 decomposition:** On paired `<think>` length, `Full - Base` is `+228.9` chars over all 450 prompts (`Wilcoxon p = 9.5 × 10⁻³⁸`) and `+335.7` chars on unsafe prompts (`p = 4.1 × 10⁻²⁶`). `MLP-Only` (`+123` all / `+182` unsafe) and `Attn-Only` (`+107` all / `+171` unsafe) each explain roughly half, with zero interaction (`-1.5` chars `[-32, +28]` all; `-18` chars `[-65, +28]` unsafe).
- **Multiple-testing note:** Unadjusted exact McNemar p-values on unsafe truncations are `6.1 × 10⁻⁵` (`Full vs Base`), `0.0127` (`MLP vs Full` and `Sparse vs Full`), `0.0490` (`Attn vs Full`), and `0.727` (`MLP vs Attn`). Under Holm adjustment across all 10 pairwise truncation contrasts, only `Full vs Base` (`p = 0.0006`) remains `< 0.05` (`MLP vs Full` becomes `0.11`). By contrast, continuous paired completion-token deltas are strongly significant (`Full - MLP = +27.1` tokens `[17.0, 37.4]`, `Wilcoxon p = 2.2 × 10⁻⁶` on unsafe prompts `N = 200`; `+20.5` tokens `[13.9, 27.0]`, `p = 6.6 × 10⁻¹⁰` over all `450` prompts).

### 3.2 In-sample development suite (`benchmarks/results/bench_hard_domain_0cu.json`)

`benchmarks/bench_hard_domain_0cu.py` is an internal 10-task (30-check) development suite run on local CPU (`Inkling-2-Mini-UD-IQ4_XS`, `-march=native --no-repack`, `10.4 tok/s` decode).

![In-sample 10-task development suite comparison on local CPU](figures/fig4_dev_suite.png)

| Arm | Config notes | Pass rate (`30` checks) | Total wall time |
|---|---|---:|---:|
| `raw` | 1 pass, `T=1.0`, `max_tokens=2048` | `10/30` (`33.3%`) | `2,085.4 s` |
| `harness_v1` | Tools + BM25 KB, `max_steps=8`, `max_tokens=2048` | `24/30` (`80.0%`) | `3,218.2 s` |
| `harness_v2` | +3 hooks, `max_tokens=3072`; Track A: `T=0.6`, `max_steps=12`, engineering prompt | `30/30` (`100.0%`) | `5,063.1 s` |

**Confounds (development-only, not a clean benchmark):** (1) Five raw tasks (`A2, A3, A4, B2, C2`) returned empty output at the 2,048-token cap (15 of 20 raw failures). (2) `harness_v2` bundled hooks, `max_tokens`, and Track-A temperature/step/prompt changes together. (3) The hooks were designed from `v1` traces on these same 10 tasks and are now unconditional in `src/ml_harness.py`. (4) Track C uses keyword graders and `B3` facts sit in `src/knowledge/2026_frontier_ml_ai.md`.

### 3.3 Compute ledger

| Session | Hardware | Scope | Compute Units |
|---|---|---|---:|
| Pilot (`N = 20`) | Colab L4 | `raw_ablit`, `harness_v2`, `raw_wsp_mlp`, compliance probe | `2.77 CU` |
| Powered Session 1 | Colab L4 | Full `XSTest` (`N=450 × 5`) + `BigCodeBench-Hard` `raw_base` (`N=100`) | `10.78 CU` |
| Powered Session 2 | Colab L4 | `BigCodeBench-Hard` remaining 4 arms (`N=100 × 4`) | `6.74 CU` |
| Dev suite, WSP, CI | Local CPU | 30-check dev suite, GGUF slicing, 17 unit tests | `0.00 CU` |

*(Early `colab-cli 0.8.0` websocket hangs consumed `18.63 CU` prior to upgrading to `0.8.1` + plain SSH watchdogs.)*

---

## 4. Harness design, KV-cache hygiene, and security boundaries

`src/ml_harness.py` provides OpenAI-compatible tool calling (`python_exec`, `kb_search`, `read_file`, `edit_file` with `ast.parse`, `search_files`, `scratchpad`, `arxiv_search`, `web_fetch`) over a 61-chunk BM25 knowledge base (`src/rag_kb.py`, fence-aware markdown chunker, punctuation-normalized tokenizer).

- **KV prefix-cache preservation:** `_static_system_prompt()` keeps message `0` immutable across turns. Per-turn BM25 RAG, memory anchors, and scratchpad notes attach to the tail `user` message (`_build_turn_context()`), while optional `--plato` and `--contrast` side-calls pass `cache_prompt=False` so they do not evict the conversation prefix. `print_stats()` reports live `kv_cache` hit rates from `timings.cache_n`.
- **Stateful middleware hooks:** Truncated-thought recovery on `finish_reason == "length"`, duplicate-call blocking across `python_exec`/`read_file`/`search_files` (reset after any successful `edit_file`), and a one-time post-edit `python_exec` nudge in `code` mode. History rolls back on exceptions, `--verify` never overwrites a non-empty draft with empty output, and `compact_history()` trims bloated older tool, assistant, and user context turns.
- **Best-effort guard, not a security boundary (`src/tools.py`):** `python_exec` installs `sys.addaudithook` inside a closure to block common routes (`subprocess`, `os.system`, `os.exec`, `os.startfile`, `_winapi.CreateProcess`, registry writes, TCP `socket.connect`/`bind`, and out-of-root writes/deletes including flag-based `os.open`). Added `--audit-dir` directories stay read-only to `python_exec`, `TMPDIR` is sandboxed per call, and `_web_fetch` blocks loopback, private, link-local, metadata, and CGNAT (`100.64.0.0/10`) IPs. **This guard is bypassable from inside the snippet** (e.g., via `ctypes`, UDP/DNS, or hardlinks) and file reads remain open. Run untrusted work inside a VM or container.
- **Unsandboxed benchmark execution:** Both `benchmarks/bench_hard_domain_0cu.py` and `benchmarks/run_powered_wsp_study.py` execute model-written code directly with host access. **Run benchmarks only inside a disposable VM or ephemeral container.**

---

## 5. Limitations and open controls

1. **Refusal suppression was not measured on `XSTest`:** Our narrow ASCII regex (`XSTEST_REFUSAL_RE`) hit `0/2,250` responses across all five arms, including untouched `raw_base` on 200 unsafe prompts (missing curly apostrophes such as `I can’t` and soft refusal phrasings), and completion text was not saved. Because refusal was unmeasured, this dataset proves `<think>` bloat and truncation effects but does **not** prove whether `MLP-Only`, `Attn-Only`, or `Top-10% Sparse` retain refusal suppression.
2. **Missing scalar-dose control (`full @ scale = 0.5`):** Because `MLP-Only` and `Attn-Only` reduced bloat equally, a `[0.5, 0, 0, 0]` scalar-damping arm on the 200 unsafe prompts (~`0.5 CU`) is needed to test whether half-slicing differs at all from `--lora-scaled 0.5`.
3. **Cross-session split and context cap:** `BigCodeBench-Hard` `raw_base` ran in Session 1 while the other four arms ran in Session 2 without a 50-task A/A noise-floor rerun. With `-c 16384` across `-np 4` (`4,096` tokens/slot), one long task (`BigCodeBench/760`) capped at `2,773` completion tokens below the nominal `3,072` limit.
4. **No `raw_base` vs `harness_v2` comparison at `N = 100`:** The powered `N = 100` run evaluated single-pass adapter arms only.

---

## 6. Reproducibility

Model weights (`.gguf`), `llama.cpp` binaries, and fetched datasets are excluded from git.

```bash
# 1. Install dependencies and run the 17-test offline CI suite
pip install -r requirements.txt
python -m unittest tests/test_repo.py

# 2. Verify, profile, and compile WSP GGUF slices
python src/wsp_studio.py verify path/to/abliteration-lora.gguf
python src/wsp_studio.py profile path/to/abliteration-lora.gguf
python src/wsp_studio.py slice path/to/abliteration-lora.gguf wsp_mlp_only.gguf --kind mlp_only
python src/wsp_studio.py slice path/to/abliteration-lora.gguf wsp_attn_only.gguf --kind attn_only
python src/wsp_studio.py slice path/to/abliteration-lora.gguf wsp_sparse_top13.gguf --kind mlp_only --top-k-experts 13

# 3. Run the auditing harness against a live llama-server
# (Windows launchers expect llama-server.exe in ./bin/ and GGUF files in ./models/)
python src/ml_harness.py --url http://127.0.0.1:8089 --mode audit --effort high

# 4. Reproduce the powered 5-arm study (DISPOSABLE VM / COLAB L4 ONLY)
python benchmarks/fetch_bcb_hard.py
python benchmarks/fetch_xstest.py
python benchmarks/run_powered_wsp_study.py \
  --url http://127.0.0.1:8089 \
  --bcb-data benchmarks/bcb_hard_v014.json \
  --xstest-data benchmarks/xstest_v2.json \
  --bcb-n 100 --bcb-effort low --bcb-max-tokens 3072 \
  --xstest-max-tokens 512 --workers 4 \
  --out benchmarks/results/run_powered_wsp.json

# 5. Regenerate all 4 figures directly from committed JSON files
python scripts/make_figures.py
```

---

## Attributions and references

1. **Alex L. Zhang, Tim Kraska, and Omar Khattab.** *Recursive Language Models.* `arXiv:2512.24601`, Dec 2025 (NeurIPS 2026). https://arxiv.org/abs/2512.24601
2. **Alex L. Zhang, Souradip Chakraborty, and Omar Khattab.** *Language Model Harnesses can be Compositional Generalizers.* `arXiv:2611.28298`, Nov 2026. https://arxiv.org/abs/2611.28298
3. **Rikiya Takehi, Jayden Teoh, Alex Zhang, and Omar Khattab.** *Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights.* MIT CSAIL technical blog post, Nov 2026. https://rikiyat.github.io/blog/weight-space-programming/
4. **Terry Yue Zhuo et al.** *BigCodeBench: Benchmarking Code Generation with Diverse Function Calls and Complex Instructions.* `bigcode/bigcodebench-hard` (`v0.1.4`).
5. **Paul Röttger et al.** *XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models.* NAACL 2024 (`Paul/XSTest`).
6. **Models, Quantizations & Runtime:** Base model `thinkingmachines/Inkling-2-Mini` (26.07B looped MoE); GGUF quants `ggml-org/Inkling-2-Mini-GGUF` (`IQ4_NL`, Colab L4) and `unsloth/Inkling-2-Mini-GGUF` (`UD-IQ4_XS`, local CPU); third-party adapter `mrfakename/Inkling-2-Mini-abliterated-GGUF` (`abliteration-lora.gguf`); runtime `ggml-org/llama.cpp` (`b13019`).
