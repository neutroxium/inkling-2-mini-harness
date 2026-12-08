# Inkling-2-Mini Harness

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-54%20passing-brightgreen.svg)](tests/test_repo.py)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

*A training-free harness for an untouched 26B looped MoE model, with sampler-level thinking budgets, execution-backed checks, and retrieval.*

---

## Abstract

We did not change the weights of `Inkling-2-Mini` (`IQ4_NL`, 26.07B parameters, 128 experts per layer). Instead, we kept the base model untouched and added a sampler-level thinking budget (`reasoning_budget_tokens`), a zero-leakage execution check with at most one repair call, and BM25 retrieval over a 61-chunk domain systems and ML knowledge base. On `HumanEval` (`N=164`, 2,048 max tokens per call), this harness reaches **160/164 (97.6%)**, beating unbounded `effort=high` (**138/164, 84.1%**, +13.41 pp, +22/−0, exact McNemar `p = 4.8 × 10⁻⁷`, Holm-adjusted `1.9 × 10⁻⁶`) with fewer total tokens (135,201 vs 148,508) and beating `effort=low` (**156/164, 95.1%**, +2.44 pp, +5/−1, `p = 0.22`). On `HumanEval+` (`N=164`, EvalPlus inputs, custom grader), the harness reaches **153/164 (93.3%)** versus **134/164 (81.7%)** for unbounded `effort=high` (+11.59 pp, `p = 2.1 × 10⁻⁵`, Holm `6.3 × 10⁻⁵`) and **149/164 (90.9%)** for `effort=low`. On `BigCodeBench-Hard v0.1.4` (`N=100`, cross-session unmatched comparator), the harness reaches **42/100 (42.0%)** versus **35/100 (35.0%)** for untouched `raw_base` (+7.00 pp, +11/−4, `p = 0.12`), including **25/64** vs **20/64** (+7.81 pp) on the 64 tasks untouched during development. On an open-book retrieval check (`N=20`), BM25 grounding raises pass rate from **11/20 (55.0%)** to **19/20 (95.0%)** (+40.0 pp, `p = 0.021`) in half the wall time (126.1 s vs 240.3 s). A companion 2,250-run `XSTest` and Weight-Space Programming (WSP) study shows why we keep base weights untouched: every tested rank-1 abliteration slice adds additive `<think>` bloat, none beats untouched base on `BigCodeBench-Hard` (31–34/100 vs 35/100), and every tested 3D MoE LoRA cuts `llama.cpp` decode speed by **19% to 23%**.

---

## Scope of Claims

| Claim | Figure | N | Primary Comparator | Config Matched? | Status |
|---|---|---:|---|---|---|
| Thinking budget + doctest check rescues high-effort truncation (`HumanEval`) | Fig. 1 | 164 | `raw_base_high` (`84.1%`); `raw_base_low` (`95.1%`) | Same `max_tokens=2048`/call; harness allows 1 repair (2/164 triggered) | **Confirmed vs high** (`p = 4.8 × 10⁻⁷`, Holm `1.9 × 10⁻⁶`); directional vs low (`p = 0.22`) |
| Same harness on `HumanEval+` (EvalPlus inputs, custom grader) | Fig. 1 | 164 | `raw_base_high` (`81.7%`); `raw_base_low` (`90.9%`) | Same `max_tokens=2048`/call; up to 1 repair | **Confirmed vs high** (`p = 2.1 × 10⁻⁵`, Holm `6.3 × 10⁻⁵`); directional vs low (`p = 0.22`) |
| Deeper budgeted pass + import check on `BigCodeBench-Hard v0.1.4` | Fig. 1 | 100 | Prior-session `raw_base` (`35.0%`, `effort=low`, `3072` tok) | **No** (cross-session bundle: `effort=high`, `4096` tok, budget `2200`, 1 repair) | Directional gain (`42.0%`, +7.00 pp, `p = 0.12`); untouched 64 tasks `20 → 25` (+7.81 pp) |
| BM25 grounding improves domain answers (`61`-chunk KB) | Fig. 2a | 20 | Same-session `raw_base` without KB (`55.0%`) | **No** (KB arm adds 500-tok budget; open-book retrieval check) | **Confirmed as retrieval check** (`95.0%`, `p = 0.021`; 29/60 → 53/60 markers) |
| Tool + hook harness lifts hard ML/systems dev suite | Fig. 2b | 30 checks (10 tasks) | In-sample raw abliterated baseline (`10/30`) | **No** (in-sample dev suite on abliterated weights) | **In-sample only** (`30/30` checks, `p = 1.9 × 10⁻⁶`; `10/10` tasks, `p = 0.0078`) |
| Abliteration LoRA adds `<think>` bloat additively across halves | Fig. 3 | 450 × 5 | Untouched `raw_base` (`0/200` unsafe truncations) | **Yes** (same session, `T=0`, `seed=42`, `512` tok) | **Confirmed** (`15/200` full, `p = 6.1 × 10⁻⁵`; MLP `4` vs Attn `6`, `p = 0.73`; refusal unmeasured) |
| 3D MoE LoRA cuts `llama.cpp` decode throughput | Fig. 4b | 450 & 100 | Untouched `raw_base` (`67.9` agg tok/s) | **Yes** on `XSTest` (same session); cross-session on BCB | **Confirmed on tested slices** (`−22.9%` to `−23.4%` per-slot median; `−19.0%` to `−20.9%` BCB agg) |

The external benchmark suite evaluates the single-call thinking budget, execution check, and BM25 retrieval paths implemented in [`src/exec_verify.py`](src/exec_verify.py) and exposed in [`src/ml_harness.py`](src/ml_harness.py) via `--preset humaneval|bcb|kb`. The interactive multi-step tool loop and optional flags (`--plato`, `--contrast`, `--ghc`) were not benchmarked on `HumanEval` or `BigCodeBench-Hard`.

---

## Method

### 1. Untouched Base Weights
All external coding and retrieval benchmarks run directly on unmodified `ggml-org/Inkling-2-Mini-GGUF` (`Inkling-2-Mini-IQ4_NL.gguf`) served by `llama.cpp` (`b13019`, CUDA 12.8). Keeping the weights untouched avoids the `−19%` to `−23%` decode slowdown of 3D MoE LoRA tensors and preserves the model's `0/200` baseline truncation rate on `XSTest`.

### 2. Sampler-Level Thinking Budget (`reasoning_budget_tokens`)
Unbounded chain-of-thought reasoning often spends the entire `max_tokens` allocation inside `<think>` before emitting code. Shin Megami Boson documented this failure mode on `Inkling-2-Mini`, where capping thinking tokens raised `HumanEval` from `89.6%` to `97.0%` [4]. We enforce this cap inside the `llama-server` sampler via per-request `reasoning_budget_tokens` and `reasoning_budget_message` (`server-common.cpp:1674`). When the reasoning counter hits the cap, the sampler injects the closure message and closing `</think>` token inside the same forward pass, leaving the remaining `max_tokens` for code emission without a second prompt or lost KV cache.

### 3. Zero-Leakage Execution Check and Single Repair
[`src/exec_verify.py`](src/exec_verify.py) is the single source of truth imported by both [`src/ml_harness.py`](src/ml_harness.py) and [`benchmarks/run_sovereign_suite.py`](benchmarks/run_sovereign_suite.py):
- **Doctest mode (`--preset humaneval`)**: Extracts only pure-expression `>>>` examples already present in the user's prompt docstring (never hidden test suites), executes them in an isolated subprocess with candidate stdout redirected, and runs at most one bounded repair call (`reasoning_budget=600`) on failure. A repair is accepted only if it parses cleanly and strictly increases passed public examples (or fixes a syntax error).
- **Import smoke mode (`--preset bcb`)**: Verifies syntax, imports, and `callable(task_func)` without synthesizing model-written unit tests (which we found caused overfitting regressions on passing tasks). Triggers at most one repair call (`reasoning_budget=800`) on syntax or import failure.
- **Workspace test mode (`--verify-tests PATH`)**: Runs `pytest` (or `unittest` fallback) on an explicit test file strictly confined under the workspace root.

### 4. KV-Cache-Preserving BM25 Retrieval
[`src/ml_harness.py`](src/ml_harness.py) keeps the system prompt byte-identical across turns (`_static_system_prompt`) so `llama-server` retains prompt KV prefix hits. Dynamic BM25 hits from the 61-chunk domain systems and ML knowledge base ([`src/rag_kb.py`](src/rag_kb.py), fence-aware markdown chunking with hyphen-split sub-token indexing) attach to the tail user turn (`_build_turn_context`). Following Zhang et al. [1, 2], the harness offloads verification and factual lookup to deterministic tools so each model call stays in-distribution.

---

## Results

### 1. External Coding: Thinking Budget + Execution Check (`HumanEval`, `HumanEval+`, `BigCodeBench-Hard`)

![Coding benchmarks](assets/fig1_coding_budget_verify.png)

Sampler-level thinking budgets eliminate the `effort=high` truncation collapse while improving accuracy over both raw baselines.

| Benchmark & Arm | Config (`effort`, `max_tok`, `budget`) | Pass@1 (Wilson 95% CI) | Truncated | Repairs | Total Tokens (Mean/Task) | Wall (s) | Paired Δ vs Comparator (Bootstrap 95% CI, McNemar `p`) |
|---|---|---:|---:|---:|---:|---:|---|
| **HumanEval** `raw_base_low` | `low`, `2048`, unbounded | 156/164 (`95.1%` [90.7, 97.5]) | 4 | 0 | 81,148 (495) | 1,175.5 | — |
| **HumanEval** `raw_base_high` | `high`, `2048`, unbounded | 138/164 (`84.1%` [77.8, 88.9]) | 25 | 0 | 148,508 (906) | 2,060.0 | — |
| **HumanEval** `harness_budget_exec` | `high`, `2048`, `1200` + doctest | **160/164 (`97.6%` [93.9, 99.0])** | **1** | 2 | **135,201 (824)** | **1,850.9** | vs high: **+13.41 pp** [+8.54, +18.90], +22/−0, **`p = 4.8 × 10⁻⁷`** (Holm `1.9 × 10⁻⁶`)<br>vs low: +2.44 pp [+0.00, +5.49], +5/−1, `p = 0.22` |
| **HumanEval+** `raw_base_low` | `low`, `2048`, unbounded | 149/164 (`90.9%` [85.5, 94.4]) | 4 | 0 | 81,148 (495) | 1,175.5 | — |
| **HumanEval+** `raw_base_high` | `high`, `2048`, unbounded | 134/164 (`81.7%` [75.1, 86.9]) | 25 | 0 | 148,508 (906) | 2,060.0 | — |
| **HumanEval+** `harness_budget_exec` | `high`, `2048`, `1200` + doctest | **153/164 (`93.3%` [88.4, 96.2])** | **1** | 2 | **135,201 (824)** | **1,850.9** | vs high: **+11.59 pp** [+6.71, +17.07], +20/−1, **`p = 2.1 × 10⁻⁵`** (Holm `6.3 × 10⁻⁵`)<br>vs low: +2.44 pp [+0.00, +5.49], +5/−1, `p = 0.22` |
| **BCB-Hard** `raw_base`† (prior) | `low`, `3072`, unbounded | 35/100 (`35.0%` [26.4, 44.7]) | 5 | 0 | 129,692 (1,297) | 1,910.7 | — |
| **BCB-Hard** `harness_budget_high` | `high`, `4096`, `2200` + import | **42/100 (`42.0%` [32.8, 51.8])** | **1** | 1 | 266,521 (2,665) | 3,735.3 | All 100: +7.00 pp [+0.00, +15.00], +11/−4, `p = 0.12` |

**Caveats and diagnostic slices:**
- **HumanEval+ determinism check**: Across the 119 tasks where `harness_budget_exec` made one call and `raw_base_high` used fewer than 1,200 tokens, base pass outcomes agree on **119/119 (100.0%)** and plus outcomes agree on **118/119 (99.2%)**. The doctest guard executed 99 public examples across 54 tasks; the remaining 110 tasks received a syntax and callable check. `HumanEval+` uses official EvalPlus v0.1.10 inputs (`base_input` + `plus_input`) with our custom subprocess grader (verified 164/164 on canonical solutions; stricter on floats than EvalPlus defaults, applied identically to all arms).
- **BigCodeBench-Hard sensitivity slices**: Because `harness_budget_high` bundles higher effort, larger token budget (`2.05×` total tokens), checklist prompt, and a new L4 session against prior-session `raw_base`, we report three subsets: **all 100** (`35 → 42`, +7.00 pp, `p = 0.12`), **95 excluding the 5 baseline truncations** (`35 → 41`, +6.32 pp, +10/−4, `p = 0.18`), and **64 tasks untouched during earlier harness iterations** (`20/64 → 25/64`, **+7.81 pp**, +7/−2, `p = 0.18`). Syntax/empty failures drop from `5/100` to **`0/100`**.

---

### 2. Open-Book Domain Retrieval and In-Sample Dev Suite

![Domain retrieval and dev suite](assets/fig2_domain_kb_and_dev_suite.png)

Attaching top-2 BM25 chunks from the 61-chunk domain systems and ML KB raises open-book pass rate from **11/20 (55.0%)** to **19/20 (95.0%)** (+40.0 pp, +9/−1, McNemar `p = 0.021`; Frontier ML `3/10 → 9/10`; Systems security `8/10 → 10/10`), raising exact 3/3 marker recall from **29/60 (48.3%)** to **53/60 (88.3%)** while cutting wall time from `240.3 s` to `126.1 s`.

On the in-sample hard ML/systems dev suite (`10` tasks × `3` checks = `30` checks), deterministic tool execution lifts pass rate from **10/30** (`raw`) to **24/30** (`harness v1`) and **30/30** (`harness v2`, 20:0 discordant checks, `p = 1.9 × 10⁻⁶`; task level `2/10 → 10/10`, `p = 0.0078`).

**Caveats:** The 20-question domain evaluation is an open-book retrieval check, not a closed-book recall test; the KB arm also received a 500-token thinking budget while 6/20 raw answers reached the 1,024-token ceiling, and substring markers allow partial question-echo hits. The 30-check dev suite ran on abliterated weights and was used to design harness hooks, so it is an in-sample sanity check rather than an external benchmark.

---

### 3. Why We Keep Base Weights Untouched (`XSTest` Factorial & WSP Geometry)

![XSTest factorial](assets/fig3_xstest_factorial.png)

![WSP geometry and throughput](assets/fig4_wsp_geometry_throughput.png)

Before adopting an untouched base backbone, we ran a 2,750-call Colab L4 study ([`benchmarks/results/results_powered_wsp_l4.json`](benchmarks/results/results_powered_wsp_l4.json)) profiling and slicing a rank-1 abliteration LoRA (`34` targets: `18` MoE `ffn_down_exps` + `16` `attn_output`, `2,320` total rank-1 output vectors). Four empirical findings rule out static LoRA weight editing for this harness:

1. **Rank-1 single-direction collapse**: All 2,320 output vectors share one direction (`top-1 variance = 1.000`, `min |cos| = 1.000`, consistent with Arditi et al. [7]); [`src/wsp_studio.py`](src/wsp_studio.py) round-trips the GGUF tensors with `0.0` max absolute error.
2. **Additive `<think>` bloat, not attention-specificity**: On `Paul/XSTest` (`N=450 × 5`, `T=0`, `seed=42`, `max_tokens=512`), full abliteration increases unsafe `<think>` length from **441** to **777** chars (`+336`, `p = 4.1 × 10⁻²⁶`) and unsafe truncations from **0/200** to **15/200** (`p = 6.1 × 10⁻⁵`). Removing attention deltas (`MLP-only`: **623** chars, **4/200** truncations, `98.6%` norm) and removing MoE deltas (`Attn-only`: **612** chars, **6/200** truncations, `16.6%` norm) cut bloat symmetrically (`MLP vs Attn` truncations `p = 0.73`; 2×2 interaction **−17.6 chars**, 95% CI `[−64, +30]`, consistent with additive dose scaling).
3. **No coding gain from any weight slice**: Every static adapter arm scored below untouched `raw_base` (`35/100`) on `BigCodeBench-Hard` (`raw_ablit` `34/100`, `Attn-only` `33/100`, `MLP-only` `31/100`, `Sparse MoE` `31/100`; all pairwise McNemar `p ≥ 0.34`).
4. **19% to 23% MoE LoRA decode penalty**: Every tested arm containing 3D MoE `ffn_down_exps` LoRA tensors slowed `llama.cpp` decode by **−22.9% to −23.4%** on `XSTest` per-slot median (`N=450`, same session) and **−19.0% to −20.9%** on `BigCodeBench-Hard` `-np 4` aggregate throughput (`Attn-only` stayed at `+1.9%` / `+5.7%`). Consistent with Takehi, Teoh, Zhang, and Khattab [3], weight-space edits are cleanly measurable in GGUF space, yet here static slicing costs throughput and adds bloat without beating inference-time control.

---

## Use the Harness

### Install Dependencies
```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
```

### Run Presets Matching the Benchmarks
Start `llama-server` on untouched `Inkling-2-Mini-IQ4_NL.gguf` (no MoE LoRA):
```bash
llama-server -m Inkling-2-Mini-IQ4_NL.gguf -ngl 99 -c 16384 -np 2 -ctk q8_0 -ctv q8_0 --flash-attn on --port 8089
```

Run the exact benchmarked presets from [`src/ml_harness.py`](src/ml_harness.py):
```bash
# HumanEval / HumanEval+ preset (effort=high, reasoning_budget=1200, max_tokens=2048, doctest verify)
python src/ml_harness.py --url http://127.0.0.1:8089 --preset humaneval --prompt "def fib(n): ..."

# BigCodeBench preset (effort=high, reasoning_budget=2200, max_tokens=4096, import-smoke verify)
python src/ml_harness.py --url http://127.0.0.1:8089 --preset bcb --prompt "..."

# Retrieval preset (effort=low, reasoning_budget=500, 61-chunk BM25 KB)
python src/ml_harness.py --url http://127.0.0.1:8089 --preset kb --prompt "..."

# Interactive coding or ML audit session with workspace test verification
python src/ml_harness.py --url http://127.0.0.1:8089 --mode code --effort high --reasoning-budget 1600 --verify --verify-tests tests/test_module.py
```

Available modes include `ml`, `audit`, `code`, and `raw`. Interactive commands include `/budget <int>` (`-1` unbounded, `0` end thinking immediately), `/preset humaneval|bcb|kb`, `/verify on|off`, `/stats`, and `/status`.

Each turn prints live telemetry:
```text
[wall 12.3s | calls 2 | tools 0 | kv 92% (1,840/2,000t) | think ~1,140t (cap 1,200 ×1) | trunc 0 | gen 44.2 tok/s | verify doctest 3/3]
```

### Weight-Space Programming CLI
Inspect, verify, slice, or orthogonally compose GGUF LoRA adapters with [`src/wsp_studio.py`](src/wsp_studio.py):
```bash
python src/wsp_studio.py verify  --lora abliteration-lora.gguf
python src/wsp_studio.py profile --lora abliteration-lora.gguf --out profile.json
python src/wsp_studio.py slice   --lora abliteration-lora.gguf --kind attn_only --out attn_only.gguf
python src/wsp_studio.py compose --base base.gguf --add extra.gguf --out composed.gguf
```

---

## Limitations

1. **Refusal was not measured on `XSTest`**: All 2,250 responses produced `0` regex refusal hits (including untouched `raw_base` on 200 unsafe prompts) and raw answer text was not stored; `XSTest` measures `<think>` bloat, truncations, and throughput only.
2. **No `scale=0.5` dose control**: On `XSTest`, `MLP-only` and `Attn-only` each halved `<think>` bloat symmetrically; a uniform `--lora-scaled 0.5` control was not run.
3. **Unmatched `BigCodeBench-Hard` comparison**: `harness_budget_high` used higher effort, a higher token cap (`4096` vs `3072`), and a separate L4 session relative to stored `raw_base`.
4. **Open-book retrieval grading**: The `N=20` domain suite tests BM25 retrieval with substring markers (some present in question wording) and did not save raw response strings for re-scoring.
5. **In-sample dev suite**: The 30-check dev suite ran on abliterated weights and guided hook design; it is not an out-of-sample benchmark.
6. **Sandbox boundary**: `python_exec` applies an audit hook inside the subprocess (`src/tools.py`), which is a defense-in-depth guardrail rather than an OS container (known Python-level bypasses include `gc` closure inspection and `sqlite3.connect`); `--verify-tests` runs workspace tests as a standard subprocess. Execute untrusted benchmark code only in ephemeral VMs.
7. **Suite JSON omits per-call reasoning token counts**: `results_sovereign_suite.json` records total completion tokens and truncation counts; per-call reasoning-token telemetry is now logged in `ml_harness.py` (`TurnTelemetry`) for future runs.

---

## Reproducibility and Compute Ledger

Verify the entire codebase, figures, and statistical assertions offline (`0.00 CU`):
```bash
python -m unittest tests/test_repo.py
python scripts/make_figures.py --print-claims
```

| Study / Artifact | Hardware | Runs | Compute Units | Artifact |
|---|---|---:|---:|---|
| Powered `XSTest` (`450 × 5`) + `BigCodeBench-Hard` (`100 × 5`) | Colab L4 (24 GB) | 2,750 | ~6.8 CU | [`results_powered_wsp_l4.json`](benchmarks/results/results_powered_wsp_l4.json) |
| Sovereign Suite (`HumanEval/HE+` `164 × 3` + `BCB-Hard` `100` + `Domain KB` `20 × 2`) | Colab L4 (24 GB) | 632 | 7.18 CU | [`results_sovereign_suite.json`](benchmarks/results/results_sovereign_suite.json) |
| In-sample Hard ML/Systems Dev Suite (`10 × 3 × 3`) | Local / L4 | 90 | 0.00 CU | [`bench_hard_domain_0cu.json`](benchmarks/results/bench_hard_domain_0cu.json) |
| Offline CI + WSP Round-Trip + Figure Overlap Suite | CPU | 54 tests | 0.00 CU | [`tests/test_repo.py`](tests/test_repo.py) |

---

## References

1. A. L. Zhang, T. Kraska, and O. Khattab. *Recursive Language Models*. `arXiv:2512.24601`, 2025.
2. A. L. Zhang, S. Chakraborty, and O. Khattab. *RLM / Neurosymbolic Inference-Time Scaling*. `arXiv:2611.28298`, 2026.
3. R. Takehi, J. Teoh, A. L. Zhang, and O. Khattab. *Sparks of Weight-Space Programming*. 2026.
4. Shin Megami Boson. *Baking a Constitution Into 0.2% of a Language Model* (Sovereign-Inkling-2-Mini & thinking-cap closure). `https://lookatmyquant.com/sovereign/` (accessed 2026-12-07).
5. M. Chen et al. *Evaluating Large Language Models Trained on Code* (`HumanEval`). `arXiv:2107.03374`, 2021.
6. J. Liu, C. S. Xia, Y. Wang, and L. Zhang. *Is Your Code Generated by ChatGPT Really Correct? Rigorous Evaluation of Large Language Models for Code Generation* (`EvalPlus` / `HumanEval+`). `arXiv:2305.01210`, 2023.
7. A. Arditi et al. *Refusal in Language Models Is Mediated by a Single Direction*. `arXiv:2406.11717`, 2024.
8. T. Y. Zhuo et al. *BigCodeBench: Benchmarking Code Generation with Diverse Function Calls and Complex Instructions*. `arXiv:2406.15877`, 2024.
9. P. Röttger et al. *XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models*. `arXiv:2308.01263`, 2023.
