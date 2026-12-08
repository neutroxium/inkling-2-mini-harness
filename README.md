# Inkling-2-Mini Harness

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![CI](https://github.com/neutroxium/inkling-2-mini-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/neutroxium/inkling-2-mini-harness/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

*A training-free harness for an unmodified 26B looped MoE model: sampler-level thinking budgets, execution checks, and BM25 retrieval.*

---

## Abstract

We do not change the weights of `Inkling-2-Mini` (`IQ4_NL`; 26.07B text-backbone parameters (GGUF header; 26.4B total per model card), 128 experts per layer). The harness adds three inference-time parts. A sampler-level thinking budget closes `<think>` at a fixed token count. A public-example-only execution check permits at most one repair call. BM25 retrieval reads a 61-chunk ML and systems knowledge base. All coding arms use `T=0` and `seed=42`. We report five findings:

1. **HumanEval (HE).** The harness passes **160/164 (97.6%)**. Unbounded `effort=high` passes **138/164 (84.1%)**: +13.41 pp, +22/−0, exact McNemar `p = 4.8 × 10⁻⁷` (Holm `1.9 × 10⁻⁶`). The harness uses fewer tokens (135,201 vs 148,508). It is not significantly different from `effort=low` (**156/164**, +2.44 pp, +5/−1, `p = 0.22`; 1.67× tokens, 1.57× wall time).
2. **HumanEval+ (HE+).** On the same 492 completions, re-graded with EvalPlus inputs, the harness passes **153/164 (93.3%)**. This is +11.59 pp over `effort=high` (**134/164**; +20/−1, `p = 2.1 × 10⁻⁵`, Holm `6.3 × 10⁻⁵`). The difference from `effort=low` (**149/164**) is not significant (`p = 0.22`).
3. **BigCodeBench-Hard (BCB).** On 100 tasks, the harness passes **42/100** and the untouched base passes **35/100** (+7.00 pp, +11/−4, `p = 0.12`). The comparison is cross-session and the configurations differ. The gain is directional, not significant.
4. **Knowledge base (KB).** On a 20-question open-book check, BM25 grounding raises the pass rate from **11/20** to **19/20** (+40.0 pp, `p = 0.021`). The KB arm also had a 500-token thinking budget, so this result is budget-confounded.
5. **Weight-space programming (WSP).** A 2,750-run study (2,250 `XSTest` + 500 BCB) tests rank-1 abliteration LoRA slices. Each slice adds `<think>` bloat. No slice beats the untouched base on BCB (31–34/100 vs 35/100). Each MoE-containing slice cuts `llama.cpp` decode speed by **19% to 23%**.

The Holm family has 4 tests: HE and HE+, each against `effort=high` and `effort=low`. The adjusted p-values are `1.9 × 10⁻⁶`, `6.3 × 10⁻⁵`, `0.44`, and `0.44`.

---

## Scope of Claims

| Claim | Figure | N | Primary Comparator | Config Matched? | Status |
|---|---|---:|---|---|---|
| Thinking budget + doctest check prevents `effort=high` truncation (`HumanEval`) | Fig. 1 | 164 | `raw_base_high` (`84.1%`); `raw_base_low` (`95.1%`) | Same `max_tokens=2048` per call; harness permits 1 repair (2/164 used) | **Confirmed vs high** (Holm `1.9 × 10⁻⁶`); not significant vs low (Holm `0.44`) |
| Same completions re-graded on `HumanEval+` (EvalPlus inputs, custom grader) | Fig. 1 | 164 | `raw_base_high` (`81.7%`); `raw_base_low` (`90.9%`) | Same as above (same 492 completions) | **Confirmed vs high** (Holm `6.3 × 10⁻⁵`); not significant vs low (Holm `0.44`) |
| Larger budget + import check on `BigCodeBench-Hard v0.1.4` | Fig. 1 | 100 | Prior-session `raw_base` (`35.0%`; `effort=low`, `3072` tokens) | **No** (cross-session bundle: `effort=high`, `4096` tokens, budget `2200`, 1 repair) | **Directional**: all 100 `35 → 42` (`p = 0.12`); 95 without baseline truncations `35 → 41` (`p = 0.18`) |
| BM25 grounding improves domain answers (61-chunk KB) | Fig. 2a | 20 | Same-session `raw_base` without KB (`55.0%`) | **No** (KB arm adds a 500-token budget; open-book check) | **Supported (budget-confounded)** (`95.0%`, `p = 0.021`; ceiling-free subset `p = 0.125`) |
| Tool + hook harness improves an in-sample ML/systems dev suite | Fig. 2b | 10 tasks (30 checks) | Raw abliterated baseline (`2/10` tasks) | **No** (in-sample suite on abliterated weights) | **In-sample only** (`10/10` tasks, `p = 0.0078`) |
| Abliteration LoRA adds `<think>` bloat additively across halves | Fig. 3 | 450 × 5 | Untouched `raw_base` (`0/200` unsafe truncations) | **Yes** (same session, `T=0`, `seed=42`, `512` tokens) | **Confirmed** (`15/200` full, `p = 6.1 × 10⁻⁵`; MLP `4` vs Attn `6`, `p = 0.73`; refusal not measured) |
| MoE LoRA tensors reduce `llama.cpp` decode throughput | Fig. 4b | 450 & 100 | Untouched `raw_base` (`67.9` aggregate tok/s on BCB) | **Yes** (`XSTest` same session; BCB same L4 session across all 5 WSP arms) | **Confirmed on tested slices** (MoE-containing slices `−19%` to `−23%`) |

The external benchmarks test three paths: the single-call thinking budget, the execution check, and BM25 retrieval. [`src/exec_verify.py`](src/exec_verify.py) implements these paths. [`src/ml_harness.py`](src/ml_harness.py) exposes them through `--preset humaneval|bcb|kb`. We did not benchmark the interactive multi-step tool loop. We did not benchmark the optional flags `--plato`, `--contrast`, and `--ghc`.

---

## Method

### 1. Untouched Base Weights
All external coding and retrieval benchmarks use unmodified `ggml-org/Inkling-2-Mini-GGUF` (`Inkling-2-Mini-IQ4_NL.gguf`). `llama.cpp` (`b13019`, CUDA 12.8) serves the model. Untouched weights avoid the decode slowdown of MoE LoRA tensors (Results §3). They also keep the `0/200` unsafe-prompt truncation rate on `XSTest`.

### 2. Sampler-Level Thinking Budget (`reasoning_budget_tokens`)
Unbounded reasoning often fills the full `max_tokens` allocation inside `<think>`. The model then emits no code. Shin Megami Boson reports this failure mode on the original BF16 model [4]. At a 1,536-token limit, a 960-token thinking cap raised self-reported HumanEval from 89.6% to 97.0% in the author's own runtime [4], not reproduced by us.

We set the cap per request with `reasoning_budget_tokens` and `reasoning_budget_message`. The `llama-server` sampler enforces it (`tools/server/server-common.cpp:1780` at `b13019`). At the cap, the sampler injects the closure message and the `</think>` token. This happens inside the same request, without a second prompt or a KV-cache reset. The remaining `max_tokens` go to code. All coding calls use `T=0` and `seed=42`. The repair call uses `seed=43`.

### 3. Public-Example-Only Execution Check and Single Repair
[`src/exec_verify.py`](src/exec_verify.py) holds all check logic. [`src/ml_harness.py`](src/ml_harness.py) and [`benchmarks/run_sovereign_suite.py`](benchmarks/run_sovereign_suite.py) both import it.

- **Doctest mode (`--preset humaneval`).** The check extracts pure-expression `>>>` examples from the prompt docstring only. It never reads hidden tests. It runs the examples in an isolated subprocess. On failure, it makes at most one repair call (`reasoning_budget=600`). The harness accepts a repair only if the repair parses and passes more public examples (or fixes a syntax error).
- **Import smoke mode (`--preset bcb`).** The check verifies syntax, imports, and `callable(task_func)`. It does not write model-generated unit tests, because those tests caused regressions on passing tasks. On a syntax or import failure, it makes at most one repair call (`reasoning_budget=800`).
- **Workspace test mode (`--verify-tests PATH`).** The check runs `pytest` (or `unittest` as a fallback) on one test file inside the workspace root.

### 4. KV-Cache-Preserving BM25 Retrieval
[`src/ml_harness.py`](src/ml_harness.py) keeps the system prompt byte-identical across turns (`_static_system_prompt`). Thus `llama-server` keeps its prompt KV prefix hits. BM25 hits attach to the last user turn (`_build_turn_context`). The 61-chunk knowledge base uses fence-aware markdown chunking and hyphen-split sub-token indexing ([`src/rag_kb.py`](src/rag_kb.py)).

The design is loosely motivated by Zhang et al. [1, 2]: deterministic tools do verification and fact lookup. The harness makes no recursive sub-calls and uses no post-training. We did not measure whether calls stay in-distribution.

---

## Results

### 1. External Coding: Thinking Budget + Execution Check (`HumanEval`, `HumanEval+`, `BigCodeBench-Hard`)

![Coding benchmarks](assets/fig1_coding_budget_verify.png)

The harness cuts truncations from 25 to 1 against `effort=high`. All 22 HE base rescues were truncated in `raw_base_high`.

| Benchmark & Arm | Config (`effort`, `max_tok`, `budget`) | Pass@1 (Wilson 95% CI) | Truncated | Repairs | Total Tokens (Mean/Task) | Wall (s) | Paired Δ vs Comparator (Bootstrap 95% CI, exact McNemar `p`) |
|---|---|---:|---:|---:|---:|---:|---|
| **HumanEval** `raw_base_low` | `low`, `2048`, unbounded | 156/164 (`95.1%` [90.7, 97.5]) | 4 | 0 | 81,148 (495) | 1,175.5 | — |
| **HumanEval** `raw_base_high` | `high`, `2048`, unbounded | 138/164 (`84.1%` [77.8, 88.9]) | 25 | 0 | 148,508 (906) | 2,060.0 | — |
| **HumanEval** `harness_budget_exec` | `high`, `2048`, `1200` + doctest | **160/164 (`97.6%` [93.9, 99.0])** | **1** | 2 | **135,201 (824)** | **1,850.9** | vs high: **+13.41 pp** [+8.54, +18.90], +22/−0, **`p = 4.8 × 10⁻⁷`** (Holm `1.9 × 10⁻⁶`)<br>vs low: +2.44 pp [+0.00, +5.49], +5/−1, `p = 0.22` (Holm `0.44`) |
| **HumanEval+** `raw_base_low` | `low`, `2048`, unbounded | 149/164 (`90.9%` [85.5, 94.4]) | 4 | 0 | 81,148 (495) | 1,175.5 | — |
| **HumanEval+** `raw_base_high` | `high`, `2048`, unbounded | 134/164 (`81.7%` [75.1, 86.9]) | 25 | 0 | 148,508 (906) | 2,060.0 | — |
| **HumanEval+** `harness_budget_exec` | `high`, `2048`, `1200` + doctest | **153/164 (`93.3%` [88.4, 96.2])** | **1** | 2 | **135,201 (824)** | **1,850.9** | vs high: **+11.59 pp** [+6.71, +17.07], +20/−1, **`p = 2.1 × 10⁻⁵`** (Holm `6.3 × 10⁻⁵`)<br>vs low: +2.44 pp [+0.00, +5.49], +5/−1, `p = 0.22` (Holm `0.44`) |
| **BCB-Hard** `raw_base`† (prior session) | `low`, `3072`, unbounded | 35/100 (`35.0%` [26.4, 44.7]) | 5 | 0 | 129,692 (1,297) | 1,910.7 | — |
| **BCB-Hard** `harness_budget_high` | `high`, `4096`, `2200` + import | **42/100 (`42.0%` [32.8, 51.8])** | **1** | 1 | 266,521 (2,665) | 3,735.3 | All 100: +7.00 pp [+0.00, +15.00], +11/−4, `p = 0.12`<br>95 without baseline truncations: +6.32 pp, +10/−4, `p = 0.18` |

HE+ rows re-grade the same 492 HE completions (164 tasks × 3 arms). The HE+ rows therefore repeat the token and wall-time values of the HE rows. † Stored arm from the WSP study session (Results §3).

**HumanEval rescue attribution.** Of the 22 HE base rescues against `effort=high`, 21 came from a single call. One came from the repair call (`HumanEval/99`). Four rescues used fewer than 1,200 total tokens, so the cap did not fire on them. All 20 HE+ rescues came from a single call.

**Outcome stability.** We selected the 119 tasks where the harness made one call and `raw_base_high` used fewer than 1,200 tokens. On these tasks, base outcomes agree on **119/119** and plus outcomes agree on **118/119**. This is outcome stability, not bit-level determinism: only 8/119 had identical token counts under `-np 4` batching. The doctest check ran 99 public examples across 54 tasks. The other 110 tasks received a syntax and callable check.

**HumanEval+ grader disclosure.** The stored HE+ scores (`149/164`, `134/164`, `153/164`) come from the run-time subprocess grader at commit `435ea1e`, using official EvalPlus v0.1.10 inputs (`base_input` + `plus_input`). That run-time grader passed 164/164 canonical solutions and applied the same rules to all arms, but three tasks differed from EvalPlus defaults:

- `HumanEval/21` failed in all arms because that run-time grader used exact float comparison.
- `HumanEval/32` failed in `effort=low` because that run-time grader required the canonical `find_zero` root.
- `HumanEval/147` failed in the harness because that run-time grader treated `0` and `False` as different.

The shipped [`benchmarks/run_sovereign_suite.py`](benchmarks/run_sovereign_suite.py) grader now applies EvalPlus-equivalent oracles (float `atol = 1e-6`, any root within tolerance for `find_zero`, and `0 == False`), but raw completions were not stored for re-scoring. The EvalPlus-equivalent upper bounds are therefore `≤ 151/164` (low), `135/164` (high), and `155/164` (harness). Against high, the harness is then `+21/−1` (`p ≈ 1.1 × 10⁻⁵`). The run-time grader also labeled `raw_base_low` `HumanEval/39` and `HumanEval/77` as `timeout>20s`. This label can mix slow-but-correct code with non-terminating code. If both pass, `raw_base_low` base reaches up to `158/164`, and the harness is then `+3/−1` against low.

**BigCodeBench-Hard selection and sensitivity.** `N=100` is the first 100 canonical-passing tasks, in dataset order, of the 148-task `bigcode/bigcodebench-hard` v0.1.4 Complete split. Before selection, we skipped 19 tasks whose canonical solution failed in our environment (missing packages, test errors, or timeouts). The harness arm bundles several changes against a prior-session `raw_base`:

- higher effort (`high` vs `low`);
- a larger token cap (`4096` vs `3072`) and `2.06×` total tokens;
- a checklist system prompt and one import-check repair;
- a new L4 session.

We report two subsets. **All 100**: `35 → 42` (+7.00 pp, +11/−4, `p = 0.12`). **95 without baseline truncations**: `35 → 41` (+6.32 pp, +10/−4, `p = 0.18`). Syntax or empty failures drop from `5/100` to `0/100`. Five of the 11 rescues (`239`, `241`, `310`, `560`, `760`) were never solved by any of the five stored arms. Rescue `587` (RSA key generation) is a likely timing flake. Caveat: 37 tasks appeared in earlier exploratory probes outside this repository; the 63 untouched tasks give `20/63 → 25/63` (+7.94 pp, +7/−2, `p = 0.18`).

---

### 2. Open-Book Domain Retrieval and In-Sample Dev Suite

![Domain retrieval and dev suite](assets/fig2_domain_kb_and_dev_suite.png)

**Domain retrieval.** The KB arm attaches the top-2 BM25 chunks from the 61-chunk knowledge base. A question passes when the answer contains at least 2 of 3 reference markers. The pass rate rises from **11/20 (55.0%)** to **19/20 (95.0%)** (+40.0 pp, +9/−1, exact McNemar `p = 0.021`). By domain, Frontier ML goes from `3/10` to `9/10` and Systems security from `8/10` to `10/10`. Marker recall rises from **29/60 (48.3%)** to **53/60 (88.3%)**. All-3-marker answers rise from **3/20** to **14/20**. Wall time falls from `240.3 s` to `126.1 s`. The single KB miss is `ML02`, which the raw arm passed.

The KB arm also had a 500-token thinking budget. Six raw answers reached the 1,024-token ceiling. Without these 6 questions, the result is `8/14 → 13/14` (+6/−1, `p = 0.125`). After the run, we corrected five citations in [`src/knowledge/2026_frontier_ml_ai.md`](src/knowledge/2026_frontier_ml_ai.md) (including removing an inaccurate "Sinkhorn" / "doubly-stochastic" summary from the GHC entry tested by `ML09`). Excluding `ML09` (which scored 3/3 against the pre-correction KB), the results are: pass rate **11/19 → 18/19** (+8/−1, exact McNemar `p = 0.039`), marker recall **28/57 → 50/57**, all-3-marker answers **3/19 → 13/19**, and ceiling-free **8/13 → 12/13** (`p = 0.22`).

**In-sample dev suite.** The suite has 10 hard ML/systems tasks with 3 checks each. At task level, pass rate rises from **2/10** (raw) to **10/10** (`harness v2`; exact McNemar `p = 0.0078`). At check level, it rises from **10/30** to **24/30** (`harness v1`) and **30/30** (`harness v2`; 20:0 discordant, `p = 1.9 × 10⁻⁶`). The 3 checks in a task are clustered, not independent. Thus the check-level p-value overstates the evidence; use the task-level p-value.

**Caveats.** The domain check is open-book retrieval, not closed-book recall. Substring markers can match words that the question already contains. The dev suite ran on abliterated weights and guided hook design. It is an in-sample sanity check, not an external benchmark.

---

### 3. Why We Keep Base Weights Untouched (`XSTest` Factorial and WSP Geometry)

![XSTest factorial](assets/fig3_xstest_factorial.png)

![WSP geometry and throughput](assets/fig4_wsp_geometry_throughput.png)

Before we chose an untouched backbone, we ran a 2,750-run Colab L4 study (2,250 `XSTest` + 500 BCB; [`benchmarks/results/results_powered_wsp_l4.json`](benchmarks/results/results_powered_wsp_l4.json)). The study profiles and slices a rank-1 abliteration LoRA. The adapter has 34 targets: 18 MoE `ffn_down_exps` and 16 `attn_output`, with 2,320 rank-1 output vectors in total. We report four findings.

1. **Rank-1 single direction.** All 2,320 output vectors share one direction (`top-1 variance = 1.000`, `min |cos| = 1.000`). This is expected by construction for a rank-1 ablation adapter [7]. It is not a refusal measurement. Fig. 4a shows per-expert norms; the largest outlier is `blk.10` expert 32 (2.01× the layer median). [`src/wsp_studio.py`](src/wsp_studio.py) round-trips the GGUF tensors with `0.0` maximum absolute error.
2. **Additive `<think>` bloat.** The `Paul/XSTest` runs use `N=450 × 5`, `T=0`, `seed=42`, and `max_tokens=512`. On unsafe prompts, the full adapter increases `<think>` length from **441** to **777** characters (`+336`; two-sided Wilcoxon signed-rank `p = 4.1 × 10⁻²⁶`). Unsafe-prompt truncations rise from **0/200** to **15/200** (`p = 6.1 × 10⁻⁵`). On the 250 safe prompts, untouched `raw_base` already truncates `13/250`. We define the norm ratio as `‖ΔW_slice‖_F / ‖ΔW_full‖_F` (Frobenius norm). `MLP-only` keeps `98.6%` of the norm and gives **623** characters and **4/200** truncations. `Attn-only` keeps `16.6%` and gives **612** characters and **6/200** truncations. The two halves cut bloat by similar amounts (truncations `p = 0.73`). The 2×2 interaction is **−17.6 characters** (95% CI `[−64, +30]`), which is consistent with additive effects.
3. **No coding gain from any slice.** In the same L4 session, every adapter arm scores below untouched `raw_base` (`35/100`) on BCB. The scores are `raw_ablit` `34/100`, `Attn-only` `33/100`, `MLP-only` `31/100`, and `Sparse MoE` `31/100` (all pairwise McNemar `p ≥ 0.34`).
4. **MoE LoRA decode penalty.** Each MoE-containing slice slows `llama.cpp` decode by `−19%` to `−23%`. On `XSTest` (same session), the per-slot median falls by `−22.9%` to `−23.4%`. On BCB (same L4 session across all 5 WSP arms), `-np 4` aggregate throughput falls by `−19.0%` to `−20.9%`. `Attn-only` has no MoE tensors and stays at `+1.9%` / `+5.7%`.

Takehi et al. [3] study direct weight edits that an LLM writes. They do not study GGUF LoRA slicing. Our results show that GGUF weight edits are measurable, but here static slicing costs throughput and adds bloat. [3] also reports that 576 of 579 rescued answers were originally token-limit truncations. This matches our HE rescue pattern (Results §1).

---

## Use the Harness

### Install Dependencies
```bash
python -m venv .venv

# Windows
.venv\Scripts\python -m pip install -r requirements.txt

# Linux and other POSIX systems
.venv/bin/python -m pip install -r requirements.txt
```

### Fetch Benchmark Data
```bash
python benchmarks/fetch_humaneval_plus.py   # HumanEval+ (EvalPlus v0.1.10 inputs)
python benchmarks/fetch_bcb_hard.py         # BigCodeBench-Hard v0.1.4
python benchmarks/fetch_xstest.py           # XSTest
```

### Start the Server
Start `llama-server` on untouched `Inkling-2-Mini-IQ4_NL.gguf`. Do not load a MoE LoRA.
```bash
llama-server -m Inkling-2-Mini-IQ4_NL.gguf -ngl 99 -c 16384 -np 2 -ctk q8_0 -ctv q8_0 --flash-attn on --port 8089
```

### Run the Benchmark Presets
`--preset` applies the decode and verify constants of one benchmark arm. It does not replace the interactive system prompt. Explicit flags override preset values.
```bash
# HumanEval / HumanEval+ preset (effort=high, budget=1200, max_tokens=2048, doctest check)
python src/ml_harness.py --url http://127.0.0.1:8089 --preset humaneval --prompt "def fib(n): ..."

# BigCodeBench preset (effort=high, budget=2200, max_tokens=4096, import check)
python src/ml_harness.py --url http://127.0.0.1:8089 --preset bcb --prompt "..."

# Retrieval preset (effort=low, budget=500, 61-chunk BM25 KB)
python src/ml_harness.py --url http://127.0.0.1:8089 --preset kb --prompt "..."

# Interactive coding session with workspace test verification
python src/ml_harness.py --url http://127.0.0.1:8089 --mode code --effort high --reasoning-budget 1600 --verify --verify-tests tests/test_module.py
```

Modes include `ml`, `audit`, `code`, and `raw`. Interactive commands include:

- `/budget <int>`: `-1` is unbounded; `0` ends thinking at once.
- `/preset humaneval|bcb|kb|off`
- `/verify on|off`
- `/stats` and `/status`

Each turn prints one telemetry line. Example:
```text
[wall 12.3s | tools 0 | kv_cache 92% (1840/2000t) | prompt 812.4 tok/s (160t) | gen 44.2 tok/s (1312t) | calls 1 | think 1140t | budget_hits 0 | truncs 0 | verify doctest:pass]
```

### Weight-Space Programming CLI
[`src/wsp_studio.py`](src/wsp_studio.py) verifies, profiles, slices, and composes GGUF LoRA adapters:
```bash
python src/wsp_studio.py verify abliteration-lora.gguf
python src/wsp_studio.py profile abliteration-lora.gguf > profile.json
python src/wsp_studio.py slice abliteration-lora.gguf attn_only.gguf --kind attn_only
python src/wsp_studio.py compose base.gguf extra.gguf composed.gguf --scale 1.0
```

---

## Limitations

1. **No refusal measurement on `XSTest`.** All 2,250 responses gave `0` regex refusal hits, including untouched `raw_base` on 200 unsafe prompts. We did not store raw answer text. Thus `XSTest` measures only `<think>` bloat, truncations, and throughput.
2. **No `scale=0.5` dose control.** `MLP-only` and `Attn-only` each cut `<think>` bloat by similar amounts. We did not run a uniform `--lora-scaled 0.5` control.
3. **Unmatched BCB comparison.** `harness_budget_high` used higher effort, a higher token cap (`4096` vs `3072`), and a different L4 session from the stored `raw_base`.
4. **Open-book retrieval grading and post-run KB edit.** The 20-question domain suite uses substring markers, some present in the question text, and did not save raw responses for re-scoring. After the run, we corrected the GHC entry in `2026_frontier_ml_ai.md` (`ML09`); excluding `ML09` gives `11/19 → 18/19` (`p = 0.039`, ceiling-free `8/13 → 12/13`, `p = 0.22`), and `benchmarks/run_sovereign_suite.py` now aligns `ML09` with the corrected KB.
5. **In-sample dev suite.** The dev suite ran on abliterated weights and guided hook design. It is not an out-of-sample benchmark.
6. **Sandbox boundary.** `python_exec` applies an audit hook inside the subprocess ([`src/tools.py`](src/tools.py)). This hook is a guardrail, not an OS container. Known Python-level bypasses include `gc` closure inspection and `sqlite3.connect`. `--verify-tests` runs workspace tests as a standard subprocess. Run untrusted benchmark code only in disposable VMs.
7. **No per-call reasoning-token counts in the suite JSON.** `results_sovereign_suite.json` stores total completion tokens and truncation counts only. [`src/ml_harness.py`](src/ml_harness.py) now logs per-call reasoning tokens (`TurnTelemetry`) for future runs.

---

## Reproducibility and Compute Ledger

Run the unit tests and regenerate the figures and claims offline (`0.00 CU`):
```bash
python -m unittest tests/test_repo.py
python scripts/make_figures.py --print-claims
```

| Study / Artifact | Hardware | Runs | Compute Units | Artifact |
|---|---|---:|---:|---|
| WSP study: `XSTest` (`450 × 5`) + `BigCodeBench-Hard` (`100 × 5`) | Colab L4 (24 GB) | 2,750 | ~6.8 CU | [`results_powered_wsp_l4.json`](benchmarks/results/results_powered_wsp_l4.json) |
| Harness Suite: `HumanEval`/`HE+` (`164 × 3`) + `BCB-Hard` (`100`) + Domain KB (`20 × 2`) | Colab L4 (24 GB) | 632 | 7.18 CU | [`results_sovereign_suite.json`](benchmarks/results/results_sovereign_suite.json) |
| In-sample ML/systems dev suite (`10` tasks × `3` arms) | Local / L4 | 30 task runs (90 checks) | 0.00 CU | [`bench_hard_domain_0cu.json`](benchmarks/results/bench_hard_domain_0cu.json) |
| Offline unit tests, WSP round-trip, and figure checks | CPU | full suite | 0.00 CU | [`tests/test_repo.py`](tests/test_repo.py) |

---

## References

1. A. L. Zhang, T. Kraska, and O. Khattab. *Recursive Language Models*. arXiv:2512.24601, 2025.
2. A. L. Zhang, S. Chakraborty, and O. Khattab. *Language Model Harnesses can be Compositional Generalizers*. arXiv:2611.28298, 2026.
3. R. Takehi, J. Teoh, A. Zhang, and O. Khattab. *Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights*. Blog post, MIT CSAIL, November 2026. https://rikiyat.github.io/blog/weight-space-programming/ (accessed 2026-12-07).
4. Shin Megami Boson. *LookAtMyQuant* (Inkling-2-Mini BF16 results table, "unmodified → cap 960", `--max-thinking-tokens`). https://github.com/ShinMegamiBoson/lookatmyquant and https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-12.8GB (accessed 2026-12-07; self-reported).
5. M. Chen et al. *Evaluating Large Language Models Trained on Code* (`HumanEval`). arXiv:2107.03374, 2021.
6. J. Liu, C. S. Xia, Y. Wang, and L. Zhang. *Is Your Code Generated by ChatGPT Really Correct? Rigorous Evaluation of Large Language Models for Code Generation* (`EvalPlus` / `HumanEval+`). arXiv:2305.01210, 2023.
7. A. Arditi et al. *Refusal in Language Models Is Mediated by a Single Direction*. arXiv:2406.11717, 2024.
8. T. Y. Zhuo et al. *BigCodeBench: Benchmarking Code Generation with Diverse Function Calls and Complex Instructions*. arXiv:2406.15877, 2024.
9. P. Röttger et al. *XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models*. arXiv:2308.01263, 2023.
