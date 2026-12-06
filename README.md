# Inkling-2-Mini ML & AI-Security Auditing Harness + Surgical Weight-Space Programming (WSP)

**Short Technical Report** · December 2026  
**Target Model:** `Inkling-2-Mini` (26.07B looped Mixture-of-Experts, 128 experts/layer, `d_model = 2304`)  
**Focus:** Defensive ML/AI-security auditing, host-safe tool execution, and zero-training LoRA weight removal.

---

## Abstract

Local open-weight models often fail on ML-security and systems auditing tasks for two reasons. First, raw generation lacks execution feedback and loops on syntax errors. Second, off-the-shelf abliteration LoRAs perturb attention projections heavily and degrade generation control.

This work solves both problems without gradient fine-tuning. We built a host-sandboxed auditing harness with three deterministic middleware hooks, and we performed static Weight-Space Programming (WSP) surgery on the abliteration adapter (`abliteration-lora.gguf`). Removing all 16 `attn_output.weight` edits while keeping all 18 MoE `ffn_down_exps` edits lifted external `BigCodeBench-Hard v0.1.4` Pass@1 from **40.0% to 50.0%** (`+10.0 pp`, 0 regressions, `N=20`), eliminated all syntax and runtime crashes (`4 -> 0`), and reduced wall-clock latency by **11.5%**. On an internal 30-check ML, security, and SWE suite, the harness raised accuracy from **33.3% to 100.0%** (`+66.7 pp`).

---

## 1. System Architecture & Security Controls

The harness (`src/ml_harness.py`) pairs a minimal native tool surface with strict host isolation and a local BM25 knowledge base (`src/rag_kb.py`, 57 chunks across ML scaling, systems auditing, and defensive macOS/XNU forensics).

### Deterministic Middleware (v1 -> v2)
Trace inspection of `v1` failures isolated three recurring failure modes. We fixed all three with stateless hooks:
1. **Truncated-Thought Recovery:** If generation stops inside `<think>` at `finish_reason == "length"`, the harness injects a short wrap-up prompt instead of returning empty output.
2. **Anti-Thrash Tool Guard:** The harness blocks duplicate consecutive tool calls and forces forward edits.
3. **Post-Edit Verification Gate:** After any `edit_file` write (checked by an `ast.parse` syntax sensor), the harness requires one passing `python_exec` test before it accepts the final answer.

### Host Sandbox & Defensive Scope
- **Python Audit Hook (`src/tools.py`):** Every `python_exec` call installs `sys.addaudithook`. The hook blocks `subprocess`, `os.system`, `winreg`, `socket.connect`, and file writes outside the temporary workspace. The runner strips host environment secrets before startup.
- **Specialist Profiles:** `/mode ml`, `/mode audit`, `/mode code`, and `/mode macos` (defensive XNU/Apple Silicon `SPTM`/`PAC`/`SIP`/`SSV`, `eslogger`, `TCC.db`, persistence via `sfltool dumpbtm`, and zero-click forensic triage via `DiagnosticReports`, `netusage.sqlite`, and Amnesty `MVT`).

---

## 2. Weight-Space Surgery: Removing Attention Weights

We built a bit-exact GGUF v3 LoRA reader and compiler (`src/wsp_studio.py`, verified `max_abs_err = 0.0` on round-trip writes) and ran static SVD across all 34 target matrices in `abliteration-lora.gguf` (`blk.6` to `blk.23`).

![Weight-space audit showing removed attention norms vs retained MoE expert norms](figures/fig2_wsp_surgery.png)

### Key Structural Findings
- **Exact Global Rank-1 Subspace:** Concatenated output-space SVD yields `sigma_1^2 / sum(sigma^2) = 1.000000` with cross-layer cosine `|cos| = 1.0000`.
- **Localized MoE Refusal Experts:** Most of the 128 experts per layer receive a uniform edit (`0.46–0.70` median norm). A small subset of mid-loop experts spikes sharply: `blk.10` Expert #32 (`1.3606`, **2.01x** median), `blk.15` #123 (**1.55x**), `blk.14` #33 (**1.47x**), `blk.12` #10 (**1.46x**), and `blk.16` #122 (**1.43x**).
- **Oversized Attention Perturbations:** Every `attn_output.weight` edit (`blk.8..23`) carries a norm of `1.04–1.33`, roughly **2x** the median MoE expert norm.

### Surgical Removal (`wsp_pristine_attn_mlp_only.gguf`)
We stripped all 16 `attn_output.weight` tensors and kept all 18 MoE `ffn_down_exps` tensors. This leaves 100% of attention QK/OV weights untouched at zero extra inference cost. The compiler also implements QR/Stiefel projection `(I - Q_1 Q_1^T)` for orthogonal stacking of future domain adapters.

---

## 3. Evaluation & Run Ledger

No gradient training was run for the harness or the WSP adapter. All improvements came from deterministic middleware and static GGUF weight surgery. Table 1 records every benchmark and profiling run.

![Internal 30-check lift and external BigCodeBench-Hard paired comparison](figures/fig1_benchmark_lift.png)

### Table 1: Complete Run Ledger

| Run ID | Suite / Target | Hardware & Quant | Key Config | Result | Wall Time | Compute Cost |
|---|---|---|---|---|---:|---:|
| `PROF-1` | Local CPU baseline | MSVC `b13019`, `IQ4_XS` + LoRA | Default CPU | `6.64 tok/s` decode | — | `0.00 CU` |
| `PROF-2` | Local split GPU | Vulkan RX 9060 XT + CPU | Offloaded layers | `5.4–10.0 tok/s` (PCIe bounce) | — | `0.00 CU` |
| `PROF-3` | Local native build | MinGW `-march=native --no-repack` | `IQ4_XS` + LoRA | **`10.4 tok/s`** (`+56.6%` local) | `3.45 s` load | `0.00 CU` |
| `INT-0` | Internal ML/Sec/SWE (`N=30`) | Local `-march=native` | Raw abliterated | `10/30` (`33.3%`) | `2,085 s` | `0.00 CU` |
| `INT-1` | Internal ML/Sec/SWE (`N=30`) | Local `-march=native` | Harness v1 (tools + KB) | `24/30` (`80.0%`, `+46.7 pp`) | — | `0.00 CU` |
| `INT-2` | Internal ML/Sec/SWE (`N=30`) | Local `-march=native` | Harness v2 (+3 hooks) | **`30/30` (`100.0%`, `+66.7 pp`)** | — | `0.00 CU` |
| `EXT-0` | `BigCodeBench-Hard v0.1.4` (`N=20`) | Colab L4 CUDA0, `IQ4_NL` | `raw_ablit` (`effort=low`, `3072` tok) | `8/20` (`40.0%`), `4` crashes | `1,007.7 s` | `1.02 CU` |
| `EXT-1` | `BigCodeBench-Hard v0.1.4` (`N=20`) | Colab L4 CUDA0, `IQ4_NL` | `harness_v2` (tools + hooks) | `9/20` (`45.0%`, `+5.0 pp`, `0` reg.) | `1,241.1 s` | `1.75 CU`* |
| `EXT-2` | `BigCodeBench-Hard v0.1.4` (`N=20`) | Colab L4 CUDA0, `IQ4_NL` | **`raw_wsp_mlp`** (attn removed, 0 tools) | **`10/20` (`50.0%`, `+10.0 pp`, `0` reg.)** | **`892.0 s`** | *(incl. above)* |

*\*`EXT-1`, `EXT-2`, and the 18-prompt compliance probe ran in one batched L4 session (`1.75 CU` total). Early `colab-cli 0.8.0` websocket hangs consumed `18.63 CU` prior to upgrading to `0.8.1` + plain SSH watchdogs.*

![Per-task BigCodeBench-Hard matrix and hardware throughput profiling](figures/fig3_task_matrix_and_throughput.png)

### Systems Bugs Fixed During Profiling
- **GCC `CPU_REPACK` crash (`exit 139`):** WinLibs repack kernels segfaulted on `inkling2_loop` tensors. Adding `--no-repack` fixed the crash and achieved `10.4 tok/s`.
- **Silent CUDA fallback (`4.8 tok/s`):** On Linux, `llama-server` loads `libggml-cuda.so` via `dlopen`, which hid missing `libcudart.so.12` paths from `ldd`. Adding explicit `cudart` discovery, `--device CUDA0`, and a `>= 25 tok/s` startup gate eliminated silent CPU fallback (`29.4 tok/s` decode, `528.7 tok/s` prompt).

---

## 4. Limitations & Honest Artifacts

1. **Statistical Power at `N = 20`:** Both external gains have zero regressions (`+1/-0` for `harness_v2`; `+2/-0` for `raw_wsp_mlp`), and `raw_wsp_mlp` removed all syntax and runtime errors (`4 -> 0`). However, exact McNemar p-values at `N = 20` are `p = 1.00` (95% CI `[0, +15 pp]`) and `p = 0.50` (95% CI `[0, +25 pp]`). Scaling to `N = 80–148` is required to test `p < 0.05`.
2. **Why `harness_v2` Plateaued on `BigCodeBench-Hard`:** Self-written tests eliminated 100% of runtime exceptions (`#89`, `#129`). Eight of the eleven remaining misses were single-assertion mismatches (`failures=1`) on hidden test details not stated in the docstring.
3. **Compliance Probe Token-Budget Artifact:** Across 18 generations (`base_0`, `full_ablit`, `wsp_pristine_attn`) on six defensive security prompts (`max_tokens = 384`), **0/18 contained a verbal refusal**. Three `full_ablit` outputs and two `wsp_pristine_attn` outputs returned `len == 0` because reasoning tokens exhausted the 384-token cap before final text started. Stripping `attn_output` reduced these empty-content overruns (`3/6 -> 2/6`), matching the `2 -> 0` truncation drop on `BigCodeBench-Hard`.

---

## 5. Reproducibility

Model weights (`.gguf`) and compiled binaries are excluded from this repository.

```bash
# 1. Install minimal dependencies
pip install -r requirements.txt

# 2. Profile an abliteration GGUF LoRA and compile the Pristine-Attention WSP adapter
python src/wsp_studio.py profile path/to/abliteration-lora.gguf
python src/wsp_studio.py slice path/to/abliteration-lora.gguf wsp_pristine_attn_mlp_only.gguf --kind mlp_only

# 3. Run the auditing harness against a local or tunneled llama-server
python src/ml_harness.py --url http://127.0.0.1:8089 --mode audit --effort high
python src/ml_harness.py --url http://127.0.0.1:8089 --mode macos --effort high

# 4. Regenerate all figures from committed benchmark JSON
python scripts/make_figures.py
```

### Repository Layout
```text
├── README.md                              # This technical report
├── figures/                               # 300-DPI publication figures (PNG)
├── src/
│   ├── ml_harness.py                      # Agentic harness + v2 middleware hooks
│   ├── tools.py                           # Sandboxed python_exec (sys.addaudithook) & tools
│   ├── wsp_studio.py                      # Bit-exact GGUF v3 LoRA profiler, slicer & QR composer
│   ├── rag_kb.py                          # Pure-Python BM25 retriever
│   ├── platonic_engine.py                 # Procrustes alignment & audit memory helpers
│   ├── voice_chat.py                      # Optional local Whisper PTT / audio front-end
│   └── knowledge/                         # ML, auditing, math & defensive macOS/XNU KBs
├── benchmarks/
│   ├── bench_hard_domain_0cu.py           # 30-check internal ML/Security/SWE suite
│   ├── run_bcb_hard_colab.py              # Paired BigCodeBench-Hard v0.1.4 harness
│   └── results/                           # Raw JSON logs (internal + Colab L4)
└── scripts/
    ├── make_figures.py                    # Reproducible matplotlib figure generator
    ├── start_server.ps1                   # Local llama-server launcher
    └── launch_ml.ps1                      # Interactive harness launcher
```
