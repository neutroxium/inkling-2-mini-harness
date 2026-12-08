# 2025–2026 Frontier ML & AI Knowledge Base

## 1. Looped & Recurrent-Depth Transformers (2025–2026)
- **Inkling-2-Mini (`inkling2_loop`)**: 26.07B total parameter sparse Mixture-of-Experts (128 experts/layer, 2304 hidden dim, 200,058 vocab, 1M trained context) with native looped-depth recurrence and `<think>` reasoning trace support. Quantized `IQ4_XS` is ~15.0 GB (4.25 bpw) and runs at ~10.4 tok/s decode on mid-range CPU (`-march=native --no-repack`) or ~29.4 tok/s decode (~529 tok/s prompt) on an L4 (24 GB VRAM, `IQ4_NL` + LoRA).
- **Training-Free Looped Transformers (`arXiv:2605.23872`, Chen et al., May 2026)**:
  - Views pre-norm transformer blocks as forward Euler steps on a residual ODE and loops a contiguous mid-stack window `[a, b)` with damped sub-steps.
  - Our own audit notes (not claims of the paper):
    - The paper's Eq. (16) "$K$-stage RK" is strictly Order-1 ($C_2 = \frac{(1-\beta)(K-1)}{2K} < 0.5$); higher-order solvers (Heun/RK4, $C_2=0.5$) improve hard tokens but cause severe OOD shift on easy tokens (**Curvature-Shift Tradeoff**: $\Delta\text{NLL}(C_2) \approx -a C_2 + \frac{1}{2} b C_2^2$).
    - Decode-time KV cache handling: `snapshot_crop` leaks cross-iteration KV mismatch (`0.5–1.6` max logit error); `per_pass_replay` eliminates mismatch (`~3e-5` noise floor).
    - Mid-stack **MLP-only looping** often outperforms full Attention+MLP looping on factual/multi-hop recall because looping attention superposes QK/OV circuits across passes.
    - Zero-shot window selection: avoid edge layers where Jacobian spectral norm $\rho > 2.0$; pick mid-stack minimum of block-influence / cosine-aligned drift.
- **LoopCD (`arXiv:2610.02185`, Liu et al., Oct 2026)**: Contrastive decoding across loop depths — contrasts late-loop logits/hidden states against early-loop states ($\ell_{\text{CD}} = \ell^{(K)} + \omega(\ell^{(K)} - \ell^{(k_0)})$) to amplify iterative refinement at near-zero extra FLOPs.
- **Model Carving (`arXiv:2611.27962`, Zheng & Sharma, Nov 2026)**: Learnable scalar sublayer gates let training remove the model's own sublayers (up to 34% fewer FLOPs/token, 1.6x faster decode).

## 2. Weight-Space Geometry, Interpretability & Representation Surgery (2026)
- **Plato's Key (Cheng, Liu, Yau & Ré, Hazy Research, Nov 2026)**: A closed-form centered orthogonal Procrustes rotation ($z_B \approx R (z_A - \mu_A) + \mu_B$; reflections / semi-orthogonal maps allowed, an extra least-squares scale never significantly helps) transfers last-subject-token factual keys between 12 base LLMs from eight families; a rotation fit on just 256 principal components per LLM retains a median 74% of the full rotation's transfer accuracy, and a rotated donor state recovers 18% of the recipient's "dark memories" (facts stored in the weights but not recalled).
- **Grouped Hyper-Connections (GHC, `arXiv:2611.31350`, Li et al., Nov 2026)**: Partitions each branch into parallel groups along attention heads or FFN channels; each group reads its own residual-stream mixture and the group outputs are written back to each stream with learned weights, widening Hyper-Connections' narrow read/write interfaces (+35% training efficiency vs Pre-Norm, +10% vs Identity Hyper-Connections, negligible parameter/memory-access overhead).
- **Directional Abliteration & Rank-1/Low-Rank LoRA Edits**:
  - Orthogonal projection removes a refusal/behavior subspace $r$ via $W' = W - \alpha (W r) r^\top$ (or output-space $I - r r^\top$ on residual-writing projections such as `o_proj` and `ffn_down_exps`).
  - Can be applied cleanly as a lightweight ~30 MB LoRA adapter (`abliteration-lora.gguf`) without re-quantizing base weights, preserving base perplexity (KL ~0.116 on harmless first token) and allowing live scale tuning (`/lora <scale>`).
- **Weight-Space Micromachines (Papailiopoulos, 2026)**: Constructing tiny interpretable algorithmic circuits directly in transformer weight space.

## 3. Pretraining, Post-Training & Verifiable RL (2025–2026)
- **Marin Atlantic-CC v1.0 (Stanford / Marin, Dec 2026)**: 17.1 trillion tokens of openly curated Common Crawl web pretraining data with open quality classifiers and a 281M-token CC-licensed sample (`marin-community/Atlantic-CC-Sample`).
- **DeepSeek-V3 / R1 & Qwen3 / Qwen3.5 Ecosystems**:
  - **MLA (Multi-Head Latent Attention)**: Low-rank joint KV compression ($c_t^{KV} = W^{DKV} h_t$) slashing KV-cache VRAM by 5–10× while keeping RoPE decoupled.
  - **Aux-Loss-Free MoE Load Balancing**: Dynamic per-expert bias adjustment during routing instead of auxiliary loss interference.
  - **GRPO / DAPO / Dr. GRPO**: Critic-free group-relative policy optimization on verifiable rewards (math, code execution, formal proofs). Watch for length bias (Dr. GRPO removes std-div / length normalization artifacts) and reward hacking against sandboxed verifiers.
- **Test-Time Compute & Agentic Verification**:
  - For 4B–30B reasoning models, **execution-verified tool use** (Python/SymPy/code-runner + retrieval + self-check critic) consistently beats raw parameter scaling by 10–30+ points on quantitative ML engineering, math, and systems auditing because it offloads exact arithmetic, tensor shape checking, and evidence inspection from noisy next-token prediction.
- **Self-Play Weight Editing (Nov 2026)**: Demonstrations that small reasoning models (e.g. 4B) trained to propose weight edits on verifiable math tasks can iteratively lift accuracy across sequential editing rounds, though closed-loop stability and out-of-domain retention require strict held-out lockboxes.

## 4. Modern Inference & Quantization Stack (2025–2026)
- **GGUF / llama.cpp**: Supports dynamic mixed-precision quants (`UD-IQ4_XS`, `UD-Q4_K_XL`), runtime LoRA hot-scaling (`POST /lora-adapters`), KV prefix caching (`cache_prompt: true`), and native OpenAI-compatible tool calling + `reasoning_content` streaming.
- **Windows / MinGW `llama.cpp` Gotcha**: On certain WinLibs/MinGW builds with MoE models (`inkling2_loop`), default `CPU_REPACK` can segfault during threadpool init; passing `--no-repack` avoids the crash and loads cleanly in <5 seconds.
