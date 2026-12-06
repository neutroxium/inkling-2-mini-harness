# Quantitative ML & Hardware Quick Reference

## Common GPU Specs (for Roofline & Capacity Audits)
| GPU | VRAM | FP16/BF16 Tensor Peak | Memory BW | Ridge Point (BF16) |
|---|---:|---:|---:|---:|
| NVIDIA T4 | 16 GB | 65 TFLOPS | 320 GB/s | ~203 FLOP/B |
| NVIDIA L4 | 24 GB | 121 TFLOPS (dense) | 300 GB/s | ~403 FLOP/B |
| NVIDIA A100 40/80GB | 40 / 80 GB | 312 TFLOPS | 1,555 / 2,039 GB/s | ~153–201 FLOP/B |
| NVIDIA H100 SXM | 80 GB | 989 TFLOPS | 3,350 GB/s | ~295 FLOP/B |
| Consumer DDR5 Dual-Ch CPU | 32–64 GB | ~1–3 TFLOPS (AVX2/512) | ~60–90 GB/s | ~20–40 FLOP/B |
| AMD RX 9060 XT (8GB) | 8 GB | ~50+ TFLOPS (FP16) | ~320 GB/s | ~160 FLOP/B |

## Quantization Size & Bandwidth Estimates
- Bytes per weight: `FP32 = 4.0`, `BF16/FP16 = 2.0`, `FP8/Q8_0 = 1.0–1.06`, `Q4_K_M = 0.60`, `IQ4_XS = 0.53` (4.25 bpw), `Q2_K = 0.35`.
- Example (`Inkling-2-Mini`, 26.07B total, ~3B active, IQ4_XS 4.25 bpw):
  - Total GGUF size: ~15.0 GB (fits easily in 24 GB L4 VRAM or 32 GB system RAM).
  - Active weights per token: ~1.6–2.0 GB -> On 70 GB/s CPU RAM, theoretical bandwidth ceiling ~35 tok/s; with `--no-repack` + MoE overhead + LoRA, ~10–15 tok/s is realistic; on 300 GB/s L4 GPU, ~80–120+ tok/s.

## LoRA & Scaling Quick Math
- LoRA trainable params per linear layer $(d_{\text{in}}, d_{\text{out}})$ with rank $r$: $r(d_{\text{in}} + d_{\text{out}})$.
- Effective scaling factor: $\Delta W = \frac{\alpha}{r} B A$ (with rsLoRA: $\frac{\alpha}{\sqrt{r}} B A$).
- Chinchilla compute-optimal dense ratio: $D \approx 20 N$ tokens (though inference-heavy small models are routinely overtrained to $100N\text{–}1000N+$ tokens).
- MuP (Maximal Update Parametrization): Scale hidden learning rates as $1/\text{width}$, output layer init/LR as $1/\text{width}$, enabling width-invariant HP transfer.

## Statistical Rigor for Audits
- Binary accuracy standard error: $\text{SE} = \sqrt{\frac{p(1-p)}{n}}$. For $n=100$ at $p=0.70$, $\text{SE} = 4.58\%$ (95% CI is $\pm 9.0$ pp!).
- Always use paired tests (paired bootstrap or McNemar's exact test) when comparing two models on the same evaluation items.
