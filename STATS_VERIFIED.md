# Estadísticas verificadas — Cortex-Nexus (912 ciclos, V3C–V6B)
Recomputado desde los 8 archivos JSONL. Test: Wilcoxon signed-rank (two-sided) sobre Δ por ciclo; Cohen's d = mean/σ.

| Phase | Condition | n | mean Δ | σ | Wilcoxon W | p | Cohen d | domain | judge |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| v3c_refinement | minimalista_disciplinado / 0.9 | 67 | -0.082 | 1.843 | 487 | 0.7306 | -0.045 | code_python | - |
| v3c_refinement | perfeccionista_obsesivo / 0.85 | 61 | +0.257 | 1.499 | 321 | 0.6451 | +0.172 | code_python | - |
| v4a_tecnico | concentracion / 0.2 | 14 | -0.179 | 1.142 | 43 | 0.8610 | -0.156 | tecnico | mistral-nemo |
| v4a_tecnico | concentracion / 0.5 | 25 | +0.160 | 0.520 | 54 | 0.1662 | +0.308 | tecnico | mistral-nemo |
| v4a_tecnico | concentracion / 0.75 | 37 | -0.157 | 0.831 | 115 | 0.4825 | -0.189 | tecnico | mistral-nemo |
| v4a_tecnico | concentracion / 0.95 | 40 | +0.028 | 0.831 | 216 | 0.7326 | +0.033 | tecnico | mistral-nemo |
| v4b_code | control_neutro / 0.0 | 48 | -0.059 | 0.732 | 388 | 0.9777 | -0.081 | code_python | qwen-2.5-72b-instruct |
| v4b_code | perfeccionista_obsesivo / 0.85 | 43 | +0.036 | 1.020 | 326 | 0.9061 | +0.035 | code_python | qwen-2.5-72b-instruct |
| v5a_tecnico | concentracion / 0.5 | 94 | -0.065 | 0.836 | 982 | 0.8607 | -0.078 | tecnico | mistral-nemo |
| v5a_tecnico | control_neutro / 0.0 | 24 | +0.175 | 0.690 | 40 | 0.2501 | +0.254 | tecnico | mistral-nemo |
| v5b_tecnico | concentracion / 0.5 | 45 | -0.036 | 0.772 | 211 | 0.6573 | -0.046 | tecnico | mistral-nemo |
| v5b_tecnico | curiosidad_mas_friccion / 0.95 | 45 | +0.138 | 0.777 | 175 | 0.0572 | +0.177 | tecnico | mistral-nemo |
| v5c_code | maestria_tecnica / 0.85 | 37 | +0.357 | 0.667 | 61 | 0.0036 | +0.535 | code_python | qwen-2.5-72b-instruct |
| v5c_code | perfeccionista_obsesivo / 0.85 | 30 | -0.158 | 0.510 | 58 | 0.1307 | -0.311 | code_python | qwen-2.5-72b-instruct |
| v5c_code | precision_algoritmica / 0.85 | 49 | +0.150 | 0.511 | 270 | 0.0601 | +0.294 | code_python | qwen-2.5-72b-instruct |
| v6a_code | maestria_tecnica / 0.3 | 27 | +0.404 | 0.886 | 80 | 0.0251 | +0.456 | code_python | qwen-2.5-72b-instruct |
| v6a_code | maestria_tecnica / 0.6 | 29 | +0.371 | 0.713 | 64 | 0.0076 | +0.520 | code_python | qwen-2.5-72b-instruct |
| v6a_code | maestria_tecnica / 0.85 | 29 | +0.205 | 0.354 | 12 | 0.0062 | +0.580 | code_python | qwen-2.5-72b-instruct |
| v6a_code | maestria_tecnica / 0.95 | 30 | +0.163 | 0.495 | 62 | 0.1071 | +0.330 | code_python | qwen-2.5-72b-instruct |
| v6b_code | maestria_mas_precision / 0.85 | 40 | +0.131 | 0.604 | 138 | 0.2190 | +0.217 | code_python | qwen-2.5-72b-instruct |
| v6b_code | maestria_tecnica / 0.85 | 39 | +0.308 | 0.662 | 51 | 0.0081 | +0.465 | code_python | qwen-2.5-72b-instruct |
| v6b_code | precision_algoritmica / 0.85 | 40 | +0.179 | 0.457 | 83 | 0.0182 | +0.391 | code_python | qwen-2.5-72b-instruct |

**Total = 912 ciclos** en 8 archivos.

## Resumen por dominio (código sólido vs técnico null)
- **CODE (juez Qwen-2.5-72B)**: n=441, meanΔ=+0.162, σ=0.683, Wilcoxon p=0.0000, d=+0.237
- **TECHNICAL (juez Mistral Nemo)**: n=324, meanΔ=-0.002, σ=0.812, Wilcoxon p=0.3900, d=-0.002