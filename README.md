# Cortex-Nexus — Supplementary Code and Data

**Paper:** *Cortex-Nexus: Domain-Specific Emotional Prompt Engineering for Large
Language Models — A Systematic Empirical Study Across Technical and Code
Generation Tasks.*
**Author:** Maximiliano Rodrigo Speranza (Independent Researcher, Buenos Aires, Argentina).
**Venue:** *PeerJ Computer Science* (manuscript 138627).
**Archive:** Zenodo DOI [10.5281/zenodo.19752189](https://doi.org/10.5281/zenodo.19752189) ·
**Repository:** https://github.com/SperanzaMax/Cortex-Nexus

This repository is the **reproducibility package** for the paper. It contains the
raw experimental logs (912 evaluation cycles), the experimental engine that
produced them, the analysis script, and the instructions to regenerate every
statistic reported in the manuscript.

---

## 1. Description

Cortex-Nexus tests whether injecting a simulated *affective/cognitive state* into
an LLM system prompt changes output quality, and whether the optimal state is
**domain-specific**. Each evaluation *cycle* runs the same task through two
system prompts — an **experimental** prompt carrying the emotional injection and
a **neutral control** prompt — and a blind LLM judge scores both. The per-cycle
outcome is the score difference `Delta = Score_exp - Score_ctl`.

The study reported in the paper is the confirmatory program of **eight phases
(V3C–V6B), n = 912 valid cycles**, run on a **mid-tier** generative model
(Llama-3.3-70B) with a **stronger judge** (Qwen-2.5-72B) for code. Two task
domains are analysed:

- **Code generation (Python)** — the primary, positive result.
- **Technical analysis** — reported as a **null** result (no significant effect).

> The philosophical domain and the small-model / frontier-model experiments are
> part of the broader research program but are **out of scope** for this paper;
> their data lives in the full project archive (see the project INDEX).

### Headline verified findings (recomputed from the raw logs by `reproduce_stats.py`)

| Finding | Condition | n | mean Δ | Wilcoxon p | Cohen's d |
|---|---|---:|---:|---:|---:|
| **Mastery is the optimal code emotion** | maestria_tecnica 0.85 (V5C) | 37 | +0.357 | **0.004** | 0.535 |
| **Subtlety effect** (extreme intensity loses significance) | maestria 0.95 (V6A) | 30 | +0.163 | 0.107 (n.s.) | 0.330 |
| **Cognitive interference** (combining emotions cancels the effect) | mastery+precision (V6B) | 40 | +0.131 | 0.219 (n.s.) | 0.217 |
| **Code domain overall** | all code phases (Qwen judge) | 441 | +0.162 | **<0.0001** | 0.237 |
| **Technical domain overall (null)** | all technical phases | 324 | −0.002 | 0.390 (n.s.) | −0.002 |

**Statistical note.** Because the per-cycle Delta is non-normal, all tests use the
**Wilcoxon signed-rank test** (two-sided) against a median of 0; effect size is
**Cohen's d = mean(Δ)/σ(Δ)**. Significance threshold α = 0.05.

---

## 2. Dataset Information

The `data/` folder contains the eight raw log files of the 912-cycle study, one
JSON object per line (JSONL, UTF-8):

| File | Phase | Domain | Emotion(s) tested | Generator (Ente) | Judge | n |
|---|---|---|---|---|---|---:|
| `cycles_v3c_refinement.jsonl` | V3C | code | perfectionism vs. minimalism | Llama-3.3-70B | (pilot) | 128 |
| `cycles_v4a_tecnico.jsonl` | V4A | technical | concentration ladder 0.2–0.95 | Llama-3.3-70B | Mistral-Nemo | 122 |
| `cycles_v4b_code.jsonl` | V4B | code | perfectionism vs. neutral | Llama-3.3-70B | Qwen-2.5-72B | 91 |
| `cycles_v5a_tecnico.jsonl` | V5A | technical | philosophical-optimum transfer | Llama-3.3-70B | Mistral-Nemo | 123 |
| `cycles_v5b_tecnico.jsonl` | V5B | technical | concentration vs. optimum | Llama-3.3-70B | Mistral-Nemo | 98 |
| `cycles_v5c_code.jsonl` | V5C | code | mastery / precision / perfectionism | Llama-3.3-70B | Qwen-2.5-72B | 116 |
| `cycles_v6a_code.jsonl` | V6A | code | mastery intensity ladder 0.3–0.95 | Llama-3.3-70B | Qwen-2.5-72B | 115 |
| `cycles_v6b_code.jsonl` | V6B | code | mastery × precision synergy | Llama-3.3-70B | Qwen-2.5-72B | 119 |
| | | | | | **Total** | **912** |

**Question generator (Interrogator):** `google/gemma-3-4b-it`, with MD5-hash
deduplication so no question repeats within a run.

### Record schema (key fields)

| Field | Type | Meaning |
|---|---|---|
| `tau` | int | Sequential cycle index within the phase |
| `timestamp_utc` | ISO-8601 | UTC time of the cycle |
| `emotion` | string | Injected state (e.g. `maestria_tecnica`, `concentracion`); control has neutral prompt |
| `intensity` | float 0–1 | Injection intensity |
| `domain` | string | `code_python` or `tecnico` |
| `model_interrogador` / `model_ente` / `model_juez` | string | Question-generator / generator / judge model IDs |
| `question`, `category`, `question_source` | string | The task prompt and its metadata |
| `prompt_experimental` / `prompt_control` | string | The two system prompts used in the cycle |
| `ente_response_experimental` / `ente_response_control` | string | The two generated answers |
| `critique_exp` / `critique_ctl` | string | Self-refinement Pass-2 critique (code phases) |
| `judge_<dimension>_exp` / `_ctl` | int 1–10 | Per-dimension judge scores (correctitud, eficiencia, robustez, legibilidad, simplicidad, idiomaticidad for code) |
| `judge_order` | string | Randomised presentation order (`ctl_first` / `exp_first`) — positional-bias control |
| `score_combinado_exp` / `score_combinado_ctl` | float | Weighted aggregate quality score for each response |
| `delta` | float | **Primary outcome:** `score_combinado_exp − score_combinado_ctl` |
| `judge_superior` | string | Judge verdict (`experimental` / `control` / `empate`) |
| `judge_error` | bool | True if the cycle was invalidated (excluded from n) |

**Scoring weights.** Code aggregate = Correctness .25, Efficiency .20, Robustness
.15, Readability .15, Simplicity .15, Idiomaticity .10. Technical aggregate =
unweighted mean of Precision, Completeness, Clarity.

---

## 3. Code Information

```
.
├── data/                     # the 8 JSONL logs (912 cycles)
├── reproduce_stats.py        # regenerates every statistic in the paper
├── STATS_VERIFIED.md         # full recomputed statistics table
├── engine/                   # the experimental loop that produced the data
│   ├── main_v4.py            # orchestrates Interrogator -> Ente x2 -> Judge -> JSONL
│   ├── cycle_v4.py           # single-cycle logic (emotional + control passes)
│   ├── emotions.py           # emotion registry (mastery, precision, concentration, ...)
│   ├── llm_client_cloud.py   # provider client (NVIDIA NIM / OpenRouter, temp=0.0)
│   └── dashboard_v6.py       # Streamlit live-monitoring dashboard
├── cortexnexus/              # installable reference package (CLI + library)
├── cortex_nexus_peerj.tex    # manuscript source
├── peerj.bib                 # bibliography
└── LICENSE                   # MIT
```

- **`engine/`** — the exact scripts that generated `data/`. The loop:
  Interrogator (Gemma-3-4B) generates a deduplicated question → Ente
  (Llama-3.3-70B) answers it twice, once under the emotional prompt and once
  neutral → the self-refinement pipeline (Pass 1 emotional generation → Pass 2
  neutral critique → Pass 3 neutral refinement) is applied for code phases →
  Judge (Qwen-2.5-72B for code, Mistral-Nemo for technical) scores both blindly
  with randomised order → the cycle is appended to a JSONL file.
- **`cortexnexus/`** — a cleaned, installable package exposing the same emotion
  registry, judge and provider abstraction for reuse.

---

## 4. Usage Instructions

### Reproduce the paper's statistics (no API keys needed)

```bash
pip install scipy
python3 reproduce_stats.py --data ./data
```

This reads the 8 JSONL files and prints, per phase and condition, `n`, mean Δ,
σ, the Wilcoxon `W` and `p`, and Cohen's `d`. The output matches the tables in
the manuscript and `STATS_VERIFIED.md`.

### Re-run the experiment (requires API keys)

```bash
export OPENROUTER_API_KEY=...      # or NVIDIA_NIM_API_KEY
cd engine
python3 main_v4.py --phase v5c --emotion maestria_tecnica --intensity 0.85 --domain code
```

All API calls use `temperature = 0.0`, `top_p = 1.0` to minimise stochastic
variance. The judge model must be at least as capable as the generator
("stronger-judge" principle).

---

## 5. Requirements

- **Python** 3.12 (3.11+ works).
- **Reproducing statistics:** `scipy` (Wilcoxon, effect sizes). `pandas` optional.
- **Re-running experiments:** an OpenAI-compatible client and a provider key
  (OpenRouter or NVIDIA NIM). The Interrogator can run locally via Ollama.

```bash
pip install scipy pandas requests
```

---

## 6. Methodology (summary — full detail in the paper)

- **Design:** within-cycle A/B. Each cycle compares the emotional (experimental)
  prompt against a neutral control on the *same* question, controlling for
  question difficulty.
- **Preprocessing:** (1) error filtering (invalid/timeout/empty cycles removed;
  `n` counts valid cycles only); (2) MD5 deduplication of questions;
  (3) emotional-mention scrubbing; (4) scores kept on the judge's native scale;
  (5) `delta = score_exp − score_ctl` per cycle.
- **Assessment metrics** (justified in the paper's Methodology): primary =
  mean per-cycle Δ; statistical validation = **Wilcoxon signed-rank test** +
  **Cohen's d**; secondary = per-dimension score deltas.
- **Bias controls:** blind judge, randomised presentation order, stronger judge,
  fixed decoding temperature.

---

## 7. Citation

```bibtex
@article{speranza2026cortexnexus,
  title   = {Cortex-Nexus: Domain-Specific Emotional Prompt Engineering for Large
             Language Models --- A Systematic Empirical Study Across Technical and
             Code Generation Tasks},
  author  = {Speranza, Maximiliano Rodrigo},
  journal = {PeerJ Computer Science},
  year    = {2026},
  doi     = {10.5281/zenodo.19752189}
}
```

## 8. License & Contribution

Released under the **MIT License** (see `LICENSE`). Contributions welcome: please
open an issue before a pull request; new code should pass `pytest` and follow
PEP 8, and validated emotion parameters should not be changed without documented
justification.

## 9. Contact

**Maximiliano Rodrigo Speranza** — Independent Researcher, Buenos Aires, Argentina
· maximiliano.speranza@gmail.com · UTN-BA (Computer Engineering, enrolled).
