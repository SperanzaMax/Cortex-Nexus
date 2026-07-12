# Length-Control Experiment: Emotional Prompting in Philosophical Tasks

Supplementary, exploratory experiment for the **Cortex-Nexus** project. It tests whether the apparent advantage of emotional prompting on open-ended philosophical questions is a **real quality effect** or an artifact of **response length** and **judge quality**.

## Motivation
In an earlier frontier run, an independent judge (ChatGPT) preferred the emotional condition **15/15** on philosophical questions. But the emotional responses were on average **+62% longer**, and LLM judges are known to have a length bias. This experiment controls for length.

## Design
- **Generator:** DeepSeek (100 philosophical questions), plus a Claude-family generation for the emotional branch.
- **Two branches, identical extension instruction**, differing **only** in one line — the emotional state (`Curiosity 0.95 + mild Frustration 0.20`) vs a neutral "thoughtful respondent". This isolates the emotion from length.
- **Usable subset:** 23 questions where the neutral response is **equal or longer** than the emotional one, so length cannot favor the emotional branch.
- **Blind judging:** responses shown as anonymized A/B, order randomized (balanced 12/11), judges given no information about the hypothesis or the project.

## Judges & results (same 23 responses)

| Judge | Length control | Judge blind to hypothesis | Chose longer | Emotion wins |
|---|---|---|---|---|
| ChatGPT | no | — | (length-inflated) | **15/15** |
| ChatGPT | yes | no | 91% | 10/22 (**null**) |
| Fable 5 | yes | no (primed) | 50% | **19/22** (p=0.001) |
| **Z.ai (GLM)** | yes | **yes** | 42% | **12/12 + 11 ties** (p=0.0005) |

Emotion won **7 times while being the shorter response** under the blind judge (Z.ai).

## Conclusion
- ChatGPT's "null" is an **instrument artifact**: it selects the longer response 91% of the time, so it cannot measure quality.
- Two quality judges (Fable, and the **hypothesis-blind** Z.ai) independently prefer the emotional branch, even when it is shorter.
- **The philosophical effect appears to be real** (concentrated in *rigor*): curiosity+frustration yields higher-quality reasoning, not just longer text.
- **Methodological lesson:** the answer depends on controlling *two* things at once — the length confound **and** judge quality. A confound makes a non-effect look real; a bad judge makes a real effect look null.

## Files
- `responses_emotional.md` / `responses_neutral.md` — raw responses (100 each).
- `judge_prompt_blind.md` — the anonymized prompt given to judges (23 usable questions).
- `key.md` — de-anonymization map (which response was emotional per question).
- `verdicts_chatgpt.txt`, `verdicts_fable.txt`, `verdicts_zai_blind.txt` — raw judge verdicts.
- `analysis.py` — reproduces every number above from the verdicts + key.

## Reproduce
```
python3 analysis.py
```

## Status
Exploratory (n=23, single blind judge so far). A fourth quality blind judge (Gemini) is pending to triangulate. This does **not** modify the main study's claims; the peer-reviewed manuscript scopes the philosophical domain as future work. This experiment is evidence that that future work is warranted.
