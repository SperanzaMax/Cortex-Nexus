# Length-Control Experiment: Emotional Prompting in Philosophical Tasks

Supplementary, exploratory experiment for the **Cortex-Nexus** project. It tests whether the apparent advantage of emotional prompting on open-ended philosophical questions is a **real quality effect** or an artifact of **response length** and **judge quality/bias**.

## Motivation
An earlier frontier run had an independent judge (ChatGPT) prefer the emotional condition **15/15** on philosophical questions — but the emotional responses were on average **+62% longer**, and LLM judges have a documented length bias. This experiment controls for length and then varies the judge.

## Design
- **Two branches, identical extension instruction**, differing **only** in one line — the emotional state (`Curiosity 0.95 + mild Frustration 0.20`) vs a neutral "thoughtful respondent". This isolates the emotion from length.
- **Generation:** both branches were requested with the same model (DeepSeek), in separate conversations, with the same length instruction (250-300 words).
- **Usable subset:** the **first 23 of 100 questions** (orig #1-23 in `key.md`). From question 24 on, the neutral branch collapsed in length (mean 56 words vs 366 in questions 1-23), so those items were discarded. Within the 23 used, the neutral response is on average **longer** than the emotional one (366 vs 311 words; neutral equal or longer in 15 of 23), so length works *against* the emotional branch, not for it.
- *Correction (2026-11-23):* an earlier version of this README described the subset as "23 questions where the neutral response is equal or longer than the emotional one". That was inaccurate; the description above matches `key.md` and the response files. Results are unchanged.
- **Blind judging:** anonymized A/B, order randomized (balanced 12/11); judges given no information about the hypothesis or the project.
- **Four judges**, audited for length bias and position bias.

## Results (same 23 responses, four judges)

Note on ChatGPT: its prompt (`judge_prompt_blind.md`) gave no information about how the responses were produced, but it was not recorded whether that conversation was free of earlier discussion of the project.

| Judge | Blind to hypothesis | Chose longer | Position A | Emotion wins | Binomial |
|---|---|---|---|---|---|
| ChatGPT | by prompt (see note) | **91%** | 77% | 10 vs 12 (+1 tie) | p=0.83 (ns) |
| Gemini | yes | 75% | 80% | 13/20 | p=0.26 (ns) |
| Fable 5 | no (primed) | 50% | 59% | 19/22 | p=0.001 |
| **Z.ai (GLM)** | **yes** | **42%** | **50%** | **12/12 (+11 ties)** | p=0.0005 |

**Key pattern:** the cleaner the judge (the less it is swayed by length), the more strongly the emotional branch wins. The only judge that is *both* blind to the hypothesis *and* free of detectable length/position bias — Z.ai — favors emotion 12/0, and the emotional response was the **shorter** one in 7 of those wins.

## Conclusion (calibrated)
- ChatGPT's "null" is an **instrument artifact** (selects the longer response 91% of the time).
- The two cleanest judges (Z.ai, blind and unbiased; Fable, unbiased but primed) both strongly favor emotion; the two length-biased judges (ChatGPT, Gemini) do not.
- The philosophical effect (concentrated in *rigor*) is **strongly suggestive of being real**, but it rests heavily on a single fully-clean judge (Z.ai). It is **not** definitively closed: robust certainty would require several blind, low-length-bias judges agreeing.
- **Methodological lesson:** the measured "effect" depends on controlling *two* things at once — the length confound **and** judge bias. A confound makes a non-effect look real; a biased judge makes a real effect look null or weak. Judge cleanliness is itself the decisive variable.

## Files
- `responses_emotional.md` / `responses_neutral.md` — raw responses (100 each).
- `judge_prompt_blind.md` — the anonymized prompt given to judges (23 usable questions).
- `key.md` — de-anonymization map.
- `verdicts_chatgpt.txt`, `verdicts_fable.txt`, `verdicts_zai_blind.txt`, `verdicts_gemini_blind.txt` — raw judge verdicts.
- `analysis.py` — reproduces every number above.

## Reproduce
```
python3 analysis.py
```

## Status
Exploratory (n=23). Does **not** modify the main study's claims; the peer-reviewed manuscript scopes the philosophical domain as future work — this experiment is evidence that that future work is warranted, and a caution about judge selection in LLM-as-judge evaluation.
