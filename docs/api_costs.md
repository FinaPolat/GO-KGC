# API costs of the evaluation runs

The evaluation (paper, Sect. 7) compares GO-KGC with six API models in two settings: **short texts** (the 2,101 test texts, extraction only) and **documents** (the 237 test documents, full pipeline with entity linking). The GO-KGC models run locally and have no API cost.

## Estimated cost per run

Costs are estimated from the token counts of each run and the providers' list prices. Reasoning tokens are billed as output tokens. The token counts come from each run's reports (`scripts/api_costs.py`) or, where a job was interrupted or run before token counting was added, from its job log.

| Model | Price, input / output (US$ per million tokens) | Short texts (US$) | Documents (US$) |
|---|---|---:|---:|
| GPT-6.2-astra | 8.00 / 40.00 | 51.36 | 137.44 |
| GPT-6-luna | 0.10 / 0.50 | 0.88 | 3.57 ¹ |
| Claude Opus 5.5 | 4.00 / 20.00 | 37.32 | 95.61 ² |
| Claude Haiku 5.5 | 0.10 / 0.50 | 1.70 | 3.49 |
| Gemini 4 Neon | 3.00 / 15.00 | 43.77 | 91.34 ³ |
| Gemini 4 Hydrogen | 1.50 / 7.50 | 19.04 | 43.76 |
| **Total (estimated)** | | **154.07** | **375.21** |

¹ Billed amount of an earlier run with the model's default settings; this run had no token counting.
² Includes a first attempt on a trial key, counted from its job log (billed US$10.04).
³ Partly counted from the log of an interrupted first job.

All API models except GPT-6-luna's document run used low reasoning effort.

## Amounts billed

The providers bill per account, not per run, so the billed amounts cover both settings.

| Billed by | Models | Billed (US$) | Estimated (US$) |
|---|---|---:|---:|
| OpenAI | GPT-6.2-astra, GPT-6-luna | 218.88 | 193.25 |
| UvA proxy | Claude and Gemini models | 375.37 | 336.03 |
| **Total** | | **594.25** | **529.28** |

The billed total is 11% higher than the estimate, because the estimates leave out retries, failed requests, answers taken from a cache, and the requests that checked the budget.

Building the GO-KGC dataset cost a further US$4.43 (anchor annotation with GPT-6-luna; paper, Sect. 3).

## Reproducing the estimates

```
python scripts/api_costs.py          # Markdown tables
python scripts/api_costs.py --csv    # one CSV row per run
```

The script reads the token counts from the run folders and applies the list prices set at its top. Check the prices before quoting them: they change over time.
