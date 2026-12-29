# Check of the reproduction runs against the paper

Computed on 29 Dec 2026 with `scripts/summarize_runs.py` from the saved predictions of each run.

| Dataset | Retriever | Run by | Questions | EM (ours) | F1 (ours) | EM (paper) | F1 (paper) | Status |
|---|---|---|---|---|---|---|---|---|
| 2Wiki | BM25 | Nurislom | 1,000 | 41.5 | 48.8 | 41.7 | 48.6 | matches |
| 2Wiki | E5 | Nurislom | 1,000 | 39.7 | 47.0 | 39.0 | 45.3 | matches |
| HotpotQA | BM25 | Almarua | – | – | – | 43.3 | 56.5 | predictions not in the repository yet |
| TriviaQA | BM25 | Bhaskar | – | – | – | 72.0 | 77.9 | predictions not in the repository yet |

With 1,000 questions, the standard error of EM is about 1.6 points, so the 2Wiki differences are within the expected noise.

## What was checked in the 2Wiki files
- Both files hold 1,000 different questions, the same ones in the same order, with no repeated question or turn.
- Every question has an answer. No question uses more than 4 retrievals or more than 6 new pages per retrieval.
- EM and F1 were computed again from the predictions and agree with `results/2wiki/README.md`.

## Repeated run
Farkhodjon ran the first 32 questions again with BM25 on Kaggle T4 x2 (29 Dec 2026, `notebooks/s2g_t4x2_kaggle.ipynb`).
Every value in the summary table is the same as in Nurislom's run on these questions:

| Run | Questions | EM | F1 | All gold pages found | Stops too early | Continues although all pages are there |
|---|---|---|---|---|---|---|
| Nurislom | 32 | 50.0 | 54.2 | 71.88% | 3.64% | 87.72% |
| Farkhodjon | 32 | 50.0 | 54.2 | 71.88% | 3.64% | 87.72% |

## How the released judge behaves on 2Wiki

| Retriever | All gold pages found | Stops too early | Continues although all pages are there | Never finds the evidence sufficient |
|---|---|---|---|---|
| BM25 | 64.8% | 2.7% | 81.4% | 68.1% |
| E5 | 63.0% | 3.5% | 88.1% | 74.3% |

"Stops too early" and "continues" are shares of the judge's decisions after the first retrieval. As in Section 4.5.2 of
the paper, the evidence counts as sufficient once all gold pages have been retrieved.

The judge rarely stops too early, but on 2Wiki it often keeps searching when it already has every page. It was trained
on HotpotQA only. This is what the new judges in E1 and E2 are compared on, next to EM and F1.
