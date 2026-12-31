# Check of the reproduction runs against the paper

Computed on 29 Dec 2026 (HotpotQA added on 30 Dec, TriviaQA on 31 Dec) with `scripts/summarize_runs.py` from the saved predictions of each run.

| Dataset | Retriever | Run by | Questions | EM (ours) | F1 (ours) | EM (paper) | F1 (paper) | Status |
|---|---|---|---|---|---|---|---|---|
| 2Wiki | BM25 | Nurislom | 1,000 | 41.5 | 48.8 | 41.7 | 48.6 | matches |
| 2Wiki | E5 | Nurislom | 1,000 | 39.7 | 47.0 | 39.0 | 45.3 | matches |
| HotpotQA | BM25 | Almarua | 1,000 | 44.1 | 56.7 | 43.3 | 56.5 | matches |
| TriviaQA | BM25 | Bhaskar | 1,000 | 71.4 | 77.6 | 72.0 | 77.9 | matches |

With 1,000 questions, the standard error of EM is about 1.6 points, so all differences from the paper are within the expected noise.

## What was checked in the 2Wiki files
- Both files hold 1,000 different questions, the same ones in the same order, with no repeated question or turn.
- Every question has an answer. No question uses more than 4 retrievals or more than 6 new pages per retrieval.
- EM and F1 were computed again from the predictions and agree with `results/2wiki/README.md`.

## What was checked in the HotpotQA file
- It holds 1,000 different questions with no repeated question or turn.
- Every question has an answer. No question uses more than 4 retrievals or more than 6 new passages per retrieval.
- EM and F1 were computed again from the predictions and agree with `results/hotpotqa/README.md`.

## What was checked in the TriviaQA file
- It holds 1,000 different questions with no repeated question or turn.
- One question has an empty answer. No question uses more than 4 retrievals or more than 6 new passages per retrieval.
- EM and F1 were computed again from the predictions.

## Repeated run
Farkhodjon ran the first 32 questions again with BM25 on Kaggle T4 x2 (29 Dec 2026, `notebooks/s2g_t4x2_kaggle.ipynb`).
Every value in the summary table is the same as in Nurislom's run on these questions:

| Run | Questions | EM | F1 | All gold pages found | Stops too early | Continues although all pages are there |
|---|---|---|---|---|---|---|
| Nurislom | 32 | 50.0 | 54.2 | 71.88% | 3.64% | 87.72% |
| Farkhodjon | 32 | 50.0 | 54.2 | 71.88% | 3.64% | 87.72% |

## How the released judge behaves

| Dataset | Retriever | All gold pages found | Stops too early | Continues although all pages are there | Never finds the evidence sufficient |
|---|---|---|---|---|---|
| 2Wiki | BM25 | 64.8% | 2.7% | 81.4% | 68.1% |
| 2Wiki | E5 | 63.0% | 3.5% | 88.1% | 74.3% |
| HotpotQA | BM25 | 60.8% | 17.0% | 52.9% | 31.8% |
| TriviaQA | BM25 | 59.1% | 42.0% | 52.9% | 20.0% |

"Stops too early" and "continues" are shares of the judge's decisions after the first retrieval. As in Section 4.5.2 of
the paper, the evidence counts as sufficient once all gold pages have been retrieved.

The judge was trained on HotpotQA only. On 2Wiki it rarely stops too early, but it often keeps searching when it
already has every page. On HotpotQA it stops too early more often and continues needlessly less often. These behaviour figures are what new judges
are compared on, next to EM and F1.

The TriviaQA row is not comparable. Its "gold pages" are all pages linked to the question, not pages known to be
needed: EM is 70.7 when all were found and 72.4 when not. "Stops too early" there does not show a judge error.
