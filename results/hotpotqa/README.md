# HotpotQA reproduction

First 1,000 dev questions, released judge (`LoraCheckpoint`), Llama-3-8B-Instruct reader,
`--max_turns 4 --top_docs 6 --remove_repeat_docs --batch_size 4`.

| Retriever | EM (ours) | F1 (ours) | EM (paper) | F1 (paper) |
|---|---|---|---|---|
| BM25 | 44.1 | 56.7 | 43.3 | 56.5 |

With 1,000 questions, the standard error of EM is about 1.6 points, so the difference is within the expected noise.

## Searches per question

| Searches | Questions | EM | All gold pages found |
|---|---|---|---|
| 1 | 370 | 46.8 | 49.5% |
| 2 | 268 | 59.3 | 85.8% |
| 3 | 31 | 58.1 | 87.1% |
| 4 (limit) | 331 | 27.5 | 50.8% |
| All | 1,000 | 44.1 | 60.8% |

- In 318 of the 331 questions that reached the limit, the judge never found the evidence sufficient.
- EM is 54.9 when all gold pages were found (608 questions) and 27.3 when they were not (392 questions).

## Setup
- Kaggle, 2x Tesla T4, Java 21, Pyserini. The run took 3 h 51 min.
- Corpus and BM25 index built with the repository's own scripts: 5,233,329 paragraphs.
- `torchao` must be uninstalled on Kaggle, because its version conflicts with `peft`.

## Differences from the official setup
`inference/inference_bm25.py` is unchanged. The launcher `scripts/run_bm25_t4x2.py` adds:
- float16 instead of bfloat16.
- The reader is split over the two GPUs (`max_memory`).
- An interrupted run continues from the questions already saved.
- If a batch does not fit in GPU memory, it is split into smaller batches. This was added after the run
  reported here, together with a new default split of the reader over the GPUs. This run used commit 29c238b.

## Run
Use `notebooks/hotpotqa_bm25_kaggle.ipynb`: first with `STAGE = "index"`, then with `STAGE = "run"`.

## Score again from the saved predictions
`predictions.zip` holds the prediction file, with every turn of all 1,000 questions. From the repository root:

    unzip results/hotpotqa/predictions.zip -d predictions
    python evaluate_S2G-RAG.py --experiment_name hotpotqa_s2g_bm25
