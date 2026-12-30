# 2WikiMultiHopQA reproduction

First 1,000 dev questions, released judge (`LoraCheckpoint`), Llama-3-8B-Instruct reader,
`--max_turns 4 --top_docs 6 --remove_repeat_docs --batch_size 8`.

| Retriever | EM (ours) | F1 (ours) | EM (paper) | F1 (paper) |
|---|---|---|---|---|
| BM25 | 41.5 | 48.8 | 41.7 | 48.6 |
| E5-base-v2 | 39.7 | 47.0 | 39.0 | 45.3 |

## Setup
- Kaggle, 2x Tesla T4, Java 21, Pyserini.
- Corpus and BM25 index built with the repository's own scripts: 398,354 passages.
- The questions were run in 10 blocks of 100 and joined before scoring.

## Changes to the official inference scripts
- float16 instead of bfloat16.
- The reader is split over the two GPUs (`max_memory`).
- If a batch does not fit in GPU memory, it is split into smaller batches.
- If a single question does not fit, attention is computed in chunks of 256 tokens (same result, less memory).
- A progress line is printed after each batch.

## Command (one block)
    python inference/inference_bm25.py --experiment_name 2wiki_s2g_bm25_0_100 \
      --dataset_name 2wikimultihopqa --input_path data/original/2wikimultihopqa_dev.csv \
      --start_index 0 --end_index 100 --batch_size 8 --max_turns 4 --top_docs 6 --remove_repeat_docs

For E5, use `inference/inference_e5.py` and set `E5_EMB_BATCH_SIZE=256`; the default of 4096 is meant for larger GPUs.

## Score again from the saved predictions
`predictions.zip` holds the two prediction files, with every turn of all 1,000 questions. From the repository root:

    unzip results/2wiki/predictions.zip -d predictions
    python evaluate_S2G-RAG.py --experiment_name 2wiki_s2g_bm25_1000
    python evaluate_S2G-RAG.py --experiment_name 2wiki_s2g_e5_1000
