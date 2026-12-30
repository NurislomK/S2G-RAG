# Extension: hybrid retriever (BM25 + E5) on 2WikiMultiHopQA

Same setup as `results/2wiki`: first 1,000 dev questions, released judge, Llama-3-8B-Instruct reader,
`--max_turns 4 --top_docs 6 --remove_repeat_docs --batch_size 8`. Only the retriever changes.

BM25 and E5 each return 100 passages per query. The two lists are joined with reciprocal rank fusion:
a passage gets 1 / (60 + rank) from each list, and the 6 passages with the highest sums that were not
used in an earlier turn are kept. The constant 60 is the usual default and was not tuned.

| Retriever | EM | F1 | All gold pages found | EM when found | EM when not found | Judge says sufficient |
|---|---|---|---|---|---|---|
| BM25 | 41.5 | 48.8 | 64.8% | 48.1 | 29.3 | 31.9% |
| E5 | 39.7 | 47.0 | 63.0% | 44.3 | 31.9 | 25.7% |
| Hybrid | 39.4 | 47.2 | 67.9% | 45.7 | 26.2 | 27.6% |

Paired EM differences with 95% bootstrap intervals (5,000 samples):

| Comparison | Difference | 95% interval |
|---|---|---|
| Hybrid - BM25 | -2.1 | -5.0 to +0.8 |
| Hybrid - E5 | -0.3 | -3.2 to +2.5 |
| BM25 - E5 | +1.8 | -1.0 to +4.7 |

The hybrid retriever finds all gold pages more often, but the answers do not improve. All three intervals
include zero, so none of the EM differences is clear with 1,000 questions.

## Commands
    # E5_CACHE_DIR and E5_EMB_BATCH_SIZE=256 as in results/2wiki
    python inference/inference_hybrid.py --experiment_name 2wiki_s2g_hybrid_0_100 \
      --dataset_name 2wikimultihopqa --input_path data/original/2wikimultihopqa_dev.csv \
      --start_index 0 --end_index 100 --batch_size 8 --max_turns 4 --top_docs 6 --remove_repeat_docs

    unzip results/2wiki/predictions.zip -d predictions
    unzip results/hybrid/predictions.zip -d predictions
    python evaluate_S2G-RAG.py --experiment_name 2wiki_s2g_hybrid_1000
    python results/hybrid/compare.py
