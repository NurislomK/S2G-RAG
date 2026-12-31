# Extension: different reader model (Qwen2.5-7B-Instruct)

The new reader gets the exact final prompt of each finished BM25 run (`results/2wiki`, `results/hotpotqa`).
Retrieval, the judge and the evidence extractor are not run again, so both readers see the same evidence
and only the final answer model changes. First 1,000 dev questions, greedy decoding, at most 128 new tokens.

| Dataset | Reader | EM | F1 | EM when all gold pages found | EM when not found |
|---|---|---|---|---|---|
| 2Wiki | Llama-3-8B-Instruct | 41.5 | 48.8 | 48.1 | 29.3 |
| 2Wiki | Qwen2.5-7B-Instruct | 37.8 | 45.5 | 44.8 | 25.0 |
| HotpotQA | Llama-3-8B-Instruct | 44.1 | 56.7 | 54.9 | 27.3 |
| HotpotQA | Qwen2.5-7B-Instruct | 47.0 | 59.2 | 57.9 | 30.1 |

Paired differences (Qwen minus Llama) with 95% bootstrap intervals (5,000 samples, seed 42):

| Dataset | EM | F1 |
|---|---|---|
| 2Wiki | -3.7 (-6.1 to -1.4) | -3.3 (-5.7 to -1.0) |
| HotpotQA | +2.9 (+0.8 to +5.0) | +2.5 (+0.6 to +4.4) |

The reader matters, but the direction depends on the dataset: Qwen is worse on 2Wiki and better on HotpotQA.

- Yes/no questions on 2Wiki (83): EM falls from 53.0 to 41.0. HotpotQA (59): 74.6 to 72.9.
- On 2Wiki, Qwen answers that the information is missing or unknown more often (38 against 18, counted by keywords).
- These are observations; they do not show why the two readers differ.

Check of the method: Llama-3-8B replayed on the first 32 2Wiki questions gave the same answer as the
original run on 31 of them, with the same EM (50.0).

## Run
`notebooks/reader_swap_kaggle.ipynb` on Kaggle, GPU T4 x2, transformers 5.27.1, accelerate 1.16.0. Run time: 57 min (3,395.1 s).

    unzip results/2wiki/predictions.zip -d predictions
    python scripts/replay_reader.py --repo . --predictions predictions/2wiki_s2g_bm25_1000_predictions.csv \
      --dataset_name 2wikimultihopqa --model Qwen/Qwen2.5-7B-Instruct --output 2wikimultihopqa_qwen2.5-7b.csv
