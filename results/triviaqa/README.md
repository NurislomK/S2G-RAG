# Reproduction: TriviaQA, BM25

First 1,000 dev (validation split) questions, released judge, Llama-3-8B-Instruct reader,
`--max_turns 4 --top_docs 6 --remove_repeat_docs --batch_size 8`. Data and BM25 index were built with the
official `data/prepare_triviaqa.py` and `bm25_search/bm25_init_triviaqa.py`.

| | EM | F1 |
|---|---|---|
| Ours | 71.4 | 77.6 |
| Paper | 72.0 | 77.9 |

The difference is within noise (standard error of EM about 1.4 points).

- Average retrievals per question: 1.78. The judge never found the evidence sufficient on 20.0% of questions.
- All linked pages were retrieved for 59.1% of questions (EM 70.7), otherwise EM was 72.4. TriviaQA's linked
  pages are not needed evidence in the way HotpotQA's supporting pages are, so this is not a retrieval recall.
- The prepare script keeps one normalised gold answer per question.

## Run
`notebooks/triviaqa_bm25_kaggle.ipynb` on Kaggle, GPU T4 x2.
Run time, including data preparation and indexing: 2 h 56 min (10,558.8 s).
