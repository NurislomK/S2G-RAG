"""Run S2G-RAG with a hybrid retriever: BM25 and E5 joined by reciprocal rank fusion (RRF).

Only the retriever is new. The judge, the evidence extractor, the reader and the
retrieval loop are the ones in inference_e5.py, so scores can be compared directly
with the BM25 and E5 runs. The arguments are the same as for inference_e5.py.

A passage gets 1 / (RRF_K + rank) from each retriever that finds it, and the
passages with the highest sums are kept.
"""
import os
import pickle

from pyserini.search.lucene import LuceneSearcher

import inference_e5 as base
from utils.corpus_selection import get_bm25_resource_paths

RRF_K = int(os.getenv("RRF_K") or 60)
DEPTH = int(os.getenv("HYBRID_DEPTH") or 100)  # passages taken from each retriever

searcher = None
load_corpus = base.load_corpus
e5_search_batch = base.e5_search_batch


def load_corpus_and_searcher(dataset_name):
    """Load the corpus as before, and also open the BM25 index."""
    global searcher
    _, settings_path = get_bm25_resource_paths(dataset_name)
    with open(settings_path, "rb") as f:
        settings = pickle.load(f)
    searcher = LuceneSearcher(settings["index_dir"])
    searcher.set_bm25(settings.get("k1", 0.9), settings.get("b", 0.4))
    print(f"[INFO] Hybrid retriever: BM25 + E5, RRF_K={RRF_K}, depth={DEPTH}", flush=True)
    return load_corpus(dataset_name)


def fuse(rankings, k):
    """Join ranked lists of passage ids with RRF and return the best k ids."""
    scores = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(scores, key=scores.get, reverse=True)[:k]


def hybrid_search_batch(query_texts, all_past_doc_ids, k=2, remove_repeat_docs=True):
    """Same inputs and outputs as e5_search_batch, but with both retrievers."""
    _, _, dense_ids = e5_search_batch(query_texts, all_past_doc_ids, k=DEPTH, remove_repeat_docs=False)

    titles_batch, texts_batch, doc_ids_batch = [], [], []
    for query, past_ids, dense in zip(query_texts, all_past_doc_ids, dense_ids):
        hits = searcher.search(str(query or "").strip(), k=DEPTH)
        sparse = [hit.docid for hit in hits if hit.docid in base.corpus]
        dense = [doc_id for doc_id in dense if doc_id]
        ranked = fuse([sparse, dense], k=2 * DEPTH)
        if remove_repeat_docs:
            past = set(past_ids)
            ranked = [doc_id for doc_id in ranked if doc_id not in past]
        top = ranked[:k]

        doc_ids_batch.append(top or [""])
        titles_batch.append([base.corpus[d].get("title", "No results found.") for d in top] or ["No results found."])
        texts_batch.append([base.corpus[d].get("text", "No results found.") for d in top] or ["No results found."])
    return titles_batch, texts_batch, doc_ids_batch


base.load_corpus = load_corpus_and_searcher
base.e5_search_batch = hybrid_search_batch

if __name__ == "__main__":
    base.main()
