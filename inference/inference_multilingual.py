"""Run S2G-RAG with questions in another language over the English corpus.

RETRIEVER=me5 (default) uses multilingual E5, so a question can find English passages
directly. RETRIEVER=bm25 is the word-matching baseline. The judge, the evidence
extractor and the retrieval loop are unchanged. The reader is told to answer in
English, because the gold answers are English. Arguments: same as inference_e5.py.
"""
import importlib
import os

RETRIEVER = os.getenv("RETRIEVER") or "me5"
if RETRIEVER not in ("me5", "bm25"):
    raise ValueError("RETRIEVER must be me5 or bm25")
if RETRIEVER == "me5":
    os.environ["E5_MODEL_NAME"] = "intfloat/multilingual-e5-base"

base = importlib.import_module("inference_bm25" if RETRIEVER == "bm25" else "inference_e5")

ANSWER_NOTE = "The question may not be in English. Always write the answer in English.\n"
original_answer_prompt = base.get_answer_system_prompt


def get_answer_system_prompt(dataset_name):
    return ANSWER_NOTE + original_answer_prompt(dataset_name)


base.get_answer_system_prompt = get_answer_system_prompt

if __name__ == "__main__":
    print(f"[INFO] Multilingual run, retriever: {RETRIEVER}", flush=True)
    base.main()
