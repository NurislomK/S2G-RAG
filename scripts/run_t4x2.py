"""Run the official inference scripts on a Kaggle T4 x2 machine, for any dataset and judge.

The inference script of the checked-out branch is executed with the team settings
(--max_turns 4 --top_docs 6 --remove_repeat_docs). This launcher only adds what a
time-limited two-GPU session needs:

* GPU placement: the reader is capped per GPU, because the script always
  puts the judge on GPU 0.
* float16: T4 only emulates bfloat16.
* Relocatable index: the settings pickle stores an absolute index path, which is
  wrong once the index is attached as a Kaggle input.
* Resume: the official script appends to the CSV, so a plain re-run would duplicate
  questions. Finished questions are skipped here instead.

LLAMA_PATH, SUFF_BASE_PATH and SUFF_LORA_PATH select the models, as in the README.

Example:
    python scripts/run_t4x2.py --dataset_name 2wikimultihopqa \
        --experiment_name 2wiki_s2g_bm25 --end_index 32
"""
import argparse
import csv
import os
import pathlib
import pickle
import runpy
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from utils.corpus_selection import SUPPORTED_DATASETS, get_bm25_resource_paths  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment_name", required=True)
    parser.add_argument("--dataset_name", choices=SUPPORTED_DATASETS, required=True)
    parser.add_argument("--retriever", choices=("bm25", "e5"), default="bm25")
    parser.add_argument("--resources", default=None,
                        help="Folder holding corpus/ and pyserini_index/ (default: bm25_search)")
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--end_index", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--reader_gpu0_gib", type=int, default=5)
    parser.add_argument("--reader_gpu1_gib", type=int, default=12)
    return parser.parse_args()


def link_resources(resources, dataset_name, need_index=True):
    """Point the paths the official script reads at a corpus and index stored elsewhere."""
    resources = pathlib.Path(resources).resolve()
    corpus_rel, settings_rel = map(pathlib.Path, get_bm25_resource_paths(dataset_name))
    source_corpus = resources / "corpus" / corpus_rel.name
    source_settings = resources / "corpus" / settings_rel.name

    with open(source_settings, "rb") as f:
        settings = pickle.load(f)
    index_dir = resources / "pyserini_index" / pathlib.Path(settings["index_dir"]).name
    if need_index and not index_dir.is_dir():
        sys.exit(f"Index folder not found: {index_dir}")

    corpus_rel.parent.mkdir(parents=True, exist_ok=True)
    if corpus_rel.resolve() != source_corpus:
        if corpus_rel.is_symlink():
            corpus_rel.unlink()
        elif corpus_rel.exists():
            sys.exit(f"{corpus_rel} already exists; not replacing it with {source_corpus}")
        corpus_rel.symlink_to(source_corpus)
    settings["index_dir"] = str(index_dir)
    with open(settings_rel, "wb") as f:
        pickle.dump(settings, f)


def read_ids(path, limit=None):
    csv.field_size_limit(2**31 - 1)
    values = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if limit is not None and len(values) >= limit:
                break
            values.append(row["ID"])
    return values


def resume_index(input_path, output_path, start, end):
    """Return the first question that still has to be answered."""
    if not os.path.exists(output_path):
        return start
    done = list(dict.fromkeys(read_ids(output_path)))
    expected = read_ids(input_path, limit=end)[start:end]
    if done != expected[: len(done)]:
        sys.exit(
            f"{output_path} does not match questions {start}-{end}. "
            "Use another --experiment_name or the original --start_index."
        )
    return start + len(done)


def patch_model_loading(gpu0_gib, gpu1_gib):
    import torch
    from transformers import AutoModelForCausalLM

    torch.cuda.is_bf16_supported = lambda *args, **kwargs: False
    if torch.cuda.device_count() < 2:
        print("[launcher] Fewer than 2 GPUs: leaving device placement to the official script")
        return

    original = AutoModelForCausalLM.from_pretrained

    def from_pretrained(*args, **kwargs):
        # Only the reader is loaded with a device map; the judge is not.
        if kwargs.get("device_map") == "auto":
            kwargs.setdefault("max_memory", {0: f"{gpu0_gib}GiB", 1: f"{gpu1_gib}GiB"})
        loaded = original(*args, **kwargs)
        placement = getattr(loaded, "hf_device_map", None) or {}
        if any(device in ("cpu", "disk") for device in placement.values()):
            sys.exit("Reader does not fit on the GPUs; raise --reader_gpu1_gib")
        return loaded

    AutoModelForCausalLM.from_pretrained = from_pretrained


def main():
    args = parse_args()
    os.chdir(REPO)

    name = args.experiment_name
    input_path = f"data/original/{args.dataset_name}_dev.csv"
    output_path = f"predictions/{name}_predictions.csv"
    os.makedirs("predictions", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    start = resume_index(input_path, output_path, args.start_index, args.end_index)
    if start >= args.end_index:
        print(f"[launcher] Questions {args.start_index}-{args.end_index} are already done")
        return
    os.environ.setdefault("SUFF_LORA_PATH", str(REPO / "LoraCheckpoint"))
    print(f"[launcher] Questions {start}-{args.end_index}, "
          f"judge {os.environ.get('SUFF_BASE_PATH')} + {os.environ['SUFF_LORA_PATH']}")

    if args.resources:
        link_resources(args.resources, args.dataset_name, need_index=args.retriever == "bm25")
    # Pyserini creates an OpenAI client on import; no request is ever sent.
    os.environ.setdefault("OPENAI_API_KEY", "unused")
    patch_model_loading(args.reader_gpu0_gib, args.reader_gpu1_gib)

    script = f"inference/inference_{args.retriever}.py"
    sys.argv = [
        script,
        "--experiment_name", name,
        "--dataset_name", args.dataset_name,
        "--input_path", input_path,
        "--output_path", output_path,
        "--log_path", f"logs/{name}_log.txt",
        "--batch_size", str(args.batch_size),
        "--max_turns", "4",
        "--top_docs", "6",
        "--remove_repeat_docs",
        "--start_index", str(start),
        "--end_index", str(args.end_index),
    ]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
