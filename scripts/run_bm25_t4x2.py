"""Run the official inference/inference_bm25.py on a Kaggle T4 x2 machine.

The official script is executed unchanged. This launcher only adds what a
time-limited two-GPU session needs:

* GPU placement: the reader is capped per GPU so the 3B judge, which the
  official script always puts on GPU 0, still fits next to it.
* float16: T4 only emulates bfloat16.
* Memory safety: a reader batch that does not fit is split and retried.
* Relocatable index: the settings pickle stores an absolute index path, which
  is wrong once the index is attached as a Kaggle input.
* Resume: the official script appends to the CSV, so re-running it would
  duplicate questions. Finished questions are skipped here instead.

Example:
    python scripts/run_bm25_t4x2.py --resources /kaggle/input/<index> \
        --experiment_name hotpotqa_s2g_bm25 --start_index 0 --end_index 32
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

from utils.corpus_selection import get_bm25_resource_paths  # noqa: E402

DATASET = "hotpotqa"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment_name", required=True)
    parser.add_argument("--resources", default=None,
                        help="Folder holding corpus/ and pyserini_index/ (default: bm25_search)")
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--end_index", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--reader_gpu0_gib", type=int, default=6)
    parser.add_argument("--reader_gpu1_gib", type=int, default=11)
    return parser.parse_args()


def link_resources(resources):
    """Point the paths the official script reads at an index stored elsewhere."""
    resources = pathlib.Path(resources).resolve()
    corpus_rel, settings_rel = map(pathlib.Path, get_bm25_resource_paths(DATASET))
    source_corpus = resources / "corpus" / corpus_rel.name
    source_settings = resources / "corpus" / settings_rel.name

    with open(source_settings, "rb") as f:
        settings = pickle.load(f)
    index_dir = resources / "pyserini_index" / pathlib.Path(settings["index_dir"]).name
    if not index_dir.is_dir():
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


def read_column(path, column, limit=None):
    csv.field_size_limit(2**31 - 1)
    values = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if limit is not None and len(values) >= limit:
                break
            values.append(row[column])
    return values


def resume_index(input_path, output_path, start, end):
    """Return the first question that still has to be answered."""
    if not os.path.exists(output_path):
        return start
    done = list(dict.fromkeys(read_column(output_path, "ID")))
    expected = read_column(input_path, "ID", limit=end)[start:end]
    if done != expected[: len(done)]:
        sys.exit(
            f"{output_path} does not match questions {start}-{end}. "
            "Use another --experiment_name or the original --start_index."
        )
    return start + len(done)


def split_on_oom(model):
    """Make model.generate retry a batch in halves when the GPU runs out of memory."""
    import torch

    generate = model.generate

    def safe_generate(input_ids, attention_mask, **kwargs):
        try:
            return generate(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        except torch.OutOfMemoryError:
            if len(input_ids) == 1:
                raise
        # Outside the except block, so the failed attempt's tensors can be freed.
        torch.cuda.empty_cache()
        half = len(input_ids) // 2
        print(f"[launcher] Out of memory: splitting a batch of {len(input_ids)}", flush=True)
        parts = [
            safe_generate(input_ids[rows], attention_mask[rows], **kwargs)
            for rows in (slice(None, half), slice(half, None))
        ]
        width = max(part.shape[1] for part in parts)
        pad = model.config.pad_token_id
        return torch.cat([
            torch.nn.functional.pad(part, (0, width - part.shape[1]), value=pad)
            for part in parts
        ])

    model.generate = safe_generate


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
            kwargs["max_memory"] = {0: f"{gpu0_gib}GiB", 1: f"{gpu1_gib}GiB"}
        loaded = original(*args, **kwargs)
        placement = getattr(loaded, "hf_device_map", None) or {}
        if any(device in ("cpu", "disk") for device in placement.values()):
            sys.exit("Reader does not fit on the GPUs; raise --reader_gpu1_gib")
        if kwargs.get("device_map") == "auto":
            split_on_oom(loaded)
        return loaded

    AutoModelForCausalLM.from_pretrained = from_pretrained


def main():
    args = parse_args()
    os.chdir(REPO)

    name = args.experiment_name
    input_path = f"data/original/{DATASET}_dev.csv"
    output_path = f"predictions/{name}_predictions.csv"
    os.makedirs("predictions", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    start = resume_index(input_path, output_path, args.start_index, args.end_index)
    if start >= args.end_index:
        print(f"[launcher] Questions {args.start_index}-{args.end_index} are already done")
        return
    print(f"[launcher] Running questions {start}-{args.end_index}")

    if args.resources:
        link_resources(args.resources)
    os.environ.setdefault("SUFF_LORA_PATH", str(REPO / "LoraCheckpoint"))
    # Pyserini creates an OpenAI client on import; no request is ever sent.
    os.environ.setdefault("OPENAI_API_KEY", "unused")
    patch_model_loading(args.reader_gpu0_gib, args.reader_gpu1_gib)

    script = "inference/inference_bm25.py"
    sys.argv = [
        script,
        "--experiment_name", name,
        "--dataset_name", DATASET,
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
