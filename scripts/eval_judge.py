"""Compare S2G-Judge adapters on labelled snapshots, with the prompt used at inference time.

Snapshots before the first search are skipped: the loop always searches once.

Example:
    python scripts/eval_judge.py --base_model meta-llama/Llama-3.2-3B-Instruct \
        --adapters LoraCheckpoint musique_judge/lora \
        --data data/musique_lora/validation.jsonl data/hotpotqa_lora/validation.jsonl
"""
import argparse
import json
import pathlib
import re
import sys

import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from utils.evaluation import normalize_answer  # noqa: E402
from utils.prompt_template import SUFF_SYSTEM_PROMPT  # noqa: E402
from utils.text_processing import extract_gap_items  # noqa: E402


def user_prompt(question, context):
    """Same text as build_suff_user_prompt in inference/inference_bm25.py, which needs Java to import."""
    return f"""QUESTION:
{question}

CONTEXT:
{context}

Please ONLY use the above CONTEXT as evidence.
Decide whether it is sufficient, and if not, list the missing facts
in the required JSON format."""


def parse(text):
    match = re.search(r"\{.*\}", text, re.S)
    try:
        parsed = json.loads(match.group(0))
    except (AttributeError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


@torch.no_grad()
def judge(model, tokenizer, examples, batch_size):
    # Similar lengths together, to waste less time on padding.
    order = sorted(range(len(examples)), key=lambda i: -len(examples[i]["context"]))
    outputs = [None] * len(examples)
    for start in range(0, len(order), batch_size):
        part = order[start:start + batch_size]
        prompts = [tokenizer.apply_chat_template(
            [{"role": "system", "content": SUFF_SYSTEM_PROMPT},
             {"role": "user", "content": user_prompt(examples[i]["question"], examples[i]["context"])}],
            add_generation_prompt=True, tokenize=False) for i in part]
        inputs = tokenizer(prompts, padding=True, return_tensors="pt").to(model.device)
        generated = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        texts = tokenizer.batch_decode(generated[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, text in zip(part, texts):
            outputs[i] = text
    return outputs


def percent(values):
    values = list(values)
    return round(100 * sum(values) / len(values), 1) if values else None


def score(examples, outputs):
    parsed = [parse(text) for text in outputs]
    said = [bool(p and p.get("sufficient", False)) for p in parsed]
    true = [e["sufficient"] for e in examples]
    gaps = []
    for example, p, enough in zip(examples, parsed, said):
        if not example["sufficient"] and not enough:
            found = {normalize_answer(str(g.get("target", ""))) for g in extract_gap_items(p or {})
                     if isinstance(g, dict)}
            gaps.append(normalize_answer(example["gap_items"][0]["target"]) in found)
    return {
        "examples": len(examples),
        "correct_%": percent(s == t for s, t in zip(said, true)),
        "stops_too_early_%": percent(s for s, t in zip(said, true) if not t),
        "continues_needlessly_%": percent(not s for s, t in zip(said, true) if t),
        "same_gap_target_%": percent(gaps),
        "invalid_json": sum(p is None for p in parsed),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base_model", required=True)
    parser.add_argument("--adapters", nargs="+", required=True)
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="Only the first N snapshots of each file")
    parser.add_argument("--output_dir", default="logs/judge_eval")
    args = parser.parse_args()

    datasets = {}
    for path in args.data:
        with open(path, encoding="utf-8") as f:
            examples = [json.loads(line) for line in f]
        name = pathlib.Path(path).parent.name + "/" + pathlib.Path(path).stem
        datasets[name] = [e for e in examples if e["context"].strip()][:args.limit]

    output_dir = pathlib.Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, padding_side="left")
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    device = "cuda" if torch.cuda.is_available() else "cpu"
    table = []
    for number, adapter in enumerate(args.adapters):
        base = AutoModelForCausalLM.from_pretrained(
            args.base_model, dtype=torch.float16 if device == "cuda" else torch.float32).to(device)
        model = PeftModel.from_pretrained(base, adapter).eval()
        for name, examples in datasets.items():
            outputs = judge(model, tokenizer, examples, args.batch_size)
            table.append({"judge": adapter, "data": name, **score(examples, outputs)})
            print(table[-1], flush=True)
            with (output_dir / f"{number}_{name.replace('/', '_')}.jsonl").open("w", encoding="utf-8") as f:
                f.writelines(json.dumps({"id": e["id"], "turn": e["turn"], "sufficient": e["sufficient"],
                                         "output": o}, ensure_ascii=False) + "\n"
                             for e, o in zip(examples, outputs))
        del model, base
        torch.cuda.empty_cache()
    table = pd.DataFrame(table)
    table.to_csv(output_dir / "summary.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
