"""Translate the questions of a dev CSV with an open Qwen model.

Only the "Question" column changes; the gold answers stay in English. The original
text is kept in "Question_source". Translations are saved after every batch, so an
interrupted run continues where it stopped.

Example (English to Italian, first 500 questions):
    python data/translate_questions.py --source English --target Italian --limit 500 \
        --input data/original/2wikimultihopqa_dev.csv \
        --output data/original/2wikimultihopqa_dev_it.csv
"""
import argparse
import json
import os
import re

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT = """Translate this question from {source} to {target}.

Rules:
- Only translate. Do not answer the question, explain it or add anything.
- Keep names of people, places, organisations, films, songs and books exactly as they are written.
- Keep all dates and numbers.
- Write only the translated question, on one line.

Question: {question}"""


def parse_args():
    parser = argparse.ArgumentParser(description="Translate the questions of a dev CSV.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source", default="English")
    parser.add_argument("--target", default="Italian")
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    return parser.parse_args()


def load_done(path):
    """Read finished translations; a half-written last line is ignored."""
    done = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    item = json.loads(line)
                    done[item["ID"]] = item["text"]
                except (json.JSONDecodeError, KeyError):
                    continue
    return done


def translate(questions, tokenizer, model, source, target):
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": PROMPT.format(source=source, target=target, question=q)}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for q in questions
    ]
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=160, do_sample=False)
    texts = tokenizer.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return [text.strip() for text in texts]


def problems(source, target, gold_titles):
    """Automatic checks that point to translations worth reading by hand."""
    found = []
    if not target or "\n" in target:
        found.append("empty or several lines")
    if sorted(re.findall(r"\d+", source)) != sorted(re.findall(r"\d+", target)):
        found.append("numbers changed")
    for title in gold_titles:
        name = re.sub(r"\s*\([^)]*\)$", "", title)
        if name in source and name not in target:
            found.append(f"name changed: {name}")
    if len(target) > 2 * len(source) + 20:
        found.append("much longer")
    if target == source:
        found.append("not translated")
    return "; ".join(found)


def main():
    args = parse_args()
    data = pd.read_csv(args.input, nrows=args.limit)
    progress = args.output + ".jsonl"
    done = load_done(progress)
    todo = data[~data["ID"].isin(list(done))]
    print(f"{len(done)} already translated, {len(todo)} to do", flush=True)

    if len(todo):
        tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, device_map="auto").eval()
        for start in range(0, len(todo), args.batch_size):
            batch = todo.iloc[start:start + args.batch_size]
            texts = translate(list(batch["Question"]), tokenizer, model, args.source, args.target)
            with open(progress, "a", encoding="utf-8") as f:
                f.write("\n")  # closes a half-written line from an interrupted run
                for qid, text in zip(batch["ID"], texts):
                    f.write(json.dumps({"ID": qid, "text": text}, ensure_ascii=False) + "\n")
                    done[qid] = text
            print(f"{min(start + args.batch_size, len(todo))} / {len(todo)}", flush=True)

    data["Question_source"] = data["Question"]
    data["Question"] = data["ID"].map(done)
    data.to_csv(args.output, index=False)

    check = data[["ID", "Question_source", "Question"]].copy()
    check["automatic_check"] = [
        problems(source, target, json.loads(titles))
        for source, target, titles in zip(data["Question_source"], data["Question"], data["Documents"])
    ]
    flagged = check[check["automatic_check"] != ""]
    base = os.path.splitext(args.output)[0]
    flagged.to_csv(base + "_flagged.csv", index=False, encoding="utf-8-sig")
    sample = check.sample(min(30, len(check)), random_state=0)
    sample.assign(correct_yes_no="", comment="").to_csv(base + "_check30.csv", index=False, encoding="utf-8-sig")
    print(f"Saved {len(data)} questions to {args.output}; {len(flagged)} flagged by the automatic checks")
    for _, row in data.head(5).iterrows():
        print("-", row["Question_source"], "\n ", row["Question"])


if __name__ == "__main__":
    main()
