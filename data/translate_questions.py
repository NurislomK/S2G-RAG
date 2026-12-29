"""Translate the questions of a dev CSV with an open Qwen model.

Only the "Question" column changes; the gold answers stay in English. The original
text is kept in "Question_source". Translations are saved after every batch, so an
interrupted run continues where it stopped. If a translation changes a name that is
the title of a gold page, the question is translated once more with that name listed.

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


def names_in_question(question, gold_titles):
    """Return the gold page titles that appear in the question, as written there."""
    names = []
    for title in gold_titles:
        name = re.sub(r"\s*\([^)]*\)$", "", title)
        match = re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", question, re.IGNORECASE)
        if match:
            names.append(match.group(0))
    return names


def translate(questions, tokenizer, model, source, target, names=None):
    contents = [PROMPT.format(source=source, target=target, question=q) for q in questions]
    if names:
        contents = [
            text.replace("\n\nQuestion:", "\n- Copy these names without translating any word in them: " + " | ".join(n) + "\n\nQuestion:", 1)
            for text, n in zip(contents, names)
        ]
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for content in contents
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
    for name in names_in_question(source, gold_titles):
        if name.lower() not in target.lower():
            found.append(f"name changed: {name}")
    if len(target) > 2 * len(source) + 20:
        found.append("much longer")
    if target == source:
        found.append("not translated")
    return "; ".join(found)


def main():
    args = parse_args()
    data = pd.read_csv(args.input, nrows=args.limit)
    titles = {qid: json.loads(value) for qid, value in zip(data["ID"], data["Documents"])}
    source_text = dict(zip(data["ID"], data["Question"]))
    progress = args.output + ".jsonl"
    done = load_done(progress)
    loaded = []

    def run(ids, with_names):
        if not loaded:
            loaded.append(AutoTokenizer.from_pretrained(args.model, padding_side="left"))
            loaded.append(AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, device_map="auto").eval())
        for start in range(0, len(ids), args.batch_size):
            batch = ids[start:start + args.batch_size]
            names = [names_in_question(source_text[qid], titles[qid]) for qid in batch] if with_names else None
            texts = translate([source_text[qid] for qid in batch], *loaded, args.source, args.target, names)
            with open(progress, "a", encoding="utf-8") as f:
                f.write("\n")  # closes a half-written line from an interrupted run
                for qid, text in zip(batch, texts):
                    f.write(json.dumps({"ID": qid, "text": text}, ensure_ascii=False) + "\n")
                    done[qid] = text
            print(f"{min(start + args.batch_size, len(ids))} / {len(ids)}", flush=True)

    def name_changed():
        return [qid for qid in source_text if "name changed" in problems(source_text[qid], done[qid], titles[qid])]

    todo = [qid for qid in source_text if qid not in done]
    print(f"{len(source_text) - len(todo)} already translated, {len(todo)} to do", flush=True)
    if todo:
        run(todo, with_names=False)
    again = name_changed()
    if again:
        print(f"{len(again)} translations changed a name; translating them once more", flush=True)
        run(again, with_names=True)
        print(f"{len(name_changed())} still change a name", flush=True)

    data["Question_source"] = data["Question"]
    data["Question"] = data["ID"].map(done)
    data.to_csv(args.output, index=False)

    check = data[["ID", "Question_source", "Question"]].copy()
    check["automatic_check"] = [
        problems(source, target, titles[qid])
        for qid, source, target in zip(data["ID"], data["Question_source"], data["Question"])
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
