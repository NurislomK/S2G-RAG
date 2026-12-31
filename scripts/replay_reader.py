"""E1 (reader model): give a new reader the exact final prompts of a finished run.

Retrieval, the judge and the evidence extractor are not run again, so both readers
see identical evidence and any difference in EM/F1 comes from the reader alone.

    python replay_reader.py --repo S2G-RAG --predictions 2wiki_s2g_bm25_1000_predictions.csv \
        --dataset_name 2wikimultihopqa --model Qwen/Qwen2.5-7B-Instruct --output 2wiki_qwen.csv

--model stored only rescores the answers already saved (no GPU): use it as a check.
"""
import argparse
import sys

import numpy as np
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repo", required=True, help="Folder of the cloned S2G-RAG repository")
    p.add_argument("--predictions", required=True)
    p.add_argument("--dataset_name", required=True, choices=["hotpotqa", "triviaqa", "2wikimultihopqa"])
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--batch_size", type=int, default=8)
    return p.parse_args()


def load_reader(name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16, device_map="auto").eval()

    def generate(system, tasks):
        prompts = [tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": t}],
            add_generation_prompt=True, tokenize=False) for t in tasks]
        x = tok(prompts, padding=True, truncation=True, return_tensors="pt").to(model.device)
        try:
            with torch.no_grad():  # same generation settings as the official final answer
                out = model.generate(**x, max_new_tokens=128, do_sample=False,
                                     eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        except torch.OutOfMemoryError:
            if len(tasks) == 1:
                raise
            out = None
        if out is None:
            torch.cuda.empty_cache()
            half = len(tasks) // 2
            return generate(system, tasks[:half]) + generate(system, tasks[half:])
        return [s.strip() for s in tok.batch_decode(out[:, x["input_ids"].shape[1]:], skip_special_tokens=True)]

    return generate


def main():
    args = parse_args()
    sys.path.insert(0, args.repo)
    from utils.evaluation import compute_f1_multiple, ensure_list, exact_match_multiple, normalize_answer
    from utils.prompt_template import TRIVIAQA_FORCE_ANSWER_PROMPT, force_answer_prompt
    from utils.text_processing import extract_final_answer_and_rationale

    df = pd.read_csv(args.predictions)
    df = df[df["ID"].isin(pd.unique(df["ID"])[: args.limit])]
    last = df.sort_values(["ID", "Turn"], kind="stable").groupby("ID").tail(1).reset_index(drop=True)
    system = TRIVIAQA_FORCE_ANSWER_PROMPT if args.dataset_name == "triviaqa" else force_answer_prompt

    old = last["Reasoner Answer"].fillna("").astype(str).tolist()
    if args.model == "stored":
        new = old
    else:
        generate = load_reader(args.model)
        tasks = last["Reasoner Task Content"].tolist()
        new = []
        for i in range(0, len(tasks), args.batch_size):
            for text in generate(system, tasks[i : i + args.batch_size]):
                answer, _ = extract_final_answer_and_rationale(text, "OEQ")
                new.append(normalize_answer(answer))
            print(f"{len(new)} / {len(tasks)}", flush=True)

    gold = [ensure_list(g) for g in last["Gold Answer"]]
    score = lambda answers: (
        np.array([exact_match_multiple(a, g) if a else 0 for a, g in zip(answers, gold)], float),
        np.array([compute_f1_multiple(a, g) for a, g in zip(answers, gold)], float))
    (em0, f0), (em1, f1) = score(old), score(new)
    found = last["Correct Retrieval"].astype(bool).to_numpy()

    print(f"\nQuestions: {len(last)}   new reader: {args.model}")
    for label, mask in (("all", np.ones(len(last), bool)), ("all gold pages found", found),
                        ("some gold page missing", ~found)):
        if mask.any():
            print(f"{label:24s} n={mask.sum():4d}  original EM {100*em0[mask].mean():.1f} F1 {100*f0[mask].mean():.1f}"
                  f"  |  new EM {100*em1[mask].mean():.1f} F1 {100*f1[mask].mean():.1f}")
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(last), (5000, len(last)))
    for name, diff in (("EM", em1 - em0), ("F1", f1 - f0)):
        lo, hi = np.percentile(100 * diff[idx].mean(axis=1), [2.5, 97.5])
        print(f"{name} difference (new - original): {100*diff.mean():+.1f}, 95% interval {lo:+.1f} to {hi:+.1f}")
    print(f"Same answer as the original run: {100*np.mean([a == b for a, b in zip(old, new)]):.1f}%")

    pd.DataFrame({"ID": last["ID"], "Gold Answer": last["Gold Answer"], "Original Answer": old,
                  "New Answer": new, "Original EM": em0, "New EM": em1,
                  "All Gold Pages Found": found}).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
