"""Build S2G-Judge training data from the MuSiQue training split, without a teacher model.

MuSiQue gives the single-hop steps of every question, with the answer and the supporting
paragraph of each step. A snapshot of the evidence is therefore labelled by rule:
- sufficient: the evidence of every step is present;
- insufficient: the gap item is the first step without evidence, with earlier answers filled in.

Snapshots imitate the evidence collected by the inference loop: selected sentences from supporting
paragraphs mixed with sentences from MuSiQue's distractor paragraphs. The number of evidence
blocks does not depend on the label, so the judge cannot learn to count blocks.

Example:
    python data/prepare_musique_judge.py --output_dir data/musique_lora
"""
import argparse
import collections
import hashlib
import json
import pathlib
import random
import re
import sys
import urllib.request

import pysbd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from utils.evaluation import normalize_answer  # noqa: E402

URL = ("https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve/"
       "c8f4f8c9465fb69d31a8eae894c3fd509c4ca321/musique_ans_v1.0_train.jsonl")
HOP_SHARE = {2: 0.5, 3: 0.3, 4: 0.2}
SUFFICIENT_SHARE = 0.4
EMPTY_SHARE = 0.05  # share of snapshots before the first search
WRONG_SENTENCE_SHARE = 0.15  # insufficient because the page was found but the key sentence was not
BLOCKS_PER_TURN = 2.5

SEGMENTER = pysbd.Segmenter(language="en", clean=False)
WH_SLOT = {"when": "date", "where": "location", "who": "name", "whom": "name", "why": "reason"}
STOPWORDS = set("a an the is are was were be been do does did has have had of in on at to for from by with "
                "and or as that this it its his her their what which when where who whom whose why how".split())


def sentences(text):
    return [s.strip() for s in SEGMENTER.segment(text) if s.strip()]


def has(text, answer):
    return f" {normalize_answer(answer)} " in f" {normalize_answer(text)} "


def gap_item(step, answers, is_last):
    """Describe one unanswered step in the judge's output format."""
    filled = re.sub(r"#(\d+)", lambda m: answers[int(m.group(1)) - 1], step["question"]).strip()
    if ">>" in filled:
        target, slot = (part.strip() for part in filled.split(">>", 1))
        description = f"The {slot} of {target} is missing."
    else:
        reference = re.search(r"#(\d+)", step["question"])
        if reference:
            target = answers[int(reference.group(1)) - 1]
        else:
            names = re.findall(r"[A-Z0-9][\w.'’-]*(?:\s+(?:(?:of|the|and|de|in)\s+)*[A-Z0-9][\w.'’-]*)*",
                               filled.split(" ", 1)[-1])
            target = max(names, key=len) if names else ""
        rest = filled.replace(target, " ") if target else filled
        words = [w for w in re.findall(r"[\w'’-]+", rest) if w not in ("'s", "’s", "'", "’", "-")]
        kept = [w for w in words if w.lower() not in STOPWORDS]
        kind = next((WH_SLOT[w.lower()] for w in words if w.lower() in WH_SLOT), "")
        if target:
            slot = " ".join(kept + [kind]).strip() or "answer"
        else:
            target, slot = " ".join(kept) or filled, kind or "answer"
        description = f"Needed: {filled}"
    return {"category": "attribute" if is_last else "bridge_entity", "target": target,
            "slot": slot, "description": description}


def block(title, chosen):
    return f"[{title}] EVIDENCE:\n- " + "\n- ".join(chosen)


def key_sentences(paragraph, steps):
    """Sentences that answer the steps, plus the opening sentence when they do not name the page."""
    parts = sentences(paragraph["paragraph_text"])
    picked = set()
    for step in steps:
        hits = [i for i, s in enumerate(parts) if has(s, step["answer"])]
        if not hits:
            return None
        picked.add(hits[0])
    if not any(has(parts[i], paragraph["title"]) for i in picked):
        picked.add(0)
    return [parts[i] for i in sorted(picked)]


def make_snapshot(row, rng):
    steps = row["question_decomposition"]
    paragraphs = {p["idx"]: p for p in row["paragraphs"]}
    answers = [s["answer"] for s in steps]
    support = list(dict.fromkeys(s["paragraph_support_idx"] for s in steps))
    evidence = {i: key_sentences(paragraphs[i], [s for s in steps if s["paragraph_support_idx"] == i])
                for i in support}
    if len(support) != len(steps) or not all(evidence.values()):
        return None

    draw = rng.random()
    sufficient = draw < SUFFICIENT_SHARE
    empty = not sufficient and draw > 1 - EMPTY_SHARE
    found = set(support)
    wrong = None
    if not sufficient:
        found = set() if empty else set(rng.sample(support, rng.randint(0, len(support) - 1)))
        if not empty and rng.random() < WRONG_SENTENCE_SHARE:
            wrong = rng.choice([i for i in support if i not in found])

    missing = [s for s in steps if s["paragraph_support_idx"] not in found]
    blocks = [(paragraphs[i]["title"], evidence[i]) for i in found]

    def harmless(sentence):
        return not any(has(sentence, s["answer"]) for s in missing)

    if wrong is not None:
        parts = [s for s in sentences(paragraphs[wrong]["paragraph_text"]) if harmless(s)]
        if not parts:
            return None
        blocks.append((paragraphs[wrong]["title"], parts[:1]))

    total = 0 if empty else len(steps) + rng.randint(0, 4)
    others = [p for p in row["paragraphs"] if p["idx"] not in support]
    rng.shuffle(others)
    for paragraph in others:
        if len(blocks) >= total:
            break
        parts = [s for s in sentences(paragraph["paragraph_text"]) if harmless(s)]
        if parts:
            count = min(len(parts), rng.choice([1, 1, 2]))
            start = rng.choice([0, rng.randint(0, len(parts) - count)])
            blocks.append((paragraph["title"], parts[start:start + count]))
    if len(blocks) < total:
        return None
    rng.shuffle(blocks)

    context = "\n\n---\n\n".join(block(*b) for b in blocks)
    return {
        "id": row["id"],
        "turn": 0 if empty else min(4, max(1, round(len(blocks) / BLOCKS_PER_TURN))),
        "hops": len(steps),
        "question": row["question"],
        "context": context,
        "context_sha256": hashlib.sha256(context.encode()).hexdigest(),
        "sufficient": sufficient,
        "gap_items": [] if sufficient else [gap_item(missing[0], answers, missing[0] is steps[-1])],
        "teacher_model": "musique-gold-decomposition",
    }


def collect(rows, size, used_steps, rng):
    """Take one snapshot per question; skip questions that share a step with `used_steps`."""
    quota = {hops: round(size * share) for hops, share in HOP_SHARE.items()}
    examples, steps_seen = [], set()
    for row in rows:
        hops = len(row["question_decomposition"])
        step_ids = {s["id"] for s in row["question_decomposition"]}
        if not quota.get(hops) or step_ids & used_steps:
            continue
        example = make_snapshot(row, rng)
        if example:
            examples.append(example)
            steps_seen |= step_ids
            quota[hops] -= 1
    if any(quota.values()):
        sys.exit(f"Not enough usable questions, still missing: {quota}")
    rng.shuffle(examples)
    return examples, steps_seen


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", default=None, help="Local MuSiQue training file; downloaded when omitted")
    parser.add_argument("--output_dir", default="data/musique_lora")
    parser.add_argument("--train_size", type=int, default=3000)
    parser.add_argument("--validation_size", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    source = pathlib.Path(args.input or "data/original/musique_ans_v1.0_train.jsonl")
    if not source.exists():
        if args.input:
            sys.exit(f"{source} does not exist")
        source.parent.mkdir(parents=True, exist_ok=True)
        partial = source.with_suffix(".part")
        urllib.request.urlretrieve(URL, partial)
        partial.rename(source)
    with source.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    # No step may occur in both sets. Many steps are reused across questions, so validation takes
    # the questions whose steps are reused least; otherwise too few 4-hop questions stay for training.
    reuse = collections.Counter(s["id"] for row in rows for s in row["question_decomposition"])
    by_reuse = sorted(rows, key=lambda row: max(reuse[s["id"]] for s in row["question_decomposition"]))
    validation, used = collect(by_reuse, args.validation_size, set(), rng)
    train, _ = collect(rows, args.train_size, used, rng)

    output = pathlib.Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name, examples in (("train", train), ("validation", validation)):
        with (output / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in examples)
        print(f"{name}: {len(examples)} examples, {sum(e['sufficient'] for e in examples)} sufficient, hops "
              f"{dict(sorted(collections.Counter(e['hops'] for e in examples).items()))}")


if __name__ == "__main__":
    main()
