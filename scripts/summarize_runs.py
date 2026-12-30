"""Compare finished runs: answer EM/F1 and how well each judge decides when to stop.

Sufficiency is scored as in Section 4.5.2 of the paper: the evidence counts as truly
sufficient when all gold pages have been retrieved. A CSV row stores the titles after
that turn's retrieval, but the judge decided before it, so each decision is compared
with the retrieval state of the previous turn.

Example:
    python scripts/summarize_runs.py predictions/2wiki_*_predictions.csv
"""
import argparse
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from utils.evaluation import get_f1_score  # noqa: E402

COLUMNS = ["ID", "Turn", "Gate Output", "Reasoner Answer", "Gold Answer",
           "Correct Answer", "Correct Retrieval"]


def rate(part, whole):
    return round(100 * part / whole, 2) if whole else None


def summarize(path, limit):
    df = pd.read_csv(path, usecols=COLUMNS)
    df = df[df["ID"].isin(pd.unique(df["ID"])[:limit])].sort_values(["ID", "Turn"], kind="stable")
    if df.duplicated(["ID", "Turn"]).any():
        sys.exit(f"{path} contains the same question twice; the run was started over without resume")

    last = df.groupby("ID").tail(1)
    said_enough = df["Gate Output"].astype(bool)
    was_enough = df.groupby("ID")["Correct Retrieval"].shift(1).eq(True)
    # Turn 1 has no evidence yet, so there is nothing to judge.
    judged = df["Turn"] > 1
    false_pos = (judged & said_enough & ~was_enough).sum()
    false_neg = (judged & ~said_enough & was_enough).sum()

    return {
        "run": pathlib.Path(path).name.removesuffix("_predictions.csv"),
        "questions": len(last),
        "EM": round(100 * last["Correct Answer"].astype(bool).mean(), 1),
        "F1": round(100 * get_f1_score(last), 1),
        "avg_rows": round(last["Turn"].mean(), 2),
        "all_gold_pages_%": rate(last["Correct Retrieval"].astype(bool).sum(), len(last)),
        "stop_too_early_%": rate(false_pos, (judged & ~was_enough).sum()),
        "continue_needlessly_%": rate(false_neg, (judged & was_enough).sum()),
        "hit_turn_limit_%": rate((~last["Gate Output"].astype(bool)).sum(), len(last)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("predictions", nargs="+")
    parser.add_argument("--limit", type=int, default=1000, help="First N questions of each run")
    parser.add_argument("--output", default=None, help="Optional CSV for the table")
    args = parser.parse_args()

    table = pd.DataFrame([summarize(path, args.limit) for path in args.predictions])
    print(table.to_string(index=False))
    if table["questions"].nunique() > 1:
        print("WARNING: the runs cover different numbers of questions and are not comparable yet")
    if args.output:
        table.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
