"""Compare the BM25, E5 and hybrid runs question by question (paired bootstrap on EM)."""
import numpy as np
import pandas as pd

RUNS = ("bm25", "e5", "hybrid")
last = {}
for run in RUNS:
    rows = pd.read_csv(f"predictions/2wiki_s2g_{run}_1000_predictions.csv")
    last[run] = rows.groupby("ID").tail(1).set_index("ID")  # last turn = final answer
ids = last["bm25"].index

for run in RUNS:
    data = last[run].loc[ids]
    correct = data["Correct Answer"].astype(bool)
    found = data["Correct Retrieval"].astype(bool)
    sufficient = data["Gate Output"].astype(bool)
    print(
        f"{run:7} EM {100 * correct.mean():.1f} | all gold pages found {100 * found.mean():.1f}% | "
        f"EM when found {100 * correct[found].mean():.1f} | EM when not found {100 * correct[~found].mean():.1f} | "
        f"judge says sufficient {100 * sufficient.mean():.1f}%"
    )

rng = np.random.default_rng(0)
for first, second in (("hybrid", "bm25"), ("hybrid", "e5"), ("bm25", "e5")):
    diff = (
        last[first].loc[ids, "Correct Answer"].astype(int).to_numpy()
        - last[second].loc[ids, "Correct Answer"].astype(int).to_numpy()
    )
    samples = [100 * diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(5000)]
    low, high = np.percentile(samples, [2.5, 97.5])
    print(f"{first} - {second}: {100 * diff.mean():+.1f} EM (95% interval {low:+.1f} to {high:+.1f})")
