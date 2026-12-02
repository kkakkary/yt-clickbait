"""Time the feature steps at growing data sizes (NFR-3 scaling) -> reports/feature_timing.csv.

For the first 10k, 40k and all titles (videos.parquet order), times the three steps that
`build_features.py --skip-roberta --skip-embeddings` runs:

- rules_seconds: rule_features (14 clickbait features)
- vader_seconds: VADER sentiment
- tfidf_seconds: fit_tfidf (vocabulary on train rows, then transform every title)

RoBERTa is far slower, so it is timed on 1k and 4k titles on CPU only (one row each, the other
columns empty) and its rate is used to estimate the full run. Embeddings have their own
script (`time_embeddings.py`).

Budget (NFR-3): `build_features.py --skip-roberta --skip-embeddings` < 2 min on all titles.

Usage: uv run python scripts/time_features.py   (about 3 min; RoBERTa model ~500 MB on first run)
"""

import platform
import time

import pandas as pd

from ytclickbait.config import load_config
from ytclickbait.features.rules import rule_features
from ytclickbait.features.sentiment import roberta_scores, vader_scores
from ytclickbait.features.tfidf import fit_tfidf

SIZES = [10_000, 40_000]
ROBERTA_SIZES = [1_000, 4_000]
FAST_BUDGET_S = 120


def timed(fn, *args, **kwargs) -> float:
    start = time.perf_counter()
    fn(*args, **kwargs)
    return time.perf_counter() - start


def main() -> None:
    cfg = load_config()
    videos = pd.read_parquet(cfg.file("videos"), columns=["video_id", "title"])
    split = pd.read_parquet(cfg.file("split"))
    if not videos["video_id"].equals(split["video_id"]):
        raise ValueError("videos.parquet and split.parquet are out of sync")
    # Same vocabulary rows as build_features.py: train under both splits.
    is_train = (split["split_group"] == "train") & (split["split_time"] != "test")
    t = cfg["tfidf"]
    s = cfg["sentiment"]

    rows = []
    for n in [*SIZES, len(videos)]:
        titles = videos["title"].head(n)
        rules_s = timed(rule_features, titles)
        vader_s = timed(vader_scores, titles)
        tfidf_s = timed(
            fit_tfidf,
            titles,
            is_train.head(n),
            tuple(t["ngram_range"]),
            t["min_df"],
            t["max_df"],
            t["sublinear_tf"],
        )
        total = rules_s + vader_s + tfidf_s
        rows.append(
            {
                "n_titles": n,
                "rules_seconds": rules_s,
                "vader_seconds": vader_s,
                "tfidf_seconds": tfidf_s,
                "fast_path_seconds": total,
                "roberta_seconds": None,
                "roberta_titles_per_second": None,
            }
        )
        print(
            f"{n:>6} titles: rules {rules_s:5.1f} s, VADER {vader_s:5.1f} s, "
            f"TF-IDF {tfidf_s:5.1f} s, total {total:5.1f} s",
            flush=True,
        )

    model = s["roberta_model"]
    roberta_scores(videos["title"].head(64), model, s["batch_size"], device="cpu")  # warm-up
    for n in ROBERTA_SIZES:
        sec = timed(roberta_scores, videos["title"].head(n), model, s["batch_size"], device="cpu")
        rows.append({"n_titles": n, "roberta_seconds": sec, "roberta_titles_per_second": n / sec})
        print(f"{n:>6} titles: RoBERTa {sec:5.1f} s ({n / sec:.0f} titles/s)", flush=True)

    report = pd.DataFrame(rows)
    report["machine"] = f"{platform.machine()} {platform.platform(terse=True)}, CPU"
    path = cfg.root / "reports" / "feature_timing.csv"
    report.to_csv(path, index=False, float_format="%.3f")

    full = rows[len(SIZES)]["fast_path_seconds"]
    rate = rows[-1]["roberta_titles_per_second"]
    print(
        f"Fast path on all {len(videos)} titles: {full:.0f} s vs budget {FAST_BUDGET_S} s: "
        f"{'met' if full < FAST_BUDGET_S else 'NOT met'}"
    )
    print(f"RoBERTa on all titles at {rate:.0f} titles/s: about {len(videos) / rate / 60:.0f} min")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
