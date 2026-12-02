"""Robustness checks (FR-14): rerun the effects and the model comparison on subsets.

Subsets:
  single_title   videos that trended under one title only (drops the 2.9 % that changed title)
  US / GB / CA   videos that trended in that country (they overlap: a video can trend in all three)

Each subset keeps the full run's train/test labels, channel baselines and TF-IDF vocabulary.
All of these were fit on train rows only, so taking a subset leaks nothing, and the test
videos in a subset are the same ones the full run scored.

Pass criteria (set before running; see FR-14). Smaller samples widen CIs, so a verdict moving
to "no clear effect" is expected and is not a failure.
  E1  no within-creator tactic effect clearly flips: a full-data "helps" / "hurts" never becomes
      the opposite verdict
  E2  no tactic clearly raises views within creator
  E3  hashtag, caps ratio, | or :, emoji, second person: > 80 % of the pooled views effect
      disappears within creator
  E4  numbers in titles do not clearly raise likes or comments per view within creator
  P1  model order holds for every split x target, within ORDER_TOL:
      TF-IDF >= embeddings > rules > controls only
  P2  within-creator (split_time) views gain over controls stays <= 0.03 for every model
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import sparse

from ytclickbait.models.comparison import MODELS, compare
from ytclickbait.models.effects import TARGETS, build_design, fit_ols
from ytclickbait.report import pooled_vs_within, verdict

log = logging.getLogger(__name__)

COUNTRIES = ["US", "GB", "CA"]
ROBUSTNESS_MODELS = {
    name: MODELS[name]
    for name in ["controls only", "rules", "tfidf", "embeddings", "rules + embeddings"]
}
CONFOUNDED_TACTICS = [
    "has_hashtag",
    "caps_ratio",
    "has_pipe_or_colon",
    "n_emoji",
    "has_second_person",
]
SHRINK_MIN = 0.8
ORDER_TOL = 0.005  # full-data gaps between neighbouring models can be as small as 0.001
WITHIN_VIEWS_GAIN_MAX = 0.03
OPPOSITE = {"helps": "hurts", "hurts": "helps"}


def subset_masks(videos: pd.DataFrame) -> dict[str, np.ndarray]:
    """Boolean row mask per subset, in videos.parquet order."""
    masks = {"single_title": ~videos["title_changed"].to_numpy(dtype=bool)}
    for c in COUNTRIES:
        masks[c] = videos["countries"].map(lambda xs, c=c: c in list(xs)).to_numpy(dtype=bool)
    return masks


def take(
    mask: np.ndarray,
    videos: pd.DataFrame,
    split: pd.DataFrame,
    rules: pd.DataFrame,
    blocks: dict[str, np.ndarray | sparse.csr_matrix],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Same rows from every table, still aligned by video_id, with a fresh 0..n-1 index."""
    for name, table in [("split", split), ("rules", rules)]:
        if not videos["video_id"].equals(table["video_id"]):
            raise ValueError(f"{name} is out of sync with videos")
    idx = np.flatnonzero(mask)
    sub_blocks = {k: b[idx] for k, b in blocks.items()}
    return (
        videos.iloc[idx].reset_index(drop=True),
        split.iloc[idx].reset_index(drop=True),
        rules.iloc[idx].reset_index(drop=True),
        sub_blocks,
    )


def overall_effects(videos: pd.DataFrame, rules: pd.DataFrame) -> pd.DataFrame:
    """Pooled and within-creator OLS on the rule features, all three targets, overall scope."""
    X = build_design(videos, rules)
    g = videos["channel_id"].reset_index(drop=True)
    out = []
    for target in TARGETS:
        y = videos[target].reset_index(drop=True)
        for model, fe in [("pooled", False), ("fixed_effects", True)]:
            res = fit_ols(X, y, g, fixed_effects=fe)
            res.insert(0, "model", model)
            res.insert(0, "scope", "overall")
            res.insert(0, "target", target)
            out.append(res)
    return pd.concat(out, ignore_index=True)


def _fe_verdicts(effects: pd.DataFrame) -> pd.Series:
    d = effects[(effects["model"] == "fixed_effects") & (effects["scope"] == "overall")]
    return pd.Series(
        [verdict(lo, hi) for lo, hi in zip(d["ci_low"], d["ci_high"], strict=True)],
        index=pd.MultiIndex.from_frame(d[["target", "feature"]]),
    )


def effect_checks(full: pd.DataFrame, sub: pd.DataFrame) -> list[dict]:
    """E1 - E4 for one subset, given the full-data and subset effects tables."""
    rows = []
    vf, vs = _fe_verdicts(full), _fe_verdicts(sub)
    flips = [
        f"{t}/{f}: {vf[(t, f)]} -> {vs[(t, f)]}"
        for (t, f) in vf.index
        if vf[(t, f)] in OPPOSITE and vs.get((t, f)) == OPPOSITE[vf[(t, f)]]
    ]
    rows.append({"check": "E1", "passed": not flips, "detail": "; ".join(flips) or "no flips"})

    helps = [f for (t, f), v in vs.items() if t == "log_views" and v == "helps"]
    rows.append({"check": "E2", "passed": not helps, "detail": ", ".join(helps) or "none helps"})

    pv = pooled_vs_within(sub, "log_views").set_index("feature")
    shrink = pv.loc[CONFOUNDED_TACTICS, "shrink"]
    rows.append(
        {
            "check": "E3",
            "passed": bool((shrink > SHRINK_MIN).all()),
            "detail": ", ".join(f"{f} {s:.2f}" for f, s in shrink.items()),
        }
    )

    num = [vs[(t, "has_number")] for t in ["log_likes_per_view", "log_comments_per_view"]]
    rows.append(
        {
            "check": "E4",
            "passed": "helps" not in num,
            "detail": f"likes {num[0]}, comments {num[1]}",
        }
    )
    return rows


def prediction_checks(comp: pd.DataFrame) -> list[dict]:
    """P1 - P2 for one subset's comparison table."""
    r2 = comp.pivot_table(index=["split", "target"], columns="model", values="r2")
    order = ["tfidf", "embeddings", "rules", "controls only"]
    broken = []
    for key, row in r2.iterrows():
        for hi, lo in zip(order, order[1:], strict=False):
            if row[hi] < row[lo] - ORDER_TOL:
                broken.append(f"{key[0]}/{key[1]}: {hi} {row[hi]:.3f} < {lo} {row[lo]:.3f}")
    gains = comp[
        (comp["split"] == "split_time")
        & (comp["target"] == "log_views")
        & (comp["model"] != "controls only")
    ].set_index("model")["r2_gain_vs_controls"]
    return [
        {"check": "P1", "passed": not broken, "detail": "; ".join(broken) or "order holds"},
        {
            "check": "P2",
            "passed": bool((gains <= WITHIN_VIEWS_GAIN_MAX).all()),
            "detail": ", ".join(f"{m} {g:+.3f}" for m, g in gains.items()),
        },
    ]


def run(
    videos: pd.DataFrame,
    split: pd.DataFrame,
    rules: pd.DataFrame,
    blocks: dict,
    seed: int = 42,
    subsets: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Effects, comparison and pass/fail summary for the full data and every subset."""
    masks = {"all": np.ones(len(videos), dtype=bool), **subset_masks(videos)}
    names = ["all", *(subsets or [k for k in masks if k != "all"])]
    effects, comps, summary = [], [], []
    full_effects = None
    for name in names:
        v, s, r, b = take(masks[name], videos, split, rules, blocks)
        log.info("Subset %s: %d videos", name, len(v))
        eff = overall_effects(v, r)
        full_effects = eff if name == "all" else full_effects
        comp = compare(v, s, b, models=ROBUSTNESS_MODELS, seed=seed)
        for table, out in [(eff, effects), (comp, comps)]:
            table.insert(0, "n_videos", len(v))
            table.insert(0, "subset", name)
            out.append(table)
        if name != "all":
            for row in effect_checks(full_effects, eff) + prediction_checks(comp):
                summary.append({"subset": name, "n_videos": len(v), **row})
    return (
        pd.concat(effects, ignore_index=True),
        pd.concat(comps, ignore_index=True),
        pd.DataFrame(summary),
    )
