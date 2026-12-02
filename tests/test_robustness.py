"""Tests for models/robustness.py (FR-14). Synthetic data only."""

import numpy as np
import pandas as pd
from scipy import sparse

from ytclickbait.models.effects import TACTIC_FEATURES, TARGETS
from ytclickbait.models.robustness import (
    effect_checks,
    prediction_checks,
    subset_masks,
    take,
)


def _tables():
    videos = pd.DataFrame(
        {
            "video_id": ["a", "b", "c", "d"],
            "title_changed": [False, True, False, False],
            "countries": [["US"], ["US", "GB"], ["CA"], ["GB", "CA"]],
        }
    )
    split = pd.DataFrame(
        {"video_id": videos["video_id"], "split_group": ["train", "test", "train", "test"]}
    )
    rules = pd.DataFrame({"video_id": videos["video_id"], "n_exclaim": [0, 1, 2, 3]})
    blocks = {
        "dense": np.arange(8, dtype=float).reshape(4, 2),
        "sparse": sparse.csr_matrix(np.eye(4)),
    }
    return videos, split, rules, blocks


def test_subset_masks():
    videos, *_ = _tables()
    m = subset_masks(videos)
    assert m["single_title"].tolist() == [True, False, True, True]
    assert m["US"].tolist() == [True, True, False, False]
    assert m["GB"].tolist() == [False, True, False, True]
    assert m["CA"].tolist() == [False, False, True, True]


def test_take_keeps_tables_aligned_and_labels_unchanged():
    """UT-47 (FR-14): every table keeps the same rows in the same order; labels don't change."""
    videos, split, rules, blocks = _tables()
    mask = np.array([False, True, False, True])
    v, s, r, b = take(mask, videos, split, rules, blocks)

    assert v["video_id"].tolist() == ["b", "d"]
    assert s["video_id"].equals(v["video_id"]) and r["video_id"].equals(v["video_id"])
    assert s["split_group"].tolist() == ["test", "test"]
    assert list(v.index) == [0, 1]
    np.testing.assert_array_equal(b["dense"], blocks["dense"][[1, 3]])
    np.testing.assert_array_equal(b["sparse"].toarray(), np.eye(4)[[1, 3]])


def test_take_rejects_misaligned_tables():
    videos, split, rules, blocks = _tables()
    split = split.iloc[::-1].reset_index(drop=True)
    try:
        take(np.ones(4, dtype=bool), videos, split, rules, blocks)
    except ValueError as err:
        assert "out of sync" in str(err)
    else:
        raise AssertionError("misaligned split was accepted")


def _effects(within_ci=(-0.02, -0.01), pooled=0.10, within=0.005):
    """Effects table where every tactic has the same pooled / within numbers."""
    rows = []
    for target in TARGETS:
        for feature in TACTIC_FEATURES:
            rows.append(
                {
                    "target": target,
                    "scope": "overall",
                    "model": "pooled",
                    "feature": feature,
                    "ci_low": pooled - 0.01,
                    "ci_high": pooled + 0.01,
                    "std_coef": pooled,
                }
            )
            rows.append(
                {
                    "target": target,
                    "scope": "overall",
                    "model": "fixed_effects",
                    "feature": feature,
                    "ci_low": within_ci[0],
                    "ci_high": within_ci[1],
                    "std_coef": within,
                }
            )
    return pd.DataFrame(rows)


def test_effect_checks_pass_and_fail():
    full = _effects(within_ci=(-0.02, -0.01))  # every tactic "hurts"
    same = effect_checks(full, _effects(within_ci=(-0.03, 0.01)))  # now "no clear effect"
    assert all(r["passed"] for r in same)

    flipped = {r["check"]: r for r in effect_checks(full, _effects(within_ci=(0.01, 0.02)))}
    assert not flipped["E1"]["passed"]  # hurts -> helps
    assert not flipped["E2"]["passed"]  # a tactic clearly raises views
    assert not flipped["E4"]["passed"]  # numbers clearly raise engagement

    weak_shrink = effect_checks(full, _effects(within_ci=(-0.03, 0.01), within=0.05))
    assert not {r["check"]: r for r in weak_shrink}["E3"]["passed"]  # only 50 % disappears


def _comparison(r2):
    rows = []
    for split in ["split_group", "split_time"]:
        for target in TARGETS:
            for model, value in r2.items():
                rows.append({"split": split, "target": target, "model": model, "r2": value})
    out = pd.DataFrame(rows)
    out["r2_gain_vs_controls"] = out["r2"] - r2["controls only"]
    return out


def test_prediction_checks():
    ok = _comparison({"controls only": 0.30, "rules": 0.31, "embeddings": 0.32, "tfidf": 0.32})
    assert all(r["passed"] for r in prediction_checks(ok))

    bad = _comparison({"controls only": 0.30, "rules": 0.40, "embeddings": 0.32, "tfidf": 0.36})
    res = {r["check"]: r for r in prediction_checks(bad)}
    assert not res["P1"]["passed"]  # rules beat embeddings by more than the tolerance
    assert not res["P2"]["passed"]  # within-creator views gain 0.10 > 0.03
