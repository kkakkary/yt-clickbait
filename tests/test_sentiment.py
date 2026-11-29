import numpy as np
import pandas as pd
import pytest

from ytclickbait.features.sentiment import (
    ROBERTA_COLUMNS,
    merge_cached_roberta,
    roberta_scores,
    vader_scores,
)

TITLES = pd.Series(
    [
        "This is the best day of my life, I love it!",
        "Worst experience ever, I hate this so much",
        "Episode 4 trailer",
    ]
)


def test_vader_signs():
    s = vader_scores(TITLES)
    assert s.loc[0, "vader_compound"] > 0.5
    assert s.loc[1, "vader_compound"] < -0.5
    assert abs(s.loc[2, "vader_compound"]) < 0.2


def test_vader_reads_caps_and_exclamation():
    s = vader_scores(pd.Series(["this is good", "this is GOOD!!!"]))
    assert s.loc[1, "vader_compound"] > s.loc[0, "vader_compound"]


def _vader_table(ids: list[str]) -> pd.DataFrame:
    s = vader_scores(TITLES)
    s.insert(0, "video_id", ids)
    return s


def _saved_table(ids: list[str]) -> pd.DataFrame:
    saved = _vader_table(ids)
    for i, col in enumerate(ROBERTA_COLUMNS):
        saved[col] = [0.1 * i, 0.2 * i, 0.3 * i]
    return saved


def test_skip_roberta_keeps_saved_roberta_columns():
    ids = ["a", "b", "c"]
    saved = _saved_table(ids)
    merged = merge_cached_roberta(_vader_table(ids), saved)
    expected_cols = ["video_id", "vader_neg", "vader_neu", "vader_pos", "vader_compound"]
    assert list(merged.columns) == expected_cols + ROBERTA_COLUMNS
    pd.testing.assert_frame_equal(merged[ROBERTA_COLUMNS], saved[ROBERTA_COLUMNS])
    assert merged["video_id"].tolist() == ids


@pytest.mark.parametrize(
    "saved",
    [
        None,  # no saved file
        _vader_table(["a", "b", "c"]),  # saved file is VADER-only
        _saved_table(["a", "c", "b"]),  # same videos, different order
        _saved_table(["a", "b", "x"]),  # different videos
    ],
)
def test_skip_roberta_refuses_unusable_saved_table(saved):
    assert merge_cached_roberta(_vader_table(["a", "b", "c"]), saved) is None


@pytest.mark.slow
def test_roberta_signs():
    s = roberta_scores(TITLES, batch_size=2)
    assert {"roberta_negative", "roberta_neutral", "roberta_positive"} <= set(s.columns)
    assert s.loc[0, "roberta_score"] > 0.5
    assert s.loc[1, "roberta_score"] < -0.5
    assert (
        s[["roberta_negative", "roberta_neutral", "roberta_positive"]]
        .sum(axis=1)
        .round(4)
        .eq(1)
        .all()
    )


def _synthetic_videos(n_channels=50, per=30, seed=0):
    """Videos where log_views rises 0.5 per unit of vader_compound within a channel and
    roberta_score has no effect. Channels differ in audience size (a creator confound)."""
    from ytclickbait.models.effects import RULE_FEATURES

    rng = np.random.default_rng(seed)
    n = n_channels * per
    ch = np.repeat(np.arange(n_channels), per)
    ids = [f"v{i}" for i in range(n)]
    vader = rng.uniform(-1, 1, n)
    roberta = rng.uniform(-1, 1, n)
    videos = pd.DataFrame(
        {
            "video_id": ids,
            "channel_id": [f"c{c}" for c in ch],
            "log_age_days": rng.normal(size=n),
            "n_tags": rng.poisson(5, n),
            "n_countries": rng.integers(1, 4, n),
            "desc_len": rng.integers(0, 500, n),
            "category_name": rng.choice(["Music", "Gaming", "News"], n),
            "publish_week": rng.integers(1, 5, n),
            "publish_hour_utc": rng.integers(0, 4, n),
            "publish_dow_utc": rng.integers(0, 3, n),
        }
    )
    audience = rng.normal(0, 2, n_channels)[ch]
    videos["log_views"] = audience + 0.5 * vader + rng.normal(0, 0.3, n)
    videos["log_likes_per_view"] = rng.normal(size=n)
    videos["log_comments_per_view"] = rng.normal(size=n)
    rules = pd.DataFrame(rng.poisson(1, (n, len(RULE_FEATURES))), columns=RULE_FEATURES)
    rules.insert(0, "video_id", ids)
    sentiment = pd.DataFrame({"video_id": ids, "vader_compound": vader, "roberta_score": roberta})
    return videos, rules, sentiment


def test_sentiment_effects_recovers_known_effect():
    from ytclickbait.models.sentiment_analysis import sentiment_effects

    videos, rules, sentiment = _synthetic_videos()
    out = sentiment_effects(videos, rules, sentiment, targets=["log_views"])
    fe = out[out["model"] == "fixed_effects"].set_index("feature")
    assert fe.loc["vader_compound", "coef"] == pytest.approx(0.5, abs=0.05)
    assert fe.loc["vader_compound", "ci_low"] > 0  # clearly positive
    assert fe.loc["roberta_score", "ci_low"] < 0 < fe.loc["roberta_score", "ci_high"]  # no effect
    assert set(out["model"]) == {"pooled", "fixed_effects"}


def test_sentiment_effects_drops_missing_targets():
    from ytclickbait.models.sentiment_analysis import sentiment_effects

    videos, rules, sentiment = _synthetic_videos()
    videos.loc[:99, "log_likes_per_view"] = np.nan  # e.g. likes disabled
    out = sentiment_effects(videos, rules, sentiment, targets=["log_likes_per_view"])
    pooled = out[(out["model"] == "pooled") & (out["feature"] == "vader_compound")]
    assert pooled["n"].iloc[0] == len(videos) - 100


def test_sentiment_effects_rejects_misaligned_or_vader_only_table():
    from ytclickbait.models.sentiment_analysis import sentiment_effects

    videos, rules, sentiment = _synthetic_videos()
    with pytest.raises(ValueError, match="out of sync"):
        sentiment_effects(videos, rules, sentiment.iloc[::-1], targets=["log_views"])
    with pytest.raises(ValueError, match="roberta_score"):
        sentiment_effects(
            videos, rules, sentiment.drop(columns="roberta_score"), targets=["log_views"]
        )


def test_sentiment_gain_known_values():
    from ytclickbait.models.sentiment_analysis import sentiment_gain

    rows = [
        # target, split, model, r2, rmse
        ("log_views", "split_group", "controls only", 0.30, 1.10),
        ("log_views", "split_group", "rules", 0.33, 1.05),
        ("log_views", "split_group", "rules + sentiment", 0.34, 1.04),
        ("log_views", "split_time", "rules", 0.50, 0.90),
        ("log_views", "split_time", "rules + sentiment", 0.49, 0.91),
    ]
    comparison = pd.DataFrame(rows, columns=["target", "split", "model", "r2", "rmse"])
    gain = sentiment_gain(comparison).set_index("split")
    assert gain.loc["split_group", "r2_gain"] == pytest.approx(0.01)
    assert gain.loc["split_group", "rmse_gain"] == pytest.approx(0.01)  # lower error = gain
    assert gain.loc["split_time", "r2_gain"] == pytest.approx(-0.01)  # sentiment hurt here
    assert gain.loc["split_time", "r2_rules"] == pytest.approx(0.50)
    assert len(gain) == 2  # one row per target x split, controls-only row ignored
