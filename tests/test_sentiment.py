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
