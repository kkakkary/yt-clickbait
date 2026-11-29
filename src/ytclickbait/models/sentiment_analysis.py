"""Sentiment effects (FR-5, FR-7): does a more positive title go with more views / engagement?

Same OLS as models/effects.py (rule features + controls, channel-clustered CIs, pooled and
within-channel), with two sentiment scores added. Only one score per method is used: the other
six columns are linear combinations (VADER neg+neu+pos = 1, RoBERTa neg+neu+pos = 1,
roberta_score = pos - neg), which would make the regression collinear.

Usage: uv run python -m ytclickbait.models.sentiment_analysis
Writes reports/sentiment_effects.csv, and reports/sentiment_gain.csv (R² / RMSE that sentiment
adds to the Ridge `rules` model, from reports/model_comparison.csv). Associations, not causal.
"""

from __future__ import annotations

import logging

import pandas as pd

from ytclickbait.config import load_config
from ytclickbait.models.effects import RULE_FEATURES, TARGETS, build_design, fit_ols

log = logging.getLogger(__name__)

# vader_compound: -1..1, rule-based, reads caps and "!"; roberta_score: P(pos) - P(neg), -1..1.
SENTIMENT_FEATURES = ["vader_compound", "roberta_score"]


def build_sentiment_design(
    videos: pd.DataFrame, rules: pd.DataFrame, sentiment: pd.DataFrame
) -> pd.DataFrame:
    """effects.build_design (rules + controls) plus the two sentiment scores."""
    video_ids = videos["video_id"].reset_index(drop=True)
    sentiment_ids = sentiment["video_id"].reset_index(drop=True)
    if not video_ids.equals(sentiment_ids):
        raise ValueError("videos and sentiment are out of sync; rerun build_features.py")
    missing = set(SENTIMENT_FEATURES) - set(sentiment.columns)
    if missing:
        raise ValueError(f"sentiment table lacks {sorted(missing)}; run build_features.py in full")
    X = build_design(videos, rules)
    for f in SENTIMENT_FEATURES:
        X[f] = sentiment[f].astype(float).to_numpy()
    return X


def sentiment_effects(
    videos: pd.DataFrame,
    rules: pd.DataFrame,
    sentiment: pd.DataFrame,
    targets: list[str] = TARGETS,
) -> pd.DataFrame:
    """Pooled and fixed-effects OLS per target, all videos. Same columns as effects.csv."""
    X = build_sentiment_design(videos, rules, sentiment)
    g = videos["channel_id"].reset_index(drop=True)
    out = []
    for target in targets:
        y = videos[target].reset_index(drop=True)
        for model, fe in [("pooled", False), ("fixed_effects", True)]:
            log.info("OLS %s | %s", target, model)
            res = fit_ols(X, y, g, features=RULE_FEATURES + SENTIMENT_FEATURES, fixed_effects=fe)
            res.insert(0, "model", model)
            res.insert(0, "scope", "overall")
            res.insert(0, "target", target)
            out.append(res)
    return pd.concat(out, ignore_index=True)


def sentiment_gain(comparison: pd.DataFrame) -> pd.DataFrame:
    """What sentiment adds to prediction: `rules + sentiment` vs `rules`, per target and split.

    Input is reports/model_comparison.csv (Ridge, test rows). `r2_gain` > 0 and `rmse_gain` > 0
    both mean adding sentiment helped.
    """
    wide = comparison.pivot_table(
        index=["target", "split"], columns="model", values=["r2", "rmse"], sort=False
    )
    base, plus = "rules", "rules + sentiment"
    out = pd.DataFrame(
        {
            "r2_rules": wide[("r2", base)],
            "r2_rules_sentiment": wide[("r2", plus)],
            "r2_gain": wide[("r2", plus)] - wide[("r2", base)],
            "rmse_gain": wide[("rmse", base)] - wide[("rmse", plus)],
        }
    )
    return out.reset_index()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config()
    videos = pd.read_parquet(cfg.file("videos"))
    rules = pd.read_parquet(cfg.file("rule_features"))
    sentiment = pd.read_parquet(cfg.file("sentiment"))

    effects = sentiment_effects(videos, rules, sentiment)
    out = cfg.root / "reports"
    out.mkdir(exist_ok=True)
    effects.to_csv(out / "sentiment_effects.csv", index=False)

    shown = effects[effects["feature"].isin(SENTIMENT_FEATURES)]
    cols = ["target", "model", "feature", "coef", "ci_low", "ci_high", "p_value", "std_coef"]
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(shown[cols].to_string(index=False))

    comparison_path = out / "model_comparison.csv"
    if not comparison_path.exists():
        log.warning("%s missing; run scripts/run_comparison.py for the gain table", comparison_path)
        return
    gain = sentiment_gain(pd.read_csv(comparison_path))
    gain.to_csv(out / "sentiment_gain.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(gain.to_string(index=False))


if __name__ == "__main__":
    main()
