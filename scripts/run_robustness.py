"""Robustness checks (FR-14, FT-10): single-title videos and per-country subsets.

Usage: uv run python scripts/run_robustness.py   (about 15-20 min, mostly the Ridge fits)
Writes reports/robustness_effects.csv, reports/robustness_comparison.csv and
reports/robustness_summary.csv (pass / fail per subset and check).
"""

from __future__ import annotations

import logging

import pandas as pd

from ytclickbait.config import load_config
from ytclickbait.models.comparison import load_title_blocks
from ytclickbait.models.robustness import run


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config()
    videos, split, blocks = load_title_blocks(cfg)
    rules = pd.read_parquet(cfg.file("rule_features"))

    effects, comparison, summary = run(videos, split, rules, blocks, seed=cfg["seed"])
    out = cfg.root / "reports"
    effects.to_csv(out / "robustness_effects.csv", index=False)
    comparison.to_csv(out / "robustness_comparison.csv", index=False)
    summary.to_csv(out / "robustness_summary.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_colwidth", 120):
        print(summary.to_string(index=False))
    print(f"All checks passed: {bool(summary['passed'].all())}")


if __name__ == "__main__":
    main()
