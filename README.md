# YT ClickBait

Which clickbait title tactics actually go with more views on trending YouTube videos, and
which come with worse audience reception (fewer likes or comments per view)? Does the answer
change by category?

This repo analyzes trending video titles from the US, GB, and CA using hand-crafted clickbait
features and NLP (sentiment, TF-IDF, sentence embeddings). It measures how those features
relate to views and engagement while controlling for video age and the creator.

**Intended users:** YouTube creators and digital marketers choosing titles, and platform
analysts studying engagement.

## Status

| Step | State |
|------|-------|
| Repo structure, environment, tests | Done |
| Load, clean, deduplicate, language filter, train/test splits | Done |
| Rule-based features, VADER + RoBERTa sentiment, TF-IDF, embeddings | Done |
| Real data downloaded and processed (78,180 videos) | Done |
| EDA and feature notebooks | Done (run on real data) |
| TF-IDF Ridge model for views and engagement | Done: `scripts/run_tfidf_model.py`, `notebooks/03_tfidf_results.ipynb` |
| Model comparison (rules, sentiment, TF-IDF, embeddings), OLS effects pooled and within creator, by category | Done: `scripts/run_comparison.py`, `scripts/run_effects.py` |
| Sentiment effects and gain over rules | Done: `python -m ytclickbait.models.sentiment_analysis`, `notebooks/03_sentiment_results.ipynb` |
| Embedding title clusters (k = 8, chosen by a k sweep) | Done: `scripts/run_embedding_clusters.py`, `scripts/run_k_sweep.py` |
| Scaling measurements | Done: features (`scripts/time_features.py`), embeddings (`scripts/time_embeddings.py`), rule-feature Ridge (`notebooks/03_rules_modeling.ipynb`) |
| Tests in CI, including checks on the real data | Done: `.github/workflows/tests.yml` |
| Final report and figures | Done: `notebooks/04_report.ipynb` |
| Robustness checks (single-title videos, per-country fits) | Done: `scripts/run_robustness.py`; 19 of 24 checks pass, main findings hold (report §8) |

## Data

[YouTube Trending Video Dataset](https://www.kaggle.com/datasets/rsrishav/youtube-trending-video-dataset)
by rsrishav, collected with the YouTube Data API. About 200 trending videos per day per
country since August 2020. CC0 license; public metadata only.

The data covers 2020-08-12 to 2024-04-15 (the Kaggle dataset stopped updating then).

**The data is already in the repo**, stored with [Git LFS](https://git-lfs.com/): the six raw
files in `data/raw/` (about 1.2 GB) and the processed tables and embeddings in
`data/processed/` (about 200 MB). After cloning:

```bash
git lfs install
git lfs pull                                                   # everything (~1.4 GB)
git lfs pull --include="data/processed/*"                      # or only the processed data
```

With the processed data you can skip `build_dataset.py` and the slow part of
`build_features.py` (see [Running the pipeline](#running-the-pipeline)).

To download the raw files from Kaggle yourself instead, use a Kaggle API token in
`~/.kaggle/kaggle.json`:

```bash
for f in {US,GB,CA}_youtube_trending_data.csv {US,GB,CA}_category_id.json; do
  uvx --with six kaggle datasets download rsrishav/youtube-trending-video-dataset -f $f -p data/raw
done
cd data/raw && for z in *.zip; do unzip -o "$z" && rm "$z"; done
```

This gives these six files in `data/raw/`:

```
US_youtube_trending_data.csv   US_category_id.json
GB_youtube_trending_data.csv   GB_category_id.json
CA_youtube_trending_data.csv   CA_category_id.json
```

Only these data files are committed (listed in `.gitattributes`); anything else the pipeline
writes to `data/` and `models/`, such as `tfidf.npz` and the TF-IDF vectorizer, is
gitignored and rebuilt locally.

## Setup

Needs [uv](https://docs.astral.sh/uv/) and [Git LFS](https://git-lfs.com/). Python is pinned
to 3.12 (torch and sentence-transformers don't support 3.14 yet).

```bash
uv sync                                   # create .venv and install everything
uv run pytest -m "not slow and not full_data"   # fast tests (< 10 s), no model downloads
uv run pytest                             # also the RoBERTa and MiniLM tests (downloads ~600 MB)
uv run pytest -m full_data                # checks on the real data (needs git lfs pull)
uv run ruff check . && uv run ruff format .   # run before pushing; CI fails on lint errors
```

**macOS 13 or older.** The lock file pins torch 2.15, which only has macOS wheels for macOS 14
and later, so `uv sync` fails there. Install without the lock instead (this resolves an older
torch; results match to within rounding):

```bash
uv venv --python 3.12
uv pip install -e . pytest ruff ipykernel
uv run --no-sync pytest -m "not slow and not full_data"
```

For the notebooks, register the environment as a Jupyter kernel:
`.venv/bin/python -m ipykernel install --user --name yt-clickbait`.

## Running the pipeline

**Fast path (after `git lfs pull`).** The processed tables, RoBERTa scores and embeddings are
already in `data/processed/`. Only the TF-IDF matrix needs rebuilding:

```bash
uv run python scripts/build_features.py --skip-roberta --skip-embeddings
```

This keeps the saved RoBERTa scores and reuses the saved embeddings (it checks their title
fingerprint), so it downloads no models.

**Full rebuild from the raw files.** The first run downloads two models (about 600 MB) and
takes several minutes; it uses the Apple GPU (MPS) when available.

```bash
uv run python scripts/build_dataset.py    # raw CSVs -> videos.parquet + split.parquet
uv run python scripts/build_features.py   # -> rule features, sentiment, TF-IDF, embeddings
```

**Models and report** (about 4 minutes in total):

```bash
uv run python scripts/run_comparison.py   # reports/model_comparison.csv
uv run python scripts/run_effects.py      # reports/effects.csv, usage_rates.csv
uv run python scripts/run_tfidf_model.py  # reports/tfidf_*.csv
uv run python -m ytclickbait.models.sentiment_analysis  # reports/sentiment_*.csv
uv run python scripts/run_embedding_clusters.py  # reports/embedding_clusters.csv
# then run notebooks/04_report.ipynb for the figures
```

**Optional checks:**

```bash
uv run python scripts/run_k_sweep.py      # reports/k_sweep.csv: why 8 clusters (~10 min)
uv run python scripts/time_features.py    # reports/feature_timing.csv: scaling (~3 min)
uv run python scripts/time_embeddings.py  # reports/embedding_timing.csv: scaling (~6 min)
uv run python scripts/test_evidence.py    # test logs for the spec in reports/test-evidence/
```

## What's in the repo

```
.github/workflows/         CI: tests + ruff on every push; real-data checks on main
configs/config.yaml        All settings: paths, countries, seed, model names, TF-IDF params
data/raw/                  The six Kaggle files (Git LFS)
data/processed/            Pipeline outputs; the tables and embeddings are in Git LFS
docs/SPEC.md               Requirements, test cases, status against the spec
docs/AGENT_LOG.md          AI tools used, for what, and where the agent was wrong
models/                    Saved TF-IDF vectorizer (gitignored, rebuilt by build_features)
notebooks/                 01 EDA, 02 feature checks, 03 rules / sentiment / TF-IDF results,
                           04 final report
reports/                   Result CSVs; figures/ (gitignored); test-evidence/ logs
scripts/                   Command-line entry points for the pipeline
src/ytclickbait/
  config.py                Loads the YAML and resolves paths
  data/load.py             Reads country CSVs and category JSONs
  data/clean.py            One row per video, targets, and confounder controls
  data/language.py         English detection (lingua)
  data/split.py            Train/test splits and channel baselines
  features/rules.py        Hand-crafted clickbait features
  features/sentiment.py    VADER and RoBERTa sentiment
  features/tfidf.py        TF-IDF, fit on train rows only
  features/embeddings.py   all-MiniLM-L6-v2 sentence embeddings
  resources/clickbait_words.txt   Editable clickbait phrase list
  models/tfidf_model.py    Ridge on TF-IDF + controls, scoring, top terms
  models/comparison.py     Controls vs rules vs TF-IDF vs embeddings, both splits
  models/effects.py        OLS with channel-clustered CIs, pooled and fixed effects
  models/embedding_model.py   k-means title clusters; shared Ridge fit and scoring
  models/sentiment_analysis.py   Sentiment effects and R² gain over the rules
  rule_based_model_inputs.py     Merge and validate inputs for the rule-feature models
  report.py                Rank tactics: effective, overused, confounded, backlash
tests/                     pytest suite, mostly small synthetic data; `full_data` tests
                           check the real files (types, ranges, missing values, joins)
```

### Outputs (`data/processed/`)

All tables share the same `video_id` row order.

| File | Contents |
|------|----------|
| `videos.parquet` | One row per video: title, channel, category, targets, controls, title history |
| `split.parquet` | `split_group`, `split_time`, and a channel baseline for each split |
| `rule_features.parquet` | 14 clickbait features per title |
| `sentiment.parquet` | VADER (compound/pos/neu/neg) and RoBERTa (neg/neu/pos probabilities, pos − neg) |
| `tfidf.npz` | Sparse TF-IDF matrix (word 1–2 grams); vectorizer in `models/` |
| `embeddings.npy` | 384-dim normalized title embeddings |

## Method decisions

**One row per video.** A video appears once for each day it trended, in each country. We keep
the latest snapshot (highest views) and record `countries`, `n_countries`, `days_trending`,
and `first_trending_date`.

**Targets.** `log_views`; `likes_per_view` and `comments_per_view` (plus log versions).
Engagement is left empty, not zero, when the creator turned likes or comments off.

**Video age.** Days from publish to the snapshot, at least 1. Models use `log_age_days`.

**English only.** The clickbait word list, VADER, and TF-IDF assume English. A title is
dropped only with real evidence it isn't English: it's mostly in a non-Latin script, or the
language detector (lingua) says non-English *and* the title contains common French/Spanish
words ("le", "de", "j'ai", "oficial") or at least 20% of its words carry accents.

This took three tries, each checked by reading random samples of dropped titles:

1. *English confidence ≥ 0.5* dropped most name-heavy English titles
   ("MrBeast | $1 vs $1,000,000 Hotel").
2. *Detector's top guess is English* still dropped about a third of English titles on real
   data, because short titles in caps confuse it: "KSI TALENT SHOW" came out as Tagalog,
   "SIDEMEN RAGE AT IMPOSSIBLE FALL GUYS MAP" as French.
3. *Current rule:* drops 4,050 of 82,230 videos (3,111 trended in CA, mostly Québec
   French). About 29 of 30 sampled drops are truly non-English, and under 1% of kept
   titles are not English (mostly K-pop titles mixing English and Korean).

**Clickbait features.** Length, caps ratio, all-caps words, `!` and `?` counts, numbers,
starting with a number, emojis, brackets, `|` or `:`, hashtags, "you/your", and clickbait
phrase hits. Generic words like "official", "vs", and "breaking" are left out of the phrase
list because they mostly mark music videos, sports, and news. TF-IDF still sees them.

**Sentiment.** VADER is the main, interpretable score; it reacts to caps and `!`, which
matters for clickbait. Twitter-trained RoBERTa (`cardiffnlp/twitter-roberta-base-sentiment-latest`)
is a second, context-aware comparison.

**Eight title clusters.** k-means needs the number of clusters up front. A sweep over k = 4 to
16 (`scripts/run_k_sweep.py`) found no elbow in inertia and a silhouette of about 0.03 for
every k: title topics overlap, so neither picks a k. Stability does. Up to k = 9 a second
seed gives nearly the same clusters (adjusted Rand index ≥ 0.96); from k = 10 it falls to
0.55 – 0.87. Within that range, 8 is the first k that separates sports game highlights from
sports talk. The cost: two clusters' held-out videos are 42 – 51% from three channels, which
k = 7 avoids; the report states this.

**No leakage.** TF-IDF vocabulary is fit only on rows that are train under both splits.
Channel baselines use train rows only. Embedding caches are tied to a fingerprint of the
titles, so a rebuilt dataset can't reuse stale vectors.

## Separating the title's effect from everything else

A video's views depend mostly on things other than its title: the creator's audience,
category, timing, thumbnail, and outside promotion. Large channels also tend to share a
title style, so a naive model would credit the title for what is really channel size. The
pipeline sets up these controls:

- **Channel baseline.** Each video's channel's typical `log_views` from train videos only.
  Train rows use an out-of-fold mean (other folds of the same channel). A leave-one-out mean
  was rejected because it leaks the row's own views: it falls exactly as that video's views
  rise. `log_views - baseline` reads as "views compared to that creator's usual." It only
  carries information for `split_time`; under `split_group` test channels are never in train.
- **Two splits, two questions.** `split_group` keeps every channel entirely in train or
  test: *can a title alone predict how a video does?* There the title may stand in for
  channel information (topic, genre, size), so its gain is what the title reveals, not what
  it adds. `split_time` uses only channels with at least 10 videos and tests on each
  channel's latest 20%, with the channel baseline as a control: *does the title matter
  beyond who made it?* Neither is "the" headline; the report shows both.
- **Pooled vs. within creator.** OLS with channel fixed effects compares a creator's titles
  only with that creator's other titles. An effect that shrinks or flips sign from the
  pooled model was really about which channels use the tactic.
- **Time and context controls.** `publish_week` (news cycles, holidays, platform changes),
  publish hour and weekday (UTC; creator time zone isn't in the data), category, tag count, description length, number of countries.
- **Not available in the data.** Subscriber count, thumbnail, video length, outside
  promotion. The channel baseline partly stands in for subscriber count.

## Title changes

The clean step records `n_distinct_titles`, `title_changed`, `first_title`, and `last_title`
for each video, using the daily snapshots across countries. This catches manual title edits
during trending and translated per-country titles. YouTube's title A/B testing ("Test &
Compare") only began rolling out in July 2025, after this dataset ends (April 2024), so
A/B variants can't appear. Result: 2.9% of videos (about 2,300) trended under more than one
title.

## Analysis and results

Full write-up, figures and numbers: `notebooks/04_report.ipynb`.

**1. Prediction (does the title add anything?).** Ridge on [title features + the same
controls] vs. controls only, for `log_views`, `log_likes_per_view` and
`log_comments_per_view`, on both splits (`reports/model_comparison.csv`). Controls:
`log_age_days`, category, `publish_week`, `publish_hour_utc`, `publish_dow_utc`, `n_tags`,
`log(1 + desc_len)`, `n_countries`, plus the channel baseline for `split_time`.

| Views, R² gain over controls | Unseen channels | Same creators, later videos |
|---|---|---|
| Sentiment (VADER + RoBERTa) | +0.001 | +0.000 |
| Rules (14 clickbait features) | +0.016 | +0.002 |
| Embeddings (MiniLM) | +0.063 | +0.014 |
| TF-IDF (word 1–2 grams) | +0.100 | +0.014 |

Titles help predict views for creators the model has never seen, mostly because they reveal
the topic and kind of channel. Once the creator is known, titles add almost nothing to views.

**2. Which tactics go with views.** OLS on the rule features with channel-clustered 95% CIs,
pooled and within creator (`reports/effects.csv`). No tactic clearly raises views within a
creator; exclamation marks and clickbait phrases go with slightly fewer views. Hashtags,
caps, `|` or `:`, emoji and second person look helpful pooled, but more than 80% of that
disappears within creator.

**3. Engagement.** The same models for likes and comments per view (rows where the creator
turned them off are excluded, not zero). Numbers in titles go with fewer likes and comments
per view. No tactic clearly helps views while hurting engagement, so the data do not show the
classic "clickbait backlash". Within creator, more negative titles go with slightly more
comments per view (about 1–2% per SD; VADER and RoBERTa agree, `reports/sentiment_effects.csv`).

**4. By category.** The same models for each of the top 10 categories. Effects are mostly
unclear; Music shows the most negative tactics.

**5. Title clusters.** k-means (k = 8) on the embeddings groups titles by topic and format.
The highest and lowest held-out residuals (sports and football highlights) are driven by a
few channels, so they describe those channels more than how titles are written.

**6. Robustness.** Effects and the model comparison rerun on single-title videos and on
videos that trended in the US, GB and CA (`scripts/run_robustness.py`, about 45 min). The
main findings hold in every subset; the exact share of the pooled boost that disappears and
the TF-IDF vs. embeddings order within creators vary (report §8).

### Not done

- Stretch goals: fine-tune a small transformer on titles; fetch subscriber counts and video
  length from the YouTube Data API (two confounders this dataset doesn't have).

## Limitations

- **Trending videos only.** Every result holds only for videos that made the trending list,
  not for YouTube as a whole.
- **Correlation, not causation.** The controls narrow other explanations but can't rule them
  out.
- **English only.** Non-English titles are dropped; the count is logged by country.
- **Creator control is partial.** The channel baseline is each channel's typical views, used
  for all three targets, so on `split_time` the creator's usual likes and comments per view
  are not controlled. `split_time` also covers only channels with at least 10 videos.
- **Robustness is partial.** 19 of 24 pre-set checks pass; the failures are about exact
  sizes (how much of a pooled effect disappears, TF-IDF vs. embeddings), not about the main
  findings. Country subsets overlap, so they are not independent replications.
