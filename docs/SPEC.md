# Does Clickbait Work? Title Features and Engagement on YouTube Trending Videos

**Project Specification** · DSC 200, Fall 2026 · Project Update (due Mon 11/23) · Repo: `yt-clickbait`

**Team:** In A Park, Rudy Ramachandran, Guillermo Montoya, Kevin Kakkary (contact)

---

## 1. Introduction

### 1.1 Background & Goal

YouTube titles are the first thing a viewer sees. Creators use "clickbait" tactics
(ALL CAPS, `!!!`, numbers, emojis, "you won't believe…") to win clicks, but it is unclear
which tactics actually go with more views, and whether they cost goodwill afterwards
(fewer likes or comments per view).

**Goal:** measure which clickbait title features are associated with (a) views and
(b) engagement on trending YouTube videos in the US, GB, and CA, after controlling for video
age, timing, category, and the creator, and check whether the answer differs by category.

**How (high level):** clean the public Kaggle trending dataset to one row per video, turn each
title into features (14 hand-crafted clickbait features, VADER + RoBERTa sentiment, TF-IDF,
MiniLM sentence embeddings), then fit interpretable regression models on two train/test
splits — one that holds out whole channels and one that holds the channel fixed — to separate
the title's effect from the creator's.

**Intended users:** creators and marketers choosing titles; analysts studying engagement.

**Definition of done (from the proposal)** and where each item is specified:

| # | Done when… | Requirements |
|---|-----------|--------------|
| D1 | US/GB/CA files load and clean into one deduplicated dataset, one row per video, category names mapped | FR-1, FR-4, FR-8 |
| D2 | Rule-based clickbait features plus sentiment, TF-IDF and embeddings exist for every title | FR-2, FR-5, FR-10 |
| D3 | Models predicting log(views) from (a) rules, (b) TF-IDF, (c) embeddings, controlling for age, are compared on held-out data | FR-3, FR-6, FR-11 |
| D4 | Interpretable models identify which words/features go with higher views and lower likes or comments per view, overall and by category | FR-7, FR-12 |
| D5 | Final report with visualizations ranking the most effective and most overused tactics | FR-9 |

### 1.2 Changes since the proposal

**Q: Is popularity due to the title, or to the creator, social trends, etc.?** We treat
everything that is not the title as a confounder and control for it:

| Confounder | How we handle it |
|------------|------------------|
| Creator (audience size, reputation) | Channel-grouped split, within-channel time split, out-of-fold channel baseline, channel fixed effects (below) |
| Macro trends / news cycles / platform changes | `publish_week` fixed effects |
| Time on platform | `log_age_days` (days from publish to snapshot) |
| Topic | Category, and per-category models |
| Release timing | Publish hour and weekday (UTC) |
| Promotion effort / metadata | Tag count, description length |
| Reach | Number of countries the video trended in |
| Not in the data | Subscriber count, thumbnail, video length, outside promotion — stated as limitations; the channel baseline partly stands in for subscribers |

**Q: How does a single-creator model differ from one that samples across creators?** In a
pooled model a feature can look effective just because big channels happen to use it. We
therefore fit both versions and compare:

- *Across creators* — `split_group`: every channel is entirely train or entirely test.
  Answers "does the title help predict views for a creator the model has never seen?"
- *Within creators* — `split_time`: channels with ≥ 10 videos; each channel's latest
  `ceil(0.20 × n)` videos are test (equal timestamps follow input row order), plus a channel baseline ("this creator's usual views"). OLS with **channel fixed
  effects** compares a creator's titles only against that creator's other titles, like a
  per-creator model pooled across many creators.
- An effect that shrinks or flips sign from pooled to within-creator was about *which
  channels* use the tactic, not the tactic itself.

**Q: Fine-tuning?** Moved to an explicit stretch goal (out of scope for the graded work);
effort goes into the rule / TF-IDF / embedding comparison instead.

**Q: Are multiple titles per video in the dataset?** We checked. The data has daily snapshots,
so we record `n_distinct_titles`, `title_changed`, `first_title`, `last_title` per video.
2.9 % of videos (~2,300) trended under more than one title, from manual edits or per-country
translations. YouTube's built-in title A/B testing ("Test & Compare") only rolled out in July
2025, after the dataset ends (2024-04-15), so A/B variants cannot appear. FR-8 records the
title history, and we rerun the models on single-title videos only as a robustness check.

**Proposal questions we resolved ourselves:** daily trending history is collapsed to one row
per video (latest snapshot, history kept as summary columns); videos trending in several
countries are merged into one row with `countries` / `n_countries`, and per-country fits are a
robustness check. Dislikes are not used (hidden since late 2021). Non-English titles are dropped
because the word list, VADER and TF-IDF assume English (FR-4).

### 1.3 In Scope

- Kaggle *YouTube Trending Video Dataset* (rsrishav), US/GB/CA, 2020-08-12 → 2024-04-15.
- English-language titles only.
- Reproducible pipeline: load → clean → language filter → split → features.
- Targets: `log_views`, `log_likes_per_view`, `log_comments_per_view`.
- Models: controls-only baseline, OLS/Ridge on rule features, Ridge on TF-IDF and embeddings;
  channel fixed-effects comparison; per-category breakdown; robustness checks.
- Automated tests (pytest) for every pipeline module.

### 1.4 Out of Scope

- Causal claims (this is observational; results are associations).
- Non-trending videos; results only describe differences among already-trending videos, not
  what makes a video trend.
- Dislikes (no longer public since late 2021).
- Fine-tuning a transformer (e.g. DistilBERT) — stretch goal only.
- Analysis of individual channels beyond what aggregation and the creator controls need.
- Thumbnails, video content/length, subscriber counts, outside promotion (not in the data).
- Non-English titles and countries other than US/GB/CA.
- Live data collection from the YouTube API (listed only as a stretch goal).
- A deployed product or web app (an interactive "title checker" is a stretch goal).

### 1.5 Work Distribution

| Responsibility | Assigned to |
|----------------|-------------|
| Data pipeline | All members |
| Rule-based features | In A Park |
| Sentiment features | Guillermo Montoya |
| TF-IDF features | Kevin Kakkary |
| Embeddings | Rudy Ramachandran |
| Modeling | All members |
| Testing | All members |

---

## 2. Requirements

Priority: **H** = must have for the project to answer its question, **M** = should have,
**L** = nice to have. Stability: **S** = settled, **V** = may change after modeling.
Each requirement traces to the code that implements it and the test(s) that verify it
(§5). Requirements marked ★ are the ones submitted for grading.

### 2.1 Functional Requirements

| ID | Requirement | Pri / Stab | Implemented in | Verified by |
|----|-------------|-----------|----------------|-------------|
| ★FR-1 | The system shall reduce the raw daily snapshot rows to **exactly one row per `video_id`**, keeping the snapshot with the latest `trending_date` (ties broken by highest `view_count`), and shall drop rows with missing `video_id`, `channelId`, `trending_date`, `publishedAt`, or `view_count ≤ 0`. | H / S | `data/clean.py::clean` | UT-1, FT-1 |
| ★FR-2 | The system shall compute, for every title, the 14 clickbait features listed in §3.2 (`rule_features.parquet`), with all outputs numeric and index-aligned to the input titles. | H / S | `features/rules.py` | UT-2, UT-3, FT-2 |
| ★FR-3 | The system shall assign every video to `split_group` ∈ {train, test} such that **no `channel_id` appears in both**, and to `split_time` ∈ {train, test, excluded} as follows. Videos from channels with fewer than 10 videos are excluded. Within each remaining channel with `n` videos, sort by `published_at` ascending, preserving input row order for equal timestamps. Assign the last `ceil(0.20 × n)` videos to test and the rest to train. The latest train timestamp may equal the earliest test timestamp. | H / S | `data/split.py` | UT-4, UT-5 |
| FR-4 | After removing emojis, URLs, hashtags, mentions, and digits for language analysis, the system shall drop a title as non-English if more than 50% of its letters are non-Latin, or if it has fewer than `language.min_letters` Latin letters (default 10) and at least one non-Latin letter. For titles with at least that many Latin letters, the system shall also drop the title if the detector label is other than `english` (including `unknown`) and either the title contains a word from the filter's French, Spanish, and Portuguese word list (`FOREIGN_WORDS`) or at least 20% of its words contain a non-ASCII Latin letter. Each dropped video shall be counted once for each country where it trended, and those counts shall be logged. | H / V | `data/language.py` | `test_language.py`, FT-1 |
| FR-5 | The system shall produce VADER (compound, pos, neu, neg) and RoBERTa (neg, neu, pos, pos−neg) sentiment for each title. | M / S | `features/sentiment.py` | `test_sentiment.py`, UT-48, UT-49 |
| FR-6 | The system shall fit a controls-only Ridge baseline and title-feature models (rules, sentiment, TF-IDF, embeddings) for `log_views`, and report RMSE and R² on the test rows of both splits. | H / V | `models/comparison.py`, `scripts/run_comparison.py` | UT-35 – UT-39, FT-3 |
| FR-7 | The system shall report OLS coefficients with channel-clustered 95 % CIs for each rule feature, pooled and with channel fixed effects, for all three targets, overall and per top-10 category. | H / V | `models/effects.py`, `scripts/run_effects.py` | UT-29 – UT-34, FT-3 |
| FR-8 | The system shall record per video `n_distinct_titles`, `title_changed`, `first_title`, `last_title`, `countries`, `n_countries`, `days_trending`, and map `category_id` to `category_name` from the country JSON files. | M / S | `data/clean.py` | `test_title_history`, `test_categories_mapped` |
| FR-9 | The system shall produce a report with figures ranking tactics by effect size (most effective) and by high usage with near-zero or negative effect (most overused), for views and engagement. | H / V | notebook 03, `reports/` (not started) | Review of `reports/figures/` |
| FR-10 | The system shall produce one embedding per video from its `title` (the latest-snapshot title) with `all-MiniLM-L6-v2`: 384 `float32` values, L2 norm 1 ± 1e-5, rows in `videos.parquet` order, saved to `embeddings.npy`. Saved vectors shall be reused only when the titles, their order and the model name all match the run that produced them; otherwise they are recomputed. | H / S | `features/embeddings.py` | UT-8, UT-12, UT-13, UT-45, `test_embedding_cache_rejects_changed_titles` |
| FR-11 | The system shall fit Ridge on [embeddings + controls] for each of the three targets, using only train rows with a non-missing target, and report RMSE, R² and row count on test rows for both splits. Each result shall be shown next to (a) controls only, (b) rules + controls and (c) rules + embeddings + controls, so the gain from embeddings is visible. The two splits answer **two different questions** and are reported side by side, neither as the single headline: `split_group` answers *can a title alone predict how a video does?* (the title may stand in for channel information such as topic, genre or size, so the gain is what the title reveals); `split_time` answers *does the title matter beyond who made it?* (the creator's usual views are controlled by the channel baseline). The `split_time` likes / comments per view gains are labelled as still including creator recognition, because the channel baseline is mean log views for all three targets (see EA-5). | H / V | `models/comparison.py`, `scripts/run_comparison.py` (shared `fit_ridge` / `score`), `notebooks/04_report.ipynb` §1 (gain over rules) | UT-15, UT-16, UT-17, FT-6 |
| FR-12 | The system shall group titles with k-means on embeddings fitted on train rows only, and for each cluster report: size, mean `log_views` residual from the controls-only model on test rows, and the 5 titles closest to the centre. Results shall be described as title *topics/formats*, never as caps, emoji or punctuation effects (EA-1 – EA-3). | M / V | `scripts/run_embedding_clusters.py`, [cluster report](../reports/embedding_clusters.csv); k = 8 chosen with `scripts/run_k_sweep.py` ([sweep](../reports/k_sweep.csv)) | UT-18, FT-7 |
| FR-13 | The system shall fit Ridge on [TF-IDF + controls] for each of the three targets, using only train rows with a non-missing target, choose alpha by cross-validation on those rows (folds grouped by `channel_id` for `split_group`), and report RMSE, R², alpha and row counts on test rows for both splits, next to a controls-only Ridge. Controls are `log_age_days`, `n_tags`, `log(1 + desc_len)`, `n_countries`, category, `publish_week`, `publish_hour_utc`, `publish_dow_utc`, plus the channel baseline for `split_time` only. It shall also save the 30 most positive and 30 most negative TF-IDF coefficients per target and split. | H / V | `models/tfidf_model.py`, `scripts/run_tfidf_model.py`, `notebooks/03_tfidf_results.ipynb` | UT-19 – UT-44, FT-8, FT-9 |
| FR-14 | The system shall rerun the overall pooled and within-creator OLS effects (FR-7) and the Ridge comparison (controls only, rules, TF-IDF, embeddings, rules + embeddings; both splits; three targets) on five subsets: videos with a single title (EA-4), and videos that trended in the US, in GB and in CA. Subsets keep the full run's split labels, channel baselines and TF-IDF vocabulary. A subset **passes** when: (E1) no within-creator tactic verdict flips from helps to hurts or back; (E2) no tactic clearly raises views within creator; (E3) for hashtag, caps ratio, `\|` or `:`, emoji and second person more than 80 % of the pooled views effect disappears within creator; (E4) numbers in titles do not clearly raise likes or comments per view within creator; (P1) TF-IDF ≥ embeddings > rules > controls only in R² for every split × target, within 0.005; (P2) the `split_time` views gain over controls stays ≤ 0.03 for every model. A verdict moving to "no clear effect" is not a failure (smaller samples widen CIs). Criteria set 2026-12-01, before the run. | M / V | `models/robustness.py`, `scripts/run_robustness.py` | UT-47, FT-10 |
| FR-15 | The system shall report OLS coefficients with channel-clustered 95 % CIs for `vader_compound` and `roberta_score`, added to the 14 rule features and the FR-7 controls, pooled and with channel fixed effects, for all three targets on all videos (`reports/sentiment_effects.csv`, same columns as `effects.csv`). Only one score per method enters the model (SA-6). Rows with a missing target are dropped, not set to 0. It shall also report the R² and RMSE gain of `rules + sentiment` over `rules` per target and split from `model_comparison.csv` (`reports/sentiment_gain.csv`). | M / V | `models/sentiment_analysis.py`, `notebooks/03_sentiment_results.ipynb` | UT-50 – UT-53, FT-11 |

### 2.2 Non-Functional Requirements

| ID | Requirement | Pri / Stab | How verified |
|----|-------------|-----------|--------------|
| ★NFR-1 **No leakage** | TF-IDF vocabulary/IDF and channel baselines shall be fit using train rows only; a train row's channel baseline shall not change when its own target changes. Anything fitted on top of embeddings (scaling, PCA, k-means, Ridge and its alpha search) shall also use train rows only: changing test rows shall not change the fitted model. Generating embeddings for all rows is allowed because the model is pretrained and learns nothing from our data. | H / S | UT-6, UT-15, UT-18, `test_fit_on_train_only` |
| ★NFR-2 **Reproducibility** | All settings (paths, countries, seed = 42, model names, TF-IDF params, split sizes) shall live in `configs/config.yaml`; running `build_dataset.py` then `build_features.py` twice on the same raw files shall produce identical outputs: parquet tables identical in content (`DataFrame.equals`; file bytes may differ in parquet metadata), other files byte-identical. **Exception:** `embeddings.npy` computed on different devices (CPU vs. Apple GPU) need only agree to within 1e-4 per value. Dependencies are locked in `uv.lock` (Python 3.12). | H / S | FT-1 run twice + content compare for parquet, file hash compare for the rest; UT-14 |
| ★NFR-3 **Performance** | The fast test suite (`pytest -m "not slow and not full_data"`) shall finish in < 10 s on a laptop (the real-data checks, marked `full_data`, run in their own CI job and have no time budget); `build_features.py --skip-roberta --skip-embeddings` shall finish in < 2 min on the full ~78 k videos. Embedding all ~78 k titles (`embed_titles`, laptop CPU) shall take < 10 min, and reloading them from the cache < 5 s. | M / S | Timed runs; `scripts/time_embeddings.py`, `scripts/time_features.py` |
| NFR-4 **Data integrity** | All processed tables shall be row-aligned by `video_id`; `build_features.py` shall abort with an error if `videos.parquet` and `split.parquet` are out of sync. | H / S | FT-2 |
| NFR-5 **Maintainability** | Code shall pass `ruff check`; logic lives in `src/ytclickbait/`, notebooks only call it; the clickbait phrase list is an editable text file. | M / S | `ruff check .` in CI/local |
| NFR-6 **Privacy / licensing / data storage** | Only the public CC0 dataset (public video metadata, no personal data) is used. The raw country files and the shared processed outputs (`videos`, `split`, `rule_features`, `sentiment` Parquet files, `embeddings.npy` + its `.sha256` fingerprint) are committed so the team works from identical inputs. Large files (trending CSVs, `*.parquet`, `embeddings.npy`) shall be stored with Git LFS per `.gitattributes`, never as ordinary Git objects. Other generated files (`models/`, TF-IDF matrix, figures) stay git-ignored. Secrets (`kaggle.json`, `.env`) shall never be committed. | H / S | `git lfs ls-files` lists every large data file; `.gitattributes` / `.gitignore` review |

---

## 3. Data Models

### 3.1 Description

Source: Kaggle *YouTube Trending Video Dataset* (rsrishav), gathered with the YouTube Data
API: ~200 trending videos per day per country. One CSV per country (each row = one video on
one trending day) plus one JSON per country mapping `categoryId` → name. After cleaning and
the language filter: **78,180 unique English videos** (4,050 of 82,230 dropped as non-English).

### 3.2 Schema and Storage

**Raw input** — `data/raw/{US,GB,CA}_youtube_trending_data.csv` (one row = video × day × country)

| Column | Type | Description |
|--------|------|-------------|
| `video_id` | str | YouTube video id |
| `title` | str | Title on that day |
| `publishedAt` | datetime (UTC) | Upload time |
| `channelId`, `channelTitle` | str | Creator |
| `categoryId` | int | YouTube category |
| `trending_date` | datetime | Snapshot date |
| `tags` | str | `|`-separated tags or `[None]` |
| `view_count`, `likes`, `comment_count` | int | Cumulative counts at snapshot |
| `comments_disabled`, `ratings_disabled` | bool | Creator turned signal off |
| `description` | str | Video description |

**Processed** — `data/processed/`, Parquet / NumPy, all row-aligned and sorted by `video_id`:

| File | Rows × cols | Key columns |
|------|-------------|-------------|
| `videos.parquet` | 1 per video | ids, `title`, `category_name`; history: `countries`, `n_countries`, `days_trending`, `n_distinct_titles`, `title_changed`; controls: `age_days`, `log_age_days`, `publish_hour_utc`, `publish_dow_utc`, `publish_week`, `n_tags`, `desc_len`; targets: `log_views`, `likes_per_view`, `comments_per_view`, `log_likes_per_view`, `log_comments_per_view` (NaN if disabled) |
| `split.parquet` | 1 per video | `split_group`, `split_time`, `channel_baseline_split_group`, `channel_baseline_split_time` |
| `rule_features.parquet` | 1 per video × 14 | `n_chars`, `n_words`, `caps_ratio`, `n_caps_words`, `n_exclaim`, `n_question`, `has_number`, `starts_with_number`, `n_emoji`, `has_brackets`, `has_pipe_or_colon`, `has_hashtag`, `has_second_person`, `n_clickbait_words` |
| `sentiment.parquet` | 1 per video × 8 | VADER compound/pos/neu/neg; RoBERTa neg/neu/pos, pos−neg |
| `tfidf.npz` | 78 k × ~21 k sparse | word 1–2-gram weights (vectorizer in `models/tfidf_vectorizer.pkl`) |
| `embeddings.npy` | 78 k × 384 float32 | normalized all-MiniLM-L6-v2 vectors (cache keyed by title fingerprint) |
| `reports/tfidf_metrics.csv` | 12 rows | target, split, model, alpha, n_train, n_test, RMSE, R², R² gain vs. controls |
| `reports/model_comparison.csv` | 42 rows | model × target × split with RMSE, R², gains over controls, `primary` flag |
| `reports/effects.csv` | 924 rows | OLS coefficient, SE, 95 % CI, standardized effect, % effect per target, scope (overall + top-10 categories), model (pooled / fixed effects) |
| `reports/sentiment_effects.csv` | 96 rows | same columns as `effects.csv`, overall scope only; 14 rule features + `vader_compound` + `roberta_score` × 3 targets × 2 models |
| `reports/sentiment_gain.csv` | 6 rows | target, split, R² of rules and rules + sentiment, R² gain, RMSE gain |
| `reports/usage_rates.csv` | 14 rows | share of titles using each rule feature |
| `reports/tfidf_top_terms.csv` | 360 rows | target, split, direction, term, coefficient (30 positive + 30 negative per target and split) |

**Storage/management:** files under `data/`; raw files and the processed outputs above are
versioned in Git through Git LFS (run `git lfs install && git lfs pull` after cloning) and can
also be re-created from the Kaggle download + two scripts. The TF-IDF matrix and saved models
stay local (git-ignored). Parquet for tables, `.npz`/`.npy` for matrices; code and config
versioned in Git.

### 3.3 Assumptions & Constraints

- The latest snapshot's counts represent the video's performance; `log_age_days` adjusts for
  how long it had to accumulate views.
- Times are UTC; creator time zones are unknown.
- Data ends 2024-04-15, before YouTube's title A/B testing (July 2025), so title variants are
  manual edits or translations (2.9 % of videos).
- Only trending videos are observed (selection bias); subscriber count, thumbnail and length
  are unavailable — the channel baseline partly stands in for channel size.
- Language detection is imperfect: ~1 in 30 dropped titles is actually English; < 1 % of kept
  titles are not.

**Embedding assumptions** (IDs are referenced by FR-11, FR-12 and the tests in §5):

| ID | Assumption / constraint | Consequence | Checked by |
|----|------------------------|-------------|------------|
| EA-1 | MiniLM lowercases text, so ALL CAPS is invisible to it. | Caps findings come from rule features only. | UT-9 |
| EA-2 | Most emojis become an "unknown" token. | Emoji findings come from `n_emoji` only. | UT-10 |
| EA-3 | Repeating `!` changes the vector only a little: "great video!" vs "great video!!!" has cosine ≈ 0.89, against ≈ 0.15 for an unrelated title. Embeddings can't measure how much punctuation a title uses. | Punctuation findings come from `n_exclaim` / `n_question` only. | UT-11 |
| EA-4 | Only the latest title is embedded (2.9 % of videos changed title). | Covered by the single-title robustness check (FR-14). | FT-10 |
| EA-5 | Titles often name the channel or series, and channels have a recognizable style, so embeddings can partly identify the creator (the confounder we are removing). Embeddings also encode topic, which overlaps with category. | Report both splits with the question each answers (FR-11). On `split_group` the gain is partly the title identifying the kind of channel; on `split_time` the channel baseline removes the creator's usual views, but not their usual likes / comments per view. | FT-6 |
| EA-6 | 384 dimensions are too many for readable OLS coefficients. | Ridge for prediction; clusters for interpretation (FR-12). | — |
| EA-7 | Vectors are normalized, so a dot product equals cosine similarity; identical titles get identical vectors (repeat formats like "Official Trailer" cluster tightly). | Nearest-neighbour checks and k-means rely on this. | UT-8, UT-12 |
| EA-8 | The saved-vector check covers titles, order and model name, not batch size or library version (pinned by `uv.lock`). The first run needs internet to download the model (~90 MB) to the Hugging Face cache outside the repo. | Re-run embeddings by hand after upgrading `sentence-transformers`. | UT-13 |
| EA-9 | The model is English-only. | Another reason for the language filter; mixed-language titles that are kept (~1 %) may embed poorly. | — |

**TF-IDF assumptions** (IDs are referenced by FR-13 and the tests in §5):

| ID | Assumption / constraint | Consequence | Checked by |
|----|------------------------|-------------|------------|
| TA-1 | TF-IDF lowercases and its token pattern drops punctuation (it keeps `$` and single digits). | Caps and `!` / `?` findings come from rule features only. | — |
| TA-2 | Terms are mostly topics, formats and names (`epl`, `mv`, `trailer`, `reaction`), so TF-IDF partly identifies category, series and creator (the same confound as EA-5). Engagement R² gains are large (up to +0.27) and mostly reflect this. | Top terms are described as topics/formats, never as clickbait tactics. The `split_time` `log_views` gain (+0.014) is the cleanest title-only estimate. | FT-8 |
| FT-9 | Final report | FT-3 and FT-8 passed; `build_features.py` run | 1. `run_comparison.py` 2. `run_effects.py` 3. Execute `notebooks/04_report.ipynb` 4. A person reads the figures and findings | `reports/model_comparison.csv` (42 rows: 7 models × 3 targets × 2 splits), `effects.csv`, `usage_rates.csv`; eight figures in `reports/figures/` (01 – 06, plus 05a / 05b engagement rankings); findings name tactics only when their CI excludes 0 and describe the rest as unclear | Figures regenerate from the CSVs (FR-7, FR-9, EF-1 – EF-8) |
| TA-3 | Vocabulary and IDF weights are fit on rows that are train under both splits (`build_features.py`). | No test title shapes the vocabulary (NFR-1). The model's scaler, one-hot categories, baseline fill and alpha search also use train rows only. | UT-19, UT-23 – UT-25 |
| TA-4 | Ridge coefficients on correlated n-grams (a word and the phrases containing it) are shared between them. | Read top terms as a group, and trust terms that appear under both splits more. | FT-8 |
| TA-5 | Rows with likes or comments disabled have NaN engagement and are skipped, never set to 0. | Row counts differ by target (see `n_train` / `n_test`). | UT-20 |
| TA-6 | Matrix columns must match the vectorizer vocabulary, or coefficients would get the wrong term labels. | `run()` and `top_terms()` raise `ValueError` on a mismatch. | UT-28 |
| UT-29 | `test_effects.py::test_fixed_effects_recovers_within_channel_effect_pooled_is_biased` | 60 channels; channels that use `!` more get more views; true within-channel effect −0.10 | `fit_ols` pooled and fixed effects | Pooled coefficient > 0; fixed-effects coefficient ≈ −0.10 with the truth inside its CI | — (FR-7, EF-3, EF-8) |
| UT-30 | `test_effects.py::test_missing_targets_are_dropped_not_zeroed` | 50 targets set to NaN | `fit_ols` | Same result and `n` as fitting without those rows | — (FR-7) |
| UT-31 | `test_effects.py::test_clustered_se_wider_than_naive_when_channel_effects_exist` | Same data | Compare clustered and naive standard error | Clustered is larger | — (FR-7) |
| UT-32 | `test_effects.py::test_constant_feature_gives_nan_not_error` | Feature that is always 0 | `fit_ols` | NaN coefficient, no error | — (FR-7) |
| UT-33 | `test_effects.py::test_usage_rates_and_design_alignment` | 4 titles; misaligned videos and rules | `usage_rates`, `build_design` | Rates 0.5; reversed row order raises "out of sync" | — (NFR-4, EF-6) |
| UT-34 | `test_effects.py::test_standardized_effect_is_coef_times_sd` | Same data | `fit_ols` | `std_coef` = coef × SD of the feature | — (EF-2) |
| UT-35 | `test_comparison.py::test_informative_block_beats_controls_and_noise_does_not` | Synthetic signal in one block, noise in another | `compare` | Signal block R² > 0.8 > controls; noise block < 0.3; `split_group` marked primary | — (FR-6) |
| UT-36 | `test_comparison.py::test_test_rows_do_not_change_scaling_or_fit` | Test rows multiplied by 1000 | `scale_on_train` | Train rows scale identically | — (NFR-1) |
| UT-37 | `test_comparison.py::test_same_rows_scored_for_every_model` | 3 models | `compare` | One value of `n_train` and `n_test` | — (FR-6) |
| UT-38 | `test_comparison.py::test_scale_on_train_uses_train_stats` | 3 rows, 2 train | `scale_on_train` | Train rows map to −1 and +1 | — (NFR-1) |
| UT-39 | `test_comparison.py::test_requires_controls_only_baseline` | No baseline in `models` | `compare` | Raises `ValueError` | — (FR-6) |
| UT-40 | `test_report.py::test_verdict_uses_ci_not_point_estimate` | CIs above, below and across 0, and NaN | `verdict` | helps / hurts / no clear effect / not estimated | — (FR-9, EF-5) |
| UT-41 | `test_report.py::test_rank_and_overused` | Common-and-harmful, common-and-flat, rare-and-helpful tactics | `rank_tactics` | Top is the helpful one; common non-helpful ones are overused, rare ones are not | — (FR-9, EF-7) |
| UT-42 | `test_report.py::test_missing_slice_raises` | Unknown target | `rank_tactics` | Raises `ValueError` | — (FR-9) |
| UT-43 | `test_report.py::test_pooled_vs_within_flags_confounded_tactic` | Hashtag helpful pooled, nothing within | `pooled_vs_within` | Flagged confounded; 96 % shrink | — (FR-9, EF-8) |
| UT-44 | `test_report.py::test_backlash_flag` | Emoji helps views, hurts likes | `backlash` | Flagged; exclamation not | — (FR-9, EF-6) |

**Effects and ranking assumptions** (IDs are referenced by FR-7, FR-9 and the tests in §5):

| ID | Assumption / constraint | Consequence | Checked by |
|----|------------------------|-------------|------------|
| EF-1 | The OLS models describe the whole dataset (inference), so they use every video and no train/test split. | NFR-1 applies to the prediction models (FR-6), not to these. | — |
| EF-2 | Rule features have different units. | Effects are reported per 1 SD (`std_coef`) for comparison, and per raw unit with `pct_effect = 100 (exp(b) - 1)`. | UT-34 |
| EF-3 | Fixed effects are done by subtracting each channel's mean from every variable; channels with one video drop out. Standard errors are clustered by channel but not adjusted for the absorbed means. | With about 12,000 channels the difference is small. | UT-29 |
| EF-4 | Within a category the one-hot controls (hour, week, weekday) can be collinear, so their own coefficients are undetermined. | Rule-feature coefficients are unaffected (rank of features + controls = rank of all columns, checked on real data). | — |
| EF-5 | 14 features × 3 targets × 11 scopes × 2 models are tested; about 1 in 20 CIs will exclude 0 by chance. | Category results are leads, not findings; a tactic is called helpful or harmful only if its 95 % CI excludes 0. | UT-40 |
| EF-6 | `n_chars` and `n_words` describe length, and `caps_ratio` is nonzero in almost every title. | Length features are controls, not ranked as tactics; `caps_ratio` counts as used at 0.5 or more. | UT-44 |
| EF-7 | "Common" means used in at least 10 % of titles; "overused" means common and not clearly helpful (within-creator CI not above 0). | The threshold is a judgment call (`report.HIGH_USAGE`). | UT-41 |
| EF-8 | Titles use different tactics in different categories and channels. | The pooled model can credit a tactic with a channel's size; compare with the within-creator model before believing a pooled effect. | UT-29, UT-43 |

**Sentiment assumptions** (apply to FR-5 and FR-15):

| ID | Assumption / constraint | Consequence | Checked by |
|----|------------------------|-------------|------------|
| SA-1 | RoBERTa (`cardiffnlp/twitter-roberta-base-sentiment-latest`) was trained on tweets, not video titles. | Used as a second, context-aware score next to VADER, not as ground truth. | `test_sentiment.py::test_roberta_signs` (slow; signs only) |
| SA-2 | RoBERTa input is truncated at 64 tokens (`max_length=64`); titles are at most 100 characters. | Words past token 64 are not scored. The share of titles affected is not measured yet. | — |
| SA-3 | VADER runs on the raw title, so caps, `!` and some emoji change the score (e.g. "pasta night" 0, with 😱 −0.70, 😂 +0.44, 🔥 −0.34; ❤️ and 🤩 stay 0). | VADER overlaps with `caps_ratio`, `n_exclaim` and `n_emoji`; FR-15 fits sentiment together with the rule features, so its effect is net of them. | `test_sentiment.py::test_vader_reads_caps_and_exclamation` |
| SA-4 | 52 % of titles score exactly 0 on VADER compound (no lexicon word). | VADER effects rest on the other half of titles; RoBERTa scores every title. | — (real data, 2026-12-02) |
| SA-5 | VADER and RoBERTa agree only moderately: Pearson r = 0.48 between `vader_compound` and `roberta_score` on the 78,180 titles. | Both scores are reported side by side (FR-15) rather than one standing in for the other. | `notebooks/03_sentiment_results.ipynb` |
| SA-6 | VADER neg + neu + pos = 1, RoBERTa neg + neu + pos = 1, and `roberta_score` = pos − neg. | Only `vader_compound` and `roberta_score` enter the FR-15 OLS; the other columns would make it collinear. | UT-52 (rejects a table without `roberta_score`) |

---

## 4. System Architecture Diagrams

### 4.1 Activity Diagram — pipeline run

```mermaid
flowchart TD
    A([Start]) --> B[Download 6 Kaggle files to data/raw]
    B --> C[load_all: read CSVs + category JSON]
    C --> D[clean: drop bad rows, 1 row/video, controls, targets]
    D --> E{English?}
    E -- no --> X[Drop + log count by country]
    E -- yes --> F[group_split + within_channel_time_split]
    F --> G[channel_baseline per split, train rows only]
    G --> H[(videos.parquet, split.parquet)]
    H --> I{ids aligned?}
    I -- no --> Z([Abort with error])
    I -- yes --> J[rule features] & K[VADER/RoBERTa] & L[TF-IDF fit on train] & M[MiniLM embeddings]
    J & K & L & M --> N[(feature files)]
    N --> O[Models + reports]
    O --> P([End])
```

**Description:** the ordered steps and decision points from raw files to model results,
including the two guard points (language filter and the ID-alignment check).
**Why this type:** our system is a batch pipeline; an activity diagram shows the control flow
and branching (what gets dropped, where it can fail) more directly than structural diagrams.

### 4.2 Component Diagram — code structure

```mermaid
flowchart LR
    subgraph CONFIG["Config"]
      CFG["configs/config.yaml"] --> CP["config.py"]
    end
    subgraph DATA["ytclickbait.data"]
      LD["load.py"] --> CL["clean.py"] --> LG["language.py"] --> SP["split.py"]
    end
    subgraph FEAT["ytclickbait.features"]
      RU["rules.py"]
      SE["sentiment.py"]
      TF["tfidf.py"]
      EM["embeddings.py"]
      WL[("clickbait_words.txt")] --> RU
    end
    subgraph MODELS["ytclickbait.models (in progress)"]
      MO["regression + reporting"]
      EMM["embedding_model.py"]
      TFM["tfidf_model.py"]
      CMP["comparison.py"]
      EFF["effects.py"]
      SA["sentiment_analysis.py"]
    end
    S1["scripts/build_dataset.py"] --> LD
    S1 --> SP
    S2["scripts/build_features.py"] --> RU
    S2 --> SE
    S2 --> TF
    S2 --> EM
    CP --> S1
    CP --> S2
    EM -.->|"embeddings.npy"| EMM
    TF -.->|"tfidf.npz"| TFM
    SE -.->|"sentiment.parquet"| SA
    EFF --> SA
    S3["scripts/run_tfidf_model.py"] --> TFM
    CP --> S3
    NB["notebooks 01-03"] --> MO
    NB --> EMM
    NB --> TFM
    CMP --> RPT["report.py"]
    EFF --> RPT
    NB --> RPT
    T["tests"] -.->|"verifies"| DATA
    T -.->|"verifies"| FEAT
    T -.->|"verifies"| EMM
    T -.->|"verifies"| TFM
    T -.->|"verifies"| CMP
    T -.->|"verifies"| EFF
    T -.->|"verifies"| SA
    T -.->|"verifies"| RPT
```

**Description:** the modules of the `src/ytclickbait` package, which thin scripts and
notebooks call, and which tests cover each.
**Why this type:** shows how responsibilities are split (data vs. features vs. models), which
maps to our work distribution and makes it clear where each requirement is implemented.

### 4.3 Entity-Relationship / Class Diagram — data model

```mermaid
erDiagram
    RAW_SNAPSHOT }o--|| VIDEO : "collapsed into"
    CATEGORY ||--o{ VIDEO : labels
    CHANNEL ||--o{ VIDEO : uploads
    VIDEO ||--|| SPLIT : "assigned"
    VIDEO ||--|| RULE_FEATURES : has
    VIDEO ||--|| SENTIMENT : has
    VIDEO ||--|| TFIDF_ROW : has
    VIDEO ||--|| EMBEDDING : has
    VIDEO {
      str video_id PK
      str channel_id FK
      int category_id FK
      str title
      float log_views
      float log_likes_per_view
      float log_age_days
    }
    SPLIT {
      str video_id PK
      str split_group
      str split_time
      float channel_baseline_split_time
    }
    RULE_FEATURES {
      str video_id PK
      float caps_ratio
      int n_exclaim
      int n_clickbait_words
    }
```

**Description:** many raw snapshots collapse into one `VIDEO`; every feature/split table is
1-to-1 with `VIDEO` on `video_id`.
**Why this type:** the key correctness property of our data (row alignment, one row per
video, channel as grouping key) is a relationship property, which an ER diagram states
explicitly.

### 4.4 Sequence Diagram — `build_features.py` (optional 4th)

```mermaid
sequenceDiagram
    participant U as User
    participant S as build_features.py
    participant P as Parquet files
    participant R as rules / sentiment
    participant T as tfidf
    participant E as embeddings
    U->>S: uv run python scripts/build_features.py
    S->>P: read videos + split
    S->>S: check video_id alignment
    S->>R: rule_features(titles), sentiment_features(titles)
    R-->>P: rule_features.parquet, sentiment.parquet
    S->>T: fit_tfidf(titles, is_train)
    T-->>P: tfidf.npz + vectorizer.pkl
    S->>E: load_or_embed(titles, cache)
    E-->>P: embeddings.npy (reuse cache if fingerprint matches)
```

---

## 5. Test Cases

Unit tests run on small synthetic data in `tests/` (no real data needed), except UT-45 and UT-46, which check the real processed files and skip when they are absent. ★ = graded.

**Spec-driven workflow for embeddings.** UT-8 – UT-18 were written from FR-10 – FR-12 and
EA-1 – EA-9 *before* the modeling code. UT-8 – UT-14 describe how the existing embedding code
behaves and should pass. UT-15 – UT-18 call `ytclickbait.models.embedding_model`, which did
not exist yet, so they failed (red) until it was built one function at a time; all four now
pass. The loop is: make one test pass,
have a person review the result, then do the next. If a test shows an assumption is wrong
(e.g. EA-2 emojis turn out to be read), we update the EA row and the test together rather than
just editing the test.

**Interface the tests assume** (`src/ytclickbait/models/embedding_model.py`):
- `fit_ridge(X, y, is_train, groups=None, alphas=..., seed=42)` → fitted model with
  `.predict(X)`; uses only rows where `is_train` is true and `y` is not missing. With `groups`
  (channel ids) the alpha-search folds keep each channel in one fold.
- `score(model, X, y, mask)` → `{"rmse", "r2", "n"}` on rows where `mask` is true and `y` is
  not missing.
- `fit_ridge` and `score` are the shared versions from `models/tfidf_model.py`, re-exported by
  `embedding_model.py`. An earlier separate copy was removed so that every Ridge model is fitted
  the same way and UT-15 – UT-17 test the code the pipeline runs.
- `fit_clusters(emb, is_train, k, seed=42)` → fitted k-means with `.cluster_centers_` and
  `.predict(emb)`, fitted on train rows only.

### 5.1 Unit Test Cases

| ID | Test (file::function) | Precondition | Input / Steps | Expected result | Postcondition |
|----|----------------------|--------------|---------------|-----------------|---------------|
| ★UT-1 | `test_clean.py::test_keeps_latest_snapshot_across_countries` | Synthetic US/GB/CA CSVs where `v1` trends 3 days in US and GB, latest GB snapshot has 9,000 views and a re-cased title | `load_all` → `clean` | `v1` appears once with `view_count`=9000, `snapshot_country`="GB", `countries`=["GB","US"], `n_countries`=2, `days_trending`=3 | Output has unique `video_id` index (FR-1) |
| ★UT-2 | `test_rules.py::test_clickbaity_title` | Clickbait word list loaded | `title_features("YOU WON'T BELIEVE THIS!!! 😱 10 tips?")` | `n_exclaim`=3, `n_question`=1, `n_emoji`=1, `n_caps_words`=4, `caps_ratio`=18/22, `n_clickbait_words`=1, `has_second_person`=True | No state changed (pure function) (FR-2) |
| ★UT-4 | `test_split.py::test_group_split_has_no_shared_channels` | 20 channels, 120 videos | `group_split(df, test_size=0.25, seed=1)` | Train and test channel sets are both non-empty and disjoint | Every row labelled train/test (FR-3) |
| UT-3 | `test_rules.py::test_curly_apostrophe_and_word_boundaries` | Word list loaded | "You won’t believe it"; "A bestseller review" | 1 match; 0 matches ("best" inside a word ignored) | — |
| UT-5 | `test_split.py::test_within_channel_split_tests_on_latest_videos` | 5 channels × 15 videos, 15 channels × 3 | `within_channel_time_split(min_videos=10, test_size=0.2)` | Small channels "excluded"; each big channel has 3 test videos, all newer than its train videos | (FR-3) |
| UT-6 | `test_split.py::test_channel_baseline_does_not_leak_own_target` | 2 channels × 50 train rows | Compute baseline; add +100 to row 7's `log_views`; recompute | Row 7's baseline unchanged | (NFR-1) |
| UT-7 | `test_clean.py::test_disabled_engagement_is_nan_not_zero` | Video with ratings/comments disabled | `clean` | `likes_per_view`/`comments_per_view` are NaN | — |

**Embedding unit tests** (`tests/test_embeddings.py`, `tests/test_embedding_model.py`). "Slow" = needs the MiniLM model; run on CPU.

| ID | Test (file::function) | Precondition | Input / Steps | Expected result | Postcondition |
|----|----------------------|--------------|---------------|-----------------|---------------|
| UT-8 | `test_embeddings.py::test_vectors_are_unit_length_float32` (slow) | MiniLM downloaded | Embed a batch of 10 titles | Shape (10, 384), `float32`, every row's L2 norm = 1 ± 1e-5 | — (FR-10, EA-7) |
| UT-9 | `test_embeddings.py::test_caps_are_invisible` (slow) | Same | Embed "YOU WON'T BELIEVE THIS" and "you won't believe this" | Vectors equal within 1e-5 | — (EA-1) |
| UT-10 | `test_embeddings.py::test_different_emojis_look_alike` (slow) | Same | Embed "pasta night 😱" and "pasta night 🔥" | Cosine similarity > 0.99 | — (EA-2) |
| UT-11 | `test_embeddings.py::test_exclamation_count_barely_matters` (slow) | Same | Embed "great video!", "great video!!!", "car crash" | cos(! , !!!) > 0.85 and > cos(!, car crash) | — (EA-3) |
| UT-12 | `test_embeddings.py::test_identical_titles_get_identical_vectors` (slow) | Same | Embed a batch containing "Official Trailer" twice | The two rows are equal within 1e-6 | — (FR-10, EA-7) |
| UT-13 | `test_embeddings.py::test_cache_recomputes_when_model_changes` | Embedding call replaced by a fake that counts calls | `load_or_embed` with model A twice, then model B | Fake called once for A (second run reuses), once more for B | `.sha256` file holds B's fingerprint (FR-10, EA-8) |
| UT-14 | `test_embeddings.py::test_cpu_and_accelerator_agree` (slow; skipped if no GPU) | MPS or CUDA available | Embed 5 titles on CPU and on the GPU | Values agree within 1e-4 | — (NFR-2) |
| UT-15 | `test_embedding_model.py::test_ridge_ignores_test_rows` | 100 synthetic rows, 80 train | Fit; multiply test rows' X by 1000 and set their y to 1e6; fit again | Predictions on train rows identical | — (NFR-1, FR-11) |
| UT-16 | `test_embedding_model.py::test_ridge_skips_missing_targets` | Same; 10 train rows have NaN y | Fit with NaNs; fit again with those rows marked not-train | No error; predictions identical | — (FR-11) |
| UT-17 | `test_embedding_model.py::test_score_known_values` | Stub model that predicts column 0 | `score` on 4 rows with one error of 1, then with one NaN target | RMSE 0 / R² 1 / n 3 on the error-free rows; RMSE 0.5 on all 4; NaN row not counted | — (FR-11) |
| UT-18 | `test_embedding_model.py::test_clusters_fit_on_train_only` | 200 unit vectors, 150 train | `fit_clusters(k=4)`; set test rows to 50 and fit again | Same cluster centres; `.predict` labels all 200 rows | — (NFR-1, FR-12) |
| UT-19 | `test_tfidf_model.py::test_ridge_ignores_test_rows` | 100 synthetic rows, 80 train | Fit; multiply test rows' X by 1000 and set their y to 1e6; fit again | Predictions on train rows identical | — (NFR-1, FR-13) |
| UT-20 | `test_tfidf_model.py::test_ridge_skips_missing_targets` | Same; 10 train rows have NaN y | Fit with NaNs; fit again with those rows marked not-train | Predictions identical | — (FR-13, TA-5) |
| UT-21 | `test_tfidf_model.py::test_group_cv_keeps_channels_together` | 100 rows in groups of 5 | Fit with `groups` | Fit succeeds; chosen alpha is in the grid | — (FR-13) |
| UT-22 | `test_tfidf_model.py::test_score_known_values` | Stub model predicting column 0 | `score` with one excluded row, all rows, and a NaN target | RMSE 0 / R² 1 / n 3; RMSE 0.5 on all 4; NaN row not counted | — (FR-13) |
| UT-23 | `test_tfidf_model.py::test_controls_fit_on_train_only_and_unseen_category_ok` | Category "Rare" only in test rows | `build_controls` | "Rare" not learned; test rows still transform | — (NFR-1, TA-3) |
| UT-24 | `test_tfidf_model.py::test_scaler_ignores_test_rows` | 40 rows, 36 train | Set test rows' `log_age_days` to 1e6; rebuild | Train-row matrix identical | — (NFR-1, TA-3) |
| UT-25 | `test_tfidf_model.py::test_baseline_fill_ignores_test_rows` | Some train rows lack a baseline | Change test rows' baseline; rebuild for `split_time` | Train-row matrix identical | — (NFR-1, TA-3) |
| UT-26 | `test_tfidf_model.py::test_baseline_only_for_split_time` | Same frames | Build controls for both splits | `split_time` has exactly one more column | — (FR-13) |
| UT-27 | `test_tfidf_model.py::test_top_terms_finds_planted_word` | Coefficients with a known max and min | `top_terms(n=1)` | Highest positive and lowest negative term returned; control columns excluded | — (FR-13) |
| UT-28 | `test_tfidf_model.py::test_top_terms_rejects_vocab_mismatch` | 5 coefficients, 2 terms | `top_terms` | Raises `ValueError` | — (TA-6) |
| UT-45 | `test_embeddings.py::test_saved_embeddings_match_real_titles` (full_data; skipped without the real files) | Real `videos.parquet` and `embeddings.npy` present | Load both and the `.sha256` | Shape (number of videos, 384), `float32`, every norm 1 ± 1e-5; `.sha256` equals `titles_fingerprint` of today's titles and model, so row *i* is video *i*'s title | — (FR-10, NFR-4) |
| UT-46 | `test_processed_data.py` (5 tests; full_data; skipped without the real files) | Real `videos`, `split`, `rule_features`, `sentiment` parquet files | Load all four | Joins: ~78,180 unique `video_id`s in the same order in every table. Types / ranges: integer non-negative counts, UTC dates, hour 0–23, rates in [0, 1], sentiment in its range, `log_views` = log(views). Missing: none in keys or titles; likes / comments per view missing exactly when YouTube hides them. `split_group` shares no channel between train and test | — (NFR-1, NFR-4) |
| UT-47 | `test_robustness.py` (5 tests; `::test_take_keeps_tables_aligned_and_labels_unchanged` is the main one) | Synthetic videos, split, rules, a dense and a sparse block | `subset_masks`, `take`, `effect_checks`, `prediction_checks` | Masks pick the right videos; every table keeps the same rows in the same order and split labels don't change; misaligned tables raise; each pass criterion fails on a table built to break it | — (FR-14) |
| UT-48 | `test_sentiment.py::test_skip_roberta_keeps_saved_roberta_columns` | Fresh VADER table and a saved table with RoBERTa columns, same 3 videos | `merge_cached_roberta` | VADER columns then the 4 RoBERTa columns; RoBERTa values equal the saved ones; `video_id` order kept | — (FR-5) |
| UT-49 | `test_sentiment.py::test_skip_roberta_refuses_unusable_saved_table` (4 cases) | No saved table; VADER-only saved table; same videos in another order; different videos | `merge_cached_roberta` | Returns `None` in every case (no stale scores reused) | — (FR-5, NFR-4) |
| UT-50 | `test_sentiment.py::test_sentiment_effects_recovers_known_effect` | 50 channels × 30 videos with different audience sizes; `log_views` rises 0.5 per unit of `vader_compound`, `roberta_score` has no effect | `sentiment_effects` on `log_views` | Fixed-effects `vader_compound` coef 0.5 ± 0.05 with CI above 0; `roberta_score` CI contains 0; both pooled and fixed-effects rows present | — (FR-15) |
| UT-51 | `test_sentiment.py::test_sentiment_effects_drops_missing_targets` | Same data; 100 `log_likes_per_view` set to NaN | `sentiment_effects` on `log_likes_per_view` | `n` = all videos − 100 | — (FR-15) |
| UT-52 | `test_sentiment.py::test_sentiment_effects_rejects_misaligned_or_vader_only_table` | Same data; sentiment rows reversed, or `roberta_score` dropped | `sentiment_effects` | Raises `ValueError` ("out of sync" / names `roberta_score`) | — (FR-15, NFR-4, SA-6) |
| UT-53 | `test_sentiment.py::test_sentiment_gain_known_values` | 5 comparison rows with known R² / RMSE, incl. a controls-only row | `sentiment_gain` | R² gain +0.01 and RMSE gain +0.01 on `split_group`, R² gain −0.01 on `split_time`; one row per target × split | — (FR-15) |

### 5.2 Functional Test Cases

| ID | Scenario | Precondition | Steps | Expected result | Postcondition |
|----|----------|--------------|-------|-----------------|---------------|
| ★FT-1 | Build dataset end-to-end | 6 Kaggle files in `data/raw/`; `uv sync` done | 1. `uv run python scripts/build_dataset.py` 2. Load `videos.parquet`, `split.parquet` | Exit 0; ~78,180 rows; `video_id` unique and identical order in both files; log reports non-English drops by country and split counts; no test channel in `split_group` train | Processed files exist; rerun gives identical output (NFR-2: same content for parquet, same bytes otherwise) |
| ★FT-2 | Build features & alignment guard | FT-1 passed | 1. `build_features.py --skip-roberta --skip-embeddings` 2. Check outputs 3. Shuffle `split.parquet` rows and rerun | Step 1 exits 0 in < 2 min; `rule_features`, `sentiment`, `tfidf.npz` have the same row count/order as `videos`; step 3 raises `ValueError("…out of sync…")` | Feature files row-aligned (NFR-4) |
| ★FT-3 | Title models beat controls-only baseline | FT-2 passed, models implemented | 1. Fit controls-only Ridge and rules / TF-IDF / embedding models on train rows 2. Score on test rows of both splits | Metrics table with RMSE and R² per model × split; coefficients table with clustered 95 % CIs; test rows never used in fitting | Results saved to `reports/` (FR-6, FR-7) |
| FT-4 | Fast test suite | `uv sync` done | `uv run pytest -m "not slow and not full_data"` | All pass in < 10 s (NFR-3) | — |
| FT-5 | Full test suite incl. models | Internet for first model download | `uv run pytest` | All pass, incl. RoBERTa sentiment signs and UT-8 – UT-14 | Models cached locally |
| FT-6 | Embedding model vs. other title models | FT-2 passed with embeddings; `embedding_model.py` built | 1. For each target and split, fit controls only, rules, embeddings, rules + embeddings (FR-11) 2. Score on test rows | Table of RMSE / R² / n for 4 models × 2 splits × 3 targets; both splits reported with the question each answers (FR-11); gain of embeddings over controls and over rules shown; no test row used in fitting | Table saved to `reports/` (FR-11, EA-5) |
| FT-7 | Embedding clusters report | FT-6 passed | 1. `fit_clusters` on train rows 2. For each cluster, compute size, mean controls-only residual on test rows, 5 titles nearest the centre 3. A person reads the write-up | Report lists every cluster with the three items; wording describes topics/formats and makes no caps, emoji or punctuation claims | Report saved to `reports/` (FR-12, EA-1 – EA-3) |
| FT-8 | TF-IDF model results | FT-2 passed; `tfidf.npz` and vectorizer built | 1. `uv run python scripts/run_tfidf_model.py` 2. Open `notebooks/03_tfidf_results.ipynb` 3. A person reads the top terms | 12 metric rows (3 targets × 2 splits × controls / TF-IDF) with RMSE, R², n; top-term CSV with 60 terms per target and split; no test row used in fitting; wording treats top terms as topics/formats (TA-2) | CSVs in `reports/` (git-ignored; regenerate with the script) (FR-13, TA-2, TA-4) |
| FT-10 | Robustness checks | FT-3, FT-6 passed | 1. `uv run python scripts/run_robustness.py` 2. Read `reports/robustness_summary.csv` | Every subset passes E1 – E4 and P1 – P2 (FR-14), or each failure is explained in the report | `reports/robustness_*.csv` (FR-14, EA-4) |
| FT-11 | Sentiment effects and gain | FT-2 run with RoBERTa; FT-3 passed | 1. `uv run python -m ytclickbait.models.sentiment_analysis` 2. Open `notebooks/03_sentiment_results.ipynb` | `sentiment_effects.csv` with 96 rows (16 features × 3 targets × 2 models); `sentiment_gain.csv` with 6 rows (3 targets × 2 splits); results described as associations | CSVs in `reports/` (FR-15, SA-5) |

---

## 6. Code Check-in

**Code:** GitHub repo (shared with `gshippee`) — https://github.com/kkakkary/yt-clickbait.

### 6.1 Reflection

#### Kevin Kakkary

The biggest thing I learned is that the data needed more thought than I expected. Each video
appeared many times, once for every day it was trending, so I had to boil it down to one
record per video first. I also realized that a video's views depend far more on who made it
than on its title. Big channels get big views no matter what, so I had to compare each video
against that creator's usual performance. Without that, the title would get credit that
really belongs to the creator.

I also learned not to trust automatic tools without checking their work. My tool for
removing non-English titles was throwing out many English ones, and I only noticed by reading
through what it removed. Finally, every video in my data was already trending. That means my
results describe what works for successful videos, not for YouTube as a whole.

#### In A Park

One of the most valuable parts of this project was getting to help design a data science project from start to finish. I usually focus on analyzing the data and interpreting the results. This time, I also had to think about what each part of the project should do and how we would know it worked. For the rule-based title features, I chose a sample YouTube title and wrote down exactly what the code should detect, including three exclamation marks, one question mark, and one emoji. Having those expected values gave us clear criteria for deciding whether the test passed. That experience helped me see how decisions made during project design shape the quality of the data we eventually analyze.

#### Guillermo Montoya

At work I wrote every line myself, and every project or pipeline started with understanding the data in a notebook, where it came from, what each column really meant and checking for quality, consistency, etc. A pipeline could take somewhere from days to weeks if the business problem was clear and stakeholder conversations went smooth. Now with agents, I'm impressed at how fast you could build a project and how much the responsibilities have shifted. Moving from writing to verifying code and making code decisions is harder than I expected, since I was used to knowing every single piece of logic that I wrote and why it was there.

The data stage in this project showed me why that data source understanding still matters. For example, some creators disable likes or comments, and a quick analysis or pipeline without much context could easily take wrong assumptions like recording them as 0, which would falsely state that nobody engaged with the video. And that's just one single column, in big projects there could be tens or hundredths of columns from very different sources of data, and so many wrong assumptions could be made. I feel like this is a great tool for building fast, but data quality and context still matter a lot.

#### Rudy Ramachandran

In research I conducted during undergrad, I was advised against using AI to write code for projects - the concern was about modularity. If I used AI to update a script, other features in the script (that I didn't account for) could be changed, breaking other use cases for it. While there is a benefit to understanding every line of code, AI driven development can be much more efficient. In this project for example, I've taken a different approach than all my other coding projects - I've started by updating spec.md for the embeddings and adding acceptance tests. I plan to let the agent implement the embedding steps until the tests pass.

While embedding implementation is still pending, the acceptance tests have surprised me with how many questions I didn't even think of. For instance, I didn't think that using all capitals in a video title has no impact on the embedding, or that the number of exclamation marks used in a video title has very little impact. Writing these tests has greatly improved my grasp of the embeddings, and I believe I now have a much stronger understanding I can evaluate agent implemented code with.

### 6.2 Progress Check against Spec

| Item | Status |
|------|--------|
| FR-1 one row per video | **Met** |
| FR-2 rule features | **Met** |
| FR-3 splits | **Met** |
| FR-4 language filter | **Met** (3rd iteration; validated by sampling dropped titles) |
| FR-5 sentiment | **Met** |
| FR-6 baseline & title models | **Met** (`comparison.py`: controls only, rules, sentiment, rules + sentiment, TF-IDF, embeddings, rules + embeddings; 3 targets × 2 splits on real data) |
| FR-7 coefficients, fixed effects, by category | **Met** (`effects.py`; pooled and within-creator, overall and top-10 categories, 3 targets) |
| FR-8 title / trending history, categories | **Met** (2.9 % of videos changed title) |
| FR-9 final report and figures | **Met** (`notebooks/04_report.ipynb`; eight figures; rankings from `report.py`) |
| FR-10 embedding generation | **Met** (`embeddings.npy`, 78,180 × 384, committed via LFS with its `.sha256`) |
| FR-11 embedding models | **Met** ([results](../reports/model_comparison.csv), [write-up](../notebooks/04_report.ipynb) §1; R² gain of rules + embeddings over rules: `split_group` (title alone predicts) +0.051 views, +0.070 likes, +0.074 comments; `split_time` (beyond the creator) +0.012 views, engagement gains not clean (baseline is views only); TF-IDF still higher; reproduced independently on a second machine. Two-questions framing replaced "`split_group` is primary" on 2026-12-01) |
| FR-12 embedding clusters | **Met** (8 real-data clusters, [results](../reports/embedding_clusters.csv) and [interpretation](../notebooks/04_report.ipynb); k = 8 justified by a k = 4 – 16 [sweep](../reports/k_sweep.csv): seed-stable up to k = 9, no elbow or silhouette optimum) |
| NFR-1 leakage, NFR-2 reproducibility, NFR-4 alignment, NFR-5, NFR-6 | **Met** |
| NFR-3 performance | **Met** for tests (fast suite `-m "not slow and not full_data"`: 79 tests in 3.3 s on an M2 MacBook Air with the real data present, 2026-12-04; budget 10 s. With the `full_data` checks included the same machine takes 122 s, which is why they are outside the budget). **Met** for embeddings ([timing](../reports/embedding_timing.csv), M2 CPU): all 78,180 titles in 195 s (budget 600 s), cache reload 0.05 s (budget 5 s); 10 k / 40 k / 78 k titles took 24 / 104 / 195 s, a steady ~400 titles/s, so time grows linearly (10× data ≈ 33 min, 1.2 GB file); k = 8 k-means 3 / 9 / 16 s. **Met** for features: `build_features.py --skip-roberta --skip-embeddings` on all 78,180 videos took 10 s end to end (budget 120 s); [feature timing](../reports/feature_timing.csv) at 10 k / 40 k / 78 k titles: rules + VADER + TF-IDF 1.0 / 3.8 / 7.5 s, linear, so 10× data ≈ 75 s. RoBERTa (CPU) runs at ~62 titles/s, so all titles ≈ 21 min and 10× ≈ 3.5 h; it is the slowest step and is cached in `sentiment.parquet` (2026-12-01). `build_dataset.py` on the full raw data (806,320 snapshot rows → 78,180 videos) took 50 s wall clock (162 s CPU, one run, M2); no budget was set for it, and at one size only, 10× data is an estimate of ≈ 8 min if linear. Its output reproduced the committed `split.parquet` exactly and `videos.parquet` up to < 5e-7 in `english_confidence` |
| UT-1 … UT-7, FT-4, FT-5 | **Passing** (pytest suite: 95 tests across 16 files) |
| FT-1, FT-2 | **Passing** on the real data (78,180 videos built). FT-2 step 3 run 2026-12-01: with `split.parquet` rows shuffled, `build_features.py` stops with `ValueError: videos.parquet and split.parquet are out of sync`; the file was then restored. Rerunning step 1 gave byte-identical `rule_features.parquet` and `tfidf.npz`; `sentiment.parquet` had identical content (`DataFrame.equals`) but different bytes from the committed copy (parquet metadata from the RoBERTa merge), which meets NFR-2 (parquet compared by content) |
| FR-13 TF-IDF model | **Met** (`tfidf_model.py`, real-data run done; `log_views` R² gain +0.100 on `split_group`, +0.014 on `split_time`) |
| FR-14 robustness checks | **Run, partly robust** (2026-12-01, [summary](../reports/robustness_summary.csv)): 19 of 24 checks pass (4 subsets × 6 criteria). The core findings hold in every subset: no within-creator verdict flips (E1), no tactic clearly raises views within creator (E2), numbers never clearly raise engagement (E4). Failures, reported as set: **E3** in US (second person: 78 % of the pooled effect disappears, not > 80 %), GB (hashtag 79 %, its within-creator effect turns clearly negative) and CA (`\|` or `:` 68 %, also turns negative; second person 9 %, but its pooled effect is ≈ 0 there); **P1** in GB (`split_time` views: TF-IDF 0.676 vs embeddings 0.682, a near tie); **P2** in single-title (TF-IDF `split_time` views gain +0.031 vs +0.014 on all videos; not explained yet). The rerun on all videos matches `model_comparison.csv` to < 5e-5 R² |
| FT-3 | **Passing** (`reports/model_comparison.csv`; TF-IDF rows identical to the FT-8 run, which cross-checks both paths) |
| UT-8 – UT-14 | **Passing** (UT-14 skipped without a GPU). UT-11's bar lowered from 0.9 to 0.85 after measuring 0.89; EA-3 updated |
| UT-45 | **Passing** on the real data (78,180 × 384, 1 s; checked to fail when two titles are swapped, one is dropped, or the model name changes; also runs in the CI `data-checks` job on pushes to main and manual runs, which pulls the real files via LFS; passed on `f0a3da7`) |
| UT-46 | **Passing** on the real data (each check shown to fail on a deliberately broken copy: shuffled split, negative views, missing channel, caps ratio 1.5, a channel in both splits). Found 55 videos whose trending day is up to 9 h before publication (date-only `trending_date`), already handled by clipping `age_days` to 1. Runs in the CI `data-checks` job; passed on `f0a3da7` |
| UT-15 – UT-18 | **Passing** (UT-15 and UT-18 also checked to fail against a deliberately leaky version) |
| UT-19 – UT-28, FT-8 | **Passing** (UT-19, UT-24 and UT-25 mirror the NFR-1 leakage tests; a review found the baseline-fill leak and the vocabulary check, both fixed) |
| UT-47 | **Passing** (`test_robustness.py`, 5 tests; each criterion shown to fail on a table built to break it) |
| FT-10 | **Run** (see FR-14 status: 19 of 24 checks pass, the 5 failures explained there and in the report §8) |
| FR-15 sentiment effects | **Met** (`sentiment_analysis.py`, [effects](../reports/sentiment_effects.csv), [gain](../reports/sentiment_gain.csv), [notebook](../notebooks/03_sentiment_results.ipynb)). Within creator, neither score clearly goes with views; more negative titles go with slightly more comments per view (−0.018 per SD for VADER, −0.010 for RoBERTa, both CIs exclude 0). Adding sentiment to the rules gains < 0.001 R² for views and up to +0.011 for comments per view |
| UT-48 – UT-53 | **Passing** (`test_sentiment.py`: UT-48, UT-49 for the `--skip-roberta` merge; UT-50 – UT-53 for FR-15) |
| FT-11 | **Run** on the real data (96 + 6 rows; 2026-11-28) |
| UT-29 – UT-34 | **Passing** (`test_effects.py`, 6 tests: fixed effects recover the planted within-channel −0.10 while pooled OLS is biased upward; missing targets dropped, not zeroed; clustered SE wider than naive) |
| UT-35 – UT-39 | **Passing** (`test_comparison.py`, 5 tests: informative block beats controls and noise doesn't; test rows don't change scaling or fit; same rows scored for every model; controls-only baseline required) |
| UT-40 – UT-44 | **Passing** (`test_report.py`, 5 tests: verdict uses the CI, not the point estimate; ranking and overuse; pooled-vs-within confound flag; backlash flag) |
| FT-9 | **Passing** on the real data (`notebooks/04_report.ipynb`: eight figures, rankings from `report.py`, §1 updated 2026-12-01 to the two-questions framing). Step 4 signed off by Rudy Ramachandran, 2026-12-04: notebook rerun with no errors, the eight figures checked against their CSVs, and every helps / hurts claim in the findings and the report checked against the CIs in `effects.csv` and `sentiment_effects.csv` |
| FT-6 | **Passing** (`reports/model_comparison.csv`: RMSE / R² / n for all 4 models × 2 splits × 3 targets, both splits reported with their questions (the CSV's `primary` flag, checked by UT-35, marks the `split_group` prediction question), gain over controls in the CSV and over rules in the report §1; fitting uses train rows only via the shared `fit_ridge` and `scale_on_train`, UT-15) |
| FT-7 | **Passing** (manual review by all team members, 2026-11-27: all 8 clusters listed with size, held-out residual and 5 nearest titles; labels checked against 10 random members each, 6 relabelled; channel concentration in clusters 2 and 4 stated; no caps, emoji or punctuation claims. [Report](../notebooks/04_report.ipynb) §7) |

**Changes to the spec during implementation** (M2 → M3):

| Change | Reason |
|---|---|
| Leave-one-out channel baseline → out-of-fold baseline (NFR-1) | Leave-one-out leaks the target: (sum − yᵢ)/(n − 1) falls as yᵢ rises, so a model could read the target back |
| UT-11 bar lowered from 0.9 to 0.85; EA-3 rewritten with measured values | Running the test gave 0.89; the claim held (unrelated title: 0.15), the bar was set before measuring |
| UT-15 – UT-17 now test the shared `fit_ridge` / `score` from `tfidf_model.py` | A separate embedding copy was removed so every Ridge model is fitted the same way and the tests cover the code the pipeline runs |
| FR-12: k = 8 justified by a sweep (`scripts/run_k_sweep.py`, k = 4 – 16) | The spec named no rule for k; elbow and silhouette were flat, so seed stability (≤ 9) and splitting sports highlights from sports talk decided it |
| NFR-3: embedding budget added (< 10 min for all titles on a laptop CPU, < 5 s reload), measured at 10 k / 40 k / 78 k titles | The rubric asks for measured scaling against a budget; set before measuring |
| UT-45 and UT-46 added (real-data checks), run in a CI `data-checks` job | Unit tests only used synthetic data; the rubric asks for input data checks (types, ranges, missing values, joins) |
| UT-46: trending date may be up to one day before publication | 55 real videos trend up to 9 h "before" publication because `trending_date` has no time of day |
| FR-11 / EA-5 / FT-6: "`split_group` is primary" → two splits, two questions | On unseen channels the title partly stands in for the channel, so that gain answers "can a title alone predict?", not "does the title matter beyond the creator?" (`split_time`) |
| FR-14, UT-47, FT-10 added: robustness checks with pass criteria | §1.2, §1.3 and EA-4 promised single-title and per-country reruns but no requirement or test defined them; criteria were written before running |
| NFR-2: parquet outputs compared by content (`DataFrame.equals`), not file bytes | Rebuilding `sentiment.parquet` gives the same table but different bytes (parquet metadata from the RoBERTa merge); the requirement is about reproducible results, and the embeddings already had a tolerance exception |
| NFR-3 / FT-4: fast suite is `-m "not slow and not full_data"` | The real-data checks (UT-45, UT-46) were added after the budget was set; they load the full dataset (122 s locally) and already run in their own CI job |
| FT-9 expected result: six figures → eight | Two engagement ranking figures (05a effect rank, 05b overuse rank) were added to the report on 2026-11-27 to cover FR-9's ranking for likes and comments per view |
| FR-15, SA-1 – SA-6, UT-48 – UT-53, FT-11 added; `sentiment` model added to FR-6 | FR-5 only covered producing the scores; the effects analysis, its tests and the sentiment-only comparison model existed in code without a requirement or assumptions |

**What we'd change in the spec:** the proposal only controlled for video age; we'd have written
the "no leakage" and "creator vs. title" requirements up front. The within-channel time split,
the fuller confounder list, and the out-of-fold channel baseline were added mid-project (after
the proposal feedback, and after finding that leave-one-out baselines leak the target); defining them as requirements first would have saved a rewrite. We'd also
have specified the language-filter acceptance criterion (sampled precision) from the start,
since it took three iterations to get right.
