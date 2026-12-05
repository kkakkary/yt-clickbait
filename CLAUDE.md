# CLAUDE.md

Course project: which clickbait title features go with views and engagement on trending
YouTube videos (Kaggle rsrishav dataset, US/GB/CA). See README.md for method and decisions.

## Commands

```bash
uv sync
uv run pytest -m "not slow and not full_data"   # ~3s
uv run pytest                   # ~1 min, runs RoBERTa + MiniLM
uv run ruff check . && uv run ruff format .
uv run python scripts/build_dataset.py
uv run python scripts/build_features.py [--skip-roberta] [--skip-embeddings]
```

## Gotchas

- **Location.** The project lives in `~/Projects/yt-clickbait`, outside iCloud. It used to be in
  iCloud-synced Documents, where iCloud offloaded files, froze Python, and corrupted git's index
  and created duplicate folders. Keep it out of any synced folder.
- **Data comes from Git LFS** (`git lfs install` once, then `git pull`). Without git-lfs a pull
  replaces the data with small pointer files.
- Python pinned to 3.12; torch / sentence-transformers lag behind 3.14.
- Language filter: lingua alone misreads short caps/name-heavy English titles. Drop only on
  evidence (non-Latin script, or lingua non-English plus foreign words/accents). Check any
  change by sampling dropped titles from real data (`data/language.py`).
- Dataset ends 2024-04-15 (Kaggle stopped updating), before YouTube title A/B testing.
- Kaggle download: `uvx --with six kaggle datasets download rsrishav/youtube-trending-video-dataset -f <file> -p data/raw`
  (token in ~/.kaggle/kaggle.json).
- Clean step uses `drop_duplicates(keep="last")`, not `groupby().last()`, which mixes
  non-null values from different snapshots.
- TF-IDF vocabulary and channel baselines must be fit on train rows only.
- All processed tables are row-aligned by `video_id`; build_features checks this against
  split.parquet.

## Decisions made with the user

VADER + RoBERTa sentiment; all-MiniLM-L6-v2 embeddings; drop non-English; latest snapshot
per video; channel-grouped split (plus within-channel time split, added after instructor
feedback about separating title effect from creator); src package + thin notebooks.
