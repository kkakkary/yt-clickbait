# Agent-use log

Which AI tools the team used, for what, and the cases where the agent was wrong and how we
found out. Each section is written by the person who did that part of the work.

How we worked with agents overall: requirements and acceptance tests in `docs/SPEC.md` first,
then the agent implements until the tests pass, and a person reviews each result before the
next step. `CLAUDE.md` holds the project rules the agent reads at the start of every session
(commands, gotchas, decisions already made).

---

## Embeddings, scaling, robustness and repo upkeep (Rudy Ramachandran)

### Tools and what they were used for

| Tool | Used for |
|---|---|
| Claude Code (desktop app) | Drafting the embedding sections of the spec (FR-10 – FR-12, EA-1 – EA-9) and the acceptance tests (UT-8 – UT-18) before the code; implementing `models/embedding_model.py` one test at a time; setting up the environment on macOS 13; running tests and reading failures |
| Claude Code | Real-data checks (UT-45, UT-46) and the CI `data-checks` job; fixing CI when ruff failed; timing scripts (`time_embeddings.py`, `time_features.py`); robustness checks (FR-14, `run_robustness.py`); README and spec updates |
| Claude (artifacts in the desktop app) | First drafts of presentation slides and a simple figure of the fake-data test |

I made the decisions (MiniLM, Ridge + clusters, k = 8, the split framing, what to commit) and
reviewed every change before committing; the agent never committed or pushed.

### Cases where the agent was wrong, and how it was found

1. **UT-11 bar set without measuring.** The agent set the cosine bar for "great video!" vs
   "great video!!!" at 0.9 without running the model. Running the slow tests gave 0.89 and the
   test failed. The claim itself held (an unrelated title scored 0.15), so the bar became 0.85
   and EA-3 was rewritten with the measured numbers.
2. **Test count.** The agent wrote that the suite had 30 tests; counting the files showed 27.
   It happened again later (it wrote 86 tests; collecting them showed 95), so test counts in
   the spec are now always taken from `pytest --collect-only`.
3. **Diagram didn't render.** The agent's Mermaid diagram (SPEC §4.2) didn't render on GitHub;
   noticed on the repo page. Fixed with quoted labels and one edge per line.
4. **Environment.** The first rebuilt environment still used an Intel Python left by conda's
   uv, so torch failed to install again. Checking the binary with `file` showed x86_64.
5. **Data test too strict.** The agent's first UT-46 check assumed a video can't trend before
   it is published; it failed on 55 real videos. `trending_date` has no time of day, so a
   trending day up to 9 h "before" publication is expected (and `age_days` is already clipped
   to 1). Loosened to one day.
6. **Which split to trust (caught by me).** The agent framed `split_group` (unseen channels)
   as the honest headline, because on known creators the model "could recognise the creator".
   Putting the TF-IDF views gain on a slide (+0.10 on unseen channels vs +0.01 on known
   creators) made me question it: the unseen-channel gain is the bigger one, so it isn't the
   conservative number. The agent then proposed "trust the smaller gain", which I also
   rejected: it picked the right number for views for the wrong reason. From our own "compare
   each creator to themselves" design decision, I argued that the "does clickbait work"
   question needs same creators, different videos (`split_time`), while `split_group` answers
   a separate question (can a title alone predict how a video does?), where the title partly
   stands in for the channel. Final framing: two splits, two questions (SPEC FR-11). Checking
   the code while doing this showed that the `split_time` channel baseline is mean log views
   for all three targets, so creators' usual likes and comments per view aren't controlled;
   this is now a stated limitation.
7. **Wrong claim about k = 8.** In a slide draft the agent wrote that k = 8 is "the most
   clusters that stay stable". Checking `reports/k_sweep.csv` showed clusters are stable up to
   k = 9; the real reason is that 8 is the first k that splits sports highlights from sports
   talk.
8. **Side effects of running things.** Running the test-evidence script locally rewrote the
   committed evidence logs in `reports/test-evidence/`; noticed in `git status` and restored.
   Similarly, rerunning `build_features.py` produced a `sentiment.parquet` with the same
   content but different bytes; checked with `DataFrame.equals`, recorded under NFR-2, and
   the committed file restored. Since then the agent backs up data files and compares
   checksums before and after any run that writes them.


---

## Rule-based features (In A Park)

<!-- Tools used and for what; at least one case where the agent was wrong and how you noticed. -->

## Sentiment features (Guillermo Montoya)

### Tools and what they were used for

| Tool | Used for |
|---|---|
| Claude Code | Sentiment code, fixes and tests, the sentiment effects analysis, the sentiment-only model, results, spec/README updates, slides |

### Cases where the agent was wrong, and how it was found

1. **RoBERTa columns silently dropped.** The sentiment feature code silently overwrote the
   `sentiment.parquet` file without the RoBERTa columns on it, which meant that the model was
   fit using only controls and VADER columns. Found by auditing the code and outputs, fixed
   and tested (UT-48, UT-49).
2. **A command that would have broken a test file.** The agent tried to add tests with a shell
   command that didn't work, and it skipped the diff review. Found by
   reading the command before approving it; redone as a normal file edit.
3. **An overstated claim.** An agent said TF-IDF and embeddings add "10–20×" more than
   sentiment. Recomputing the numbers showed this only holds for comments (views: about
   140×); the sentence was fixed.
4. **Wrong row count in its plan.** The agent planned for 42 existing rows in
   `model_comparison.csv`, but there were 36 (6 models × 3 targets × 2 splits). Found by
   checking the file before approving the plan.
5. **Missing data setup.** The first audit read the data files before Git LFS was
   installed, so they were small pointer files instead of the real data. Found from a
   `git-lfs not found` line in the output; installed Git LFS, pulled the real data and redid
   the data checks.

## Data pipeline, TF-IDF model, comparison and report (Kevin Kakkary)

### Tools and what they were used for

| Tool | Used for |
|---|---|
| Claude Code (VS Code; Claude Opus 5.5 and Sonnet 5.5) | Project scaffold and environment; first version of the data pipeline (load, clean, language filter, splits) and feature code with tests; Kaggle download and the first real-data run |
| Claude Code | TF-IDF Ridge model, runner and results notebook (FR-13, UT-19 - UT-28); model comparison, OLS effects, tactic ranking and report notebook (FR-6, FR-7, FR-9); spec rows, branches and pull requests |
| Claude Code | Explaining methods (R^2, OLS vs. Ridge, how the creator is held fixed); TF-IDF slide visuals and talk script; reviewing the slide deck against the rubric; building the spec PDF; moving the project out of iCloud; drafting the M3 report |

Method choices (VADER + RoBERTa sentiment, MiniLM, dropping non-English titles, latest
snapshot per video, channel-grouped split) were decided with me before the agent built them.

### Cases where the agent was wrong, and how it was found

1. **Language filter dropped English titles.** The agent's first rule required English
   confidence of at least 0.5. A run on made-up data kept only 57 of about 500 videos, and the
   filter turned out to drop 465 of 522 titles. The second rule (detector's top guess is
   English) looked fine there but dropped about a third of English titles on real data
   ("KSI TALENT SHOW" came out as Tagalog), found by reading samples of dropped titles. The
   third rule drops only on a non-Latin script, or a non-English label plus foreign words or
   accents; about 29 of 30 sampled drops are correct.
2. **Two leaks and a stale cache in the first pipeline.** The TF-IDF vocabulary was fit on
   `split_group` train rows, which include `split_time` test rows; the leave-one-out channel
   baseline leaked each train row's own target; and the embedding cache checked only the row
   count, so changed titles could reuse old vectors. All three were found by a separate
   reviewer-agent pass before the first commit and checked against the code. The tests the
   first agent had written did not catch them.
3. **Test rows leaked into a fill value.** In the TF-IDF model, missing channel baselines were
   filled with a mean over all rows, test rows included. A security-review pass found it. The
   fill now uses train rows only, with a test that changes the test rows and checks that the
   train features do not move (UT-25). Rerunning gave the same results to four decimals.

## Shared work: data pipeline, modeling, testing (all)

<!-- Add cases from shared work here, or in your own section. -->

### M3 submission review (In A Park)

I used Codex to review the remote repository against the M3 rubric and trace the evidence
for the project's tests and scaling claims.

Codex initially said I needed to rerun the fast test suite to satisfy the Scaling criterion.
I questioned that advice because we already had feature and embedding timings at 10,000,
40,000, and 78,180 titles. Checking those measurements against the rubric showed that they
already documented how those steps scaled and whether they met their performance budgets.
Rerunning the fast suite would instead resolve the conflicting timings for the SPEC's
10-second test budget.
