# SPEC test evidence

| Test | Result | Evidence |
|---|---|---|
| UT-29 | passed | `test_effects.py::test_fixed_effects_recovers_within_channel_effect_pooled_is_biased` · [full log](full.log) |
| UT-30 | passed | `test_effects.py::test_missing_targets_are_dropped_not_zeroed` · [full log](full.log) |
| UT-31 | passed | `test_effects.py::test_clustered_se_wider_than_naive_when_channel_effects_exist` · [full log](full.log) |
| UT-32 | passed | `test_effects.py::test_constant_feature_gives_nan_not_error` · [full log](full.log) |
| UT-33 | passed | `test_effects.py::test_usage_rates_and_design_alignment` · [full log](full.log) |
| UT-34 | passed | `test_effects.py::test_standardized_effect_is_coef_times_sd` · [full log](full.log) |
| UT-35 | passed | `test_comparison.py::test_informative_block_beats_controls_and_noise_does_not` · [full log](full.log) |
| UT-36 | passed | `test_comparison.py::test_test_rows_do_not_change_scaling_or_fit` · [full log](full.log) |
| UT-37 | passed | `test_comparison.py::test_same_rows_scored_for_every_model` · [full log](full.log) |
| UT-38 | passed | `test_comparison.py::test_scale_on_train_uses_train_stats` · [full log](full.log) |
| UT-39 | passed | `test_comparison.py::test_requires_controls_only_baseline` · [full log](full.log) |
| UT-40 | passed | `test_report.py::test_verdict_uses_ci_not_point_estimate` · [full log](full.log) |
| UT-41 | passed | `test_report.py::test_rank_and_overused` · [full log](full.log) |
| UT-42 | passed | `test_report.py::test_missing_slice_raises` · [full log](full.log) |
| UT-43 | passed | `test_report.py::test_pooled_vs_within_flags_confounded_tactic` · [full log](full.log) |
| UT-44 | passed | `test_report.py::test_backlash_flag` · [full log](full.log) |
| UT-1 | passed | `test_clean.py::test_keeps_latest_snapshot_across_countries` · [full log](full.log) |
| UT-2 | passed | `test_rules.py::test_clickbaity_title` · [full log](full.log) |
| UT-4 | passed | `test_split.py::test_group_split_has_no_shared_channels` · [full log](full.log) |
| UT-3 | passed | `test_rules.py::test_curly_apostrophe_and_word_boundaries` · [full log](full.log) |
| UT-5 | passed | `test_split.py::test_within_channel_split_tests_on_latest_videos` · [full log](full.log) |
| UT-6 | passed | `test_split.py::test_channel_baseline_does_not_leak_own_target` · [full log](full.log) |
| UT-7 | passed | `test_clean.py::test_disabled_engagement_is_nan_not_zero` · [full log](full.log) |
| UT-8 | passed | `test_embeddings.py::test_vectors_are_unit_length_float32` · [full log](full.log) |
| UT-9 | passed | `test_embeddings.py::test_caps_are_invisible` · [full log](full.log) |
| UT-10 | passed | `test_embeddings.py::test_different_emojis_look_alike` · [full log](full.log) |
| UT-11 | passed | `test_embeddings.py::test_exclamation_count_barely_matters` · [full log](full.log) |
| UT-12 | passed | `test_embeddings.py::test_identical_titles_get_identical_vectors` · [full log](full.log) |
| UT-13 | passed | `test_embeddings.py::test_cache_recomputes_when_model_changes` · [full log](full.log) |
| UT-14 | skipped | `test_embeddings.py::test_cpu_and_accelerator_agree` · [full log](full.log) |
| UT-15 | passed | `test_embedding_model.py::test_ridge_ignores_test_rows` · [full log](full.log) |
| UT-16 | passed | `test_embedding_model.py::test_ridge_skips_missing_targets` · [full log](full.log) |
| UT-17 | passed | `test_embedding_model.py::test_score_known_values` · [full log](full.log) |
| UT-18 | passed | `test_embedding_model.py::test_clusters_fit_on_train_only` · [full log](full.log) |
| UT-19 | passed | `test_tfidf_model.py::test_ridge_ignores_test_rows` · [full log](full.log) |
| UT-20 | passed | `test_tfidf_model.py::test_ridge_skips_missing_targets` · [full log](full.log) |
| UT-21 | passed | `test_tfidf_model.py::test_group_cv_keeps_channels_together` · [full log](full.log) |
| UT-22 | passed | `test_tfidf_model.py::test_score_known_values` · [full log](full.log) |
| UT-23 | passed | `test_tfidf_model.py::test_controls_fit_on_train_only_and_unseen_category_ok` · [full log](full.log) |
| UT-24 | passed | `test_tfidf_model.py::test_scaler_ignores_test_rows` · [full log](full.log) |
| UT-25 | passed | `test_tfidf_model.py::test_baseline_fill_ignores_test_rows` · [full log](full.log) |
| UT-26 | passed | `test_tfidf_model.py::test_baseline_only_for_split_time` · [full log](full.log) |
| UT-27 | passed | `test_tfidf_model.py::test_top_terms_finds_planted_word` · [full log](full.log) |
| UT-28 | passed | `test_tfidf_model.py::test_top_terms_rejects_vocab_mismatch` · [full log](full.log) |
| UT-45 | passed | `test_embeddings.py::test_saved_embeddings_match_real_titles` · [pipeline log](pipeline.log) |
| UT-48 | passed | `test_sentiment.py::test_skip_roberta_keeps_saved_roberta_columns` · [full log](full.log) |
| UT-49 | passed | `test_sentiment.py::test_skip_roberta_refuses_unusable_saved_table` · [full log](full.log) |
| UT-50 | passed | `test_sentiment.py::test_sentiment_effects_recovers_known_effect` · [full log](full.log) |
| UT-51 | passed | `test_sentiment.py::test_sentiment_effects_drops_missing_targets` · [full log](full.log) |
| UT-52 | passed | `test_sentiment.py::test_sentiment_effects_rejects_misaligned_or_vader_only_table` · [full log](full.log) |
| UT-53 | passed | `test_sentiment.py::test_sentiment_gain_known_values` · [full log](full.log) |
| FT-1 | passed | [Pipeline log](pipeline.log) |
| FT-2 | passed | [Pipeline log](pipeline.log) |
| FT-4 | passed, 4.81 s, 10 s budget met | [Fast log](fast.log) |
| FT-5 | passed (11.52 s) | [Full log](full.log) |
| FT-3 | attached for review | [model_comparison.csv](<../model_comparison.csv>), [effects.csv](<../effects.csv>) |
| FT-6 | attached for review | [model_comparison.csv](<../model_comparison.csv>) |
| FT-7 | attached for review | [embedding_clusters.csv](<../embedding_clusters.csv>), [04_report.ipynb](<../../notebooks/04_report.ipynb>) |
