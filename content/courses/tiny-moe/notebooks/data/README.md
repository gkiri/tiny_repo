# Small files for Tiny MoE's notebooks

Written by `make_fixtures.py` (this folder's README too). A notebook reads only these, never a download.

| File | What | Source |
|---|---|---|
| merges.txt | the alphabet's merges | the data build's `merges.txt` (`--build`) |
| val_rows.npz | 10 validation rows | the data build's `val.*.npy` (`--build`) |
| x3_rows.npz | validation rows 0-31 | the data build's `val.*.npy` (`--build`) |
| fixtures.json | the followed show, one raw drawing, held-out doodles, tunes and scenes | the data build, Quick, Draw! |
| x14_rows.npz | training rows 0-255 and validation rows 0-63 | the race's data, as J4 read it (`--x14-rows`) |
| x3_facts.json | a copy, its machine paths named neutrally | `docs/track1/tiny-moe/modules/X3/facts/x3_facts.json` |
| mixtral_parity.json | a byte-for-byte copy | `training/tiny_moe/records/j0_probe_v2/parity.json` |
| race_settings.json | a byte-for-byte copy | `training/tiny_moe/jobs/j2_race/settings.json` |
| x8_facts.json | a copy, its machine paths named neutrally | `docs/track1/tiny-moe/modules/X8/facts/x8.facts.json` |
| x7_facts.json | a byte-for-byte copy | `docs/track1/tiny-moe/modules/X7/facts/x7.facts.json` |
| x13_facts.json | a copy, its machine paths named neutrally | `docs/track1/tiny-moe/modules/X13/facts/x13.facts.json` |
| x13_engine.json | a byte-for-byte copy | `docs/track1/tiny-moe/modules/X13/facts/x13.engine.json` |
| x13_your_show.json | a copy, its machine paths named neutrally | `src/specimen/tiny-moe/lab/yourShow.fixture.json` |
| x13_recorded_shows.json | a byte-for-byte copy | `src/specimen/tiny-moe/lab/yourShow.recorded.json` |
| x14_fire_router.json | a byte-for-byte copy | `src/specimen/tiny-moe/lab/fireRouter.fixture.json` |
| x14_variants.json | a copy, its machine paths named neutrally | `src/specimen/tiny-moe/lab/variants.fixture.json` |
| variants.json | a copy, its machine paths named neutrally | `src/specimen/tiny-moe/lab/variants.fixture.json` |
| x21_settings.json | a byte-for-byte copy | `src/specimen/tiny-moe/lab/settings.fixture.json` |
| mixtral_8x7b_config.json | a byte-for-byte copy | `training/tiny_moe/granite/mixtral-8x7b.config.json` |
| granite_config.json | a byte-for-byte copy | `training/tiny_moe/granite/config.json` |
| x22_granite.json | a byte-for-byte copy | `src/specimen/tiny-moe/lab/granite.fixture.json` |
| x22_run.json | a byte-for-byte copy | `training/tiny_moe/records/j5_granite_v1/results.json` |
| x23_claims.json | a byte-for-byte copy | `training/tiny_moe/records/j5_granite_v1/claims.json` |
| x23_subjects.json | a byte-for-byte copy | `training/tiny_moe/records/j5b_subjects_v1/subjects.json` |
| x23_routes.json | a byte-for-byte copy | `src/specimen/tiny-moe/lab/granite.claims.json` |
| x18_sort_tokens.json | a byte-for-byte copy | `src/specimen/tiny-moe/lab/sortTokens.fixture.json` |
| x19_capacity.json | a byte-for-byte copy | `src/specimen/tiny-moe/lab/capacity.fixture.json` |
| grow.json | a byte-for-byte copy | `src/specimen/tiny-moe/lab/grow.fixture.json` |
| letter_jobs.json | a copy, a renamed record's fingerprint re-pointed | `src/specimen/tiny-moe/lab/letterJobs.fixture.json` |
| letter_routes.json | a copy, its machine paths named neutrally | `src/specimen/tiny-moe/lab/letterJobs.routes.json` |
| letters_seed1.json | a byte-for-byte copy | `training/tiny_moe/records/j2_race_v1/after/j4/troupe-s1/letters.json` |
| letters_seed2.json | a byte-for-byte copy | `training/tiny_moe/records/j2_race_v1/after/j4/troupe-s2/letters.json` |
| letters_seed3.json | a copy, its machine paths named neutrally | `training/tiny_moe/records/j2_race_v1/after/j4/troupe-s3/letters.json` |
| send_home.json | a copy, its machine paths named neutrally | `src/specimen/tiny-moe/lab/sendHome.fixture.json` |
| knockout_seed1.json | a byte-for-byte copy | `training/tiny_moe/records/j2_race_v1/after/j4/troupe-s1/knockout.json` |
| knockout_seed2.json | a byte-for-byte copy | `training/tiny_moe/records/j2_race_v1/after/j4/troupe-s2/knockout.json` |
| knockout_seed3.json | a copy, its machine paths named neutrally | `training/tiny_moe/records/j2_race_v1/after/j4/troupe-s3/knockout.json` |
| race.json | a copy, its machine paths named neutrally | `src/specimen/tiny-moe/lab/race.fixture.json` |
| race_result.json | a byte-for-byte copy | `training/tiny_moe/records/j2_race_v1/after/result/race_result.json` |
| race_troupe-s1.json | a byte-for-byte copy | `training/tiny_moe/records/j2_race_v1/runs/troupe-s1/result.json` |
| race_troupe-s2.json | a byte-for-byte copy | `training/tiny_moe/records/j2_race_v1/runs/troupe-s2/result.json` |
| race_troupe-s3.json | a byte-for-byte copy | `training/tiny_moe/records/j2_race_v1/runs/troupe-s3/result.json` |
| race_dense_awake-s1.json | a byte-for-byte copy | `training/tiny_moe/records/j2_race_v1/runs/dense_awake-s1/result.json` |
| race_dense_awake-s2.json | a byte-for-byte copy | `training/tiny_moe/records/j2_race_v1/runs/dense_awake-s2/result.json` |
| race_dense_awake-s3.json | a byte-for-byte copy | `training/tiny_moe/records/j2_race_v1/runs/dense_awake-s3/result.json` |
| race_dense_stored-s1.json | a byte-for-byte copy | `training/tiny_moe/records/j2_race_v1/runs/dense_stored-s1/result.json` |
| race_dense_stored-s2.json | a byte-for-byte copy | `training/tiny_moe/records/j2_race_v1/runs/dense_stored-s2/result.json` |
| race_dense_stored-s3.json | a byte-for-byte copy | `training/tiny_moe/records/j2_race_v1/runs/dense_stored-s3/result.json` |
| x24_beyond.json | a byte-for-byte copy | `src/specimen/tiny-moe/lab/beyond.fixture.json` |
| toy_runs.json | X5's toy: 80 runs (seeds 1-20, four arms), counts over 520 starts and 100 longer runs, and the two layers that both read 1.00 | `docs/track1/tiny-moe/lane-c/toy-router.json`, `docs/track1/tiny-moe/modules/X5/facts/router-live.facts.json` |
| troupe_tuning.json | Troupe's three tuning runs with alpha 0.08, 0.02, 0.005 | `training/tiny_moe/records/j1_tune_v1/results.json` |
| scene_routes.json | the scene's 70 tokens in the trained Troupe (seed 1): each token's two experts and weights in six layers, its eight router probabilities in layer 1 | `src/specimen/tiny-moe/lab/floorplan.fixture.json`, `src/specimen/tiny-moe/lab/fireRouter.fixture.json` |

Re-run `python3 make_fixtures.py --records` when a source changes (X3's facts from the final model).

Where a source names a folder of the machine it was made on (the course's server, a Kaggle worker), its copy here names it
neutrally (`tiny-lead/...`, a repository path, `kaggle/<notebook>/...`), and a fingerprint (sha256) of a record so renamed
names its copy here, so the notebooks' checks hold on these files. Every other byte is the source's.

Texts from others: `x23_subjects.json` holds the titles of 96 articles from Wikinews (CC BY 4.0) and English Wikipedia
(CC BY-SA 4.0); each article's link, revision, licence and attribution stand in `training/tiny_moe/granite/fresh.jsonl`.
`x23_routes.json` holds the openings of two Wikipedia articles ("United States women's national soccer team" and
"Harmonica", by Wikipedia contributors, CC BY-SA 4.0), each with its link, revision and licence inside the file.
