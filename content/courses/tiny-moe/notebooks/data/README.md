# Small files for Tiny MoE's notebooks

Written by `make_fixtures.py` (this folder's README too). A notebook reads only these, never a download.

| File | What | Source |
|---|---|---|
| merges.txt | the alphabet's merges | the data build's `merges.txt` (`--build`) |
| val_rows.npz | 10 validation rows | the data build's `val.*.npy` (`--build`) |
| x3_rows.npz | validation rows 0-31 | the data build's `val.*.npy` (`--build`) |
| fixtures.json | the followed show, one raw drawing, held-out doodles, tunes and scenes | the data build, Quick, Draw! |
| x14_rows.npz | training rows 0-255 and validation rows 0-63 | the race's data, as J4 read it (`--x14-rows`) |
| first_rows.npz | the 64 training rows of the recorded run's first step | the head of lesson 3.5's quick rows (`--first-rows`) |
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
| x31_design_line.json | a byte-for-byte copy | `src/specimen/tiny-moe/lab/designLine.fixture.json` |
| x31_configs.json | a byte-for-byte copy | `training/tiny_moe/records/x31_configs.json` |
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
| expert.json | the followed token's readings in layer 1 of the trained Troupe (seed 1): the two chosen experts and the third choice, an expert's parameters, how alike the outputs are, and the next token's probability with each other expert, or nothing, in the first place | `src/specimen/tiny-moe/lab/allEight.fixture.json` |
| block.json | one block of Troupe, of the ordinary model and of the wide ordinary model: the parameters of each part, how wide the feed-forward network is in the middle, and the router's two experts for the followed token in layer 1 | `src/specimen/tiny-moe/lab/blockSwap.fixture.json`, `src/specimen/tiny-moe/lab/allEight.fixture.json` |
| gradient.json | one token's own loss sent back through the trained Troupe (seed 1): the loss, layer 1's gradient at the layer's output, at its two experts' outputs and on the router's eight scores | `src/specimen/tiny-moe/lab/gradientPaths.fixture.json` |
| over_training.json | 3.6 (X30): the course's recorded run at its six checkpoints: the loss, what the swap costs (on 64 rows, and on the ten of val_rows.npz), the story's routes, the pairs already final, how alike the outputs are; written by `training/tiny_moe/x30_tables.py`, not by --records | `src/specimen/tiny-moe/lab/expertsOverTraining.fixture.json` and the run's kept checkpoints (not public) |
| loop.json | the recorded run of Troupe (seed 1): its settings, and its loss at its first step | `src/specimen/tiny-moe/lab/loopSteps.fixture.json` |
| forward.json | the token before the guest's word and a letter of the scene's drawing in the trained Troupe (seed 1): their two experts in every layer, their five most probable next tokens, the token that came | `src/specimen/tiny-moe/lab/forwardPass.fixture.json` |

Re-run `python3 make_fixtures.py --records` when a source changes (X3's facts from the final model).

Where a source names a folder of the machine it was made on (the course's server, a Kaggle worker), its copy here names it
neutrally (`tiny-lead/...`, a repository path, `kaggle/<notebook>/...`), and a fingerprint (sha256) of a record so renamed
names its copy here, so the notebooks' checks hold on these files. Every other byte is the source's.

Texts from others: `x23_subjects.json` holds the titles of 96 articles from Wikinews (CC BY 4.0) and English Wikipedia
(CC BY-SA 4.0); each article's link, revision, licence and attribution stand in `training/tiny_moe/granite/fresh.jsonl`.
`x23_routes.json` holds the openings of two Wikipedia articles ("United States women's national soccer team" and
"Harmonica", by Wikipedia contributors, CC BY-SA 4.0), each with its link, revision and licence inside the file.
