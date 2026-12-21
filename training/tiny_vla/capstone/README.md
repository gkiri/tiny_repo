# Film 21's capstone kit: fine-tune a real one

SmolVLA (`lerobot/smolvla_base`, 450 million numbers) adapted to the course's badge bench with the course's own 6,000
demonstrations, and measured on held-out practice starts beside the published model and our own 4.9-million model.
The design that decides every setting: `docs/track1/tiny-vla/CAPSTONE-21-DESIGN.md`; its facts:
`docs/track1/tiny-vla/research/CAPSTONE-21-FACTS.md`; where things stand: `docs/track1/tiny-vla/CAPSTONE-21-STATE.md`;
what was proved on the kit's machine and how: `PROOFS.md` (this folder).

Fine-tuning is five checks and one run, in this order: **pin** the code and the weights, **read the load report**,
**map** our camera, hand and moves into its inputs, **replace the scaling statistics** with ours, **declare which parts
learn** and prove the others did not move; **run**; **reload and measure** on starts it never trained on.

## The files

| file | does | writes (under the area) |
|---|---|---|
| `pins.json` | the pins: lerobot commit, smolvla_base revision and sha256, the backbone's revision and sha256 | |
| `kit.py` | shared: paths, the Hub rules (own cache, no token, offline after fetch), the design's settings as flags, building the published model the trainer's way, reloading a checkpoint, our bench in and its moves out | |
| `fetch.py` | step 0: downloads the published files at their pins and proves what arrived is what was pinned | `reports/pins_check.json` |
| `make_dataset.py` | our demonstrations as a LeRobotDataset v3.0, lossless pictures; reads it all back through the library | `dataset/tiny_vla_demos/`, `reports/dataset.json` |
| `load_report.py` | which numbers really loaded, per-part counts and hashes, open parts = the design's, the mapping, both sets of statistics; `--fb`: one forward and backward at batch 2 with plan 8 | `reports/load_report.json` |
| `finetune.sh` | the library's trainer with exactly the design's settings: `probe` (50 steps), `run STEPS`, `smoke STEPS` (CPU proof) | `runs/<mode>/`, `runs/<mode>.log` |
| `check_checkpoint.py` | a checkpoint reloads from its own files, has the design's settings, and its processors hold our statistics | `results/checkpoints/<step>.json` |
| `who_changed.py` | per part: numbers, open or locked, largest change; a locked part's must be exactly 0 | `results/who_changed/<step>.json` |
| `evaluate.py` | the paired measure: 100 held-out practice starts, jump on and off, any SmolVLA checkpoint, the published model, ours | `results/eval/<label>.json` + `.npz` |
| `record_n21.py` | everything into `content/courses/tiny-vla/recordings/n21.json` + `.npz` (refuses on any inconsistency) | |
| `make_bundle.sh` | the rental bundle: one archive, its sha256 and size | `bundle/capstone21.tar`, `bundle/BUNDLE.json` |
| `rent_run.sh` | the whole rental in order (copied into the bundle as `run.sh`) | `output/` on the rented machine |

The area is `VLA_AREA/capstone` (`CAPSTONE_AREA`); nothing large goes into git.
Every script refuses to run unless `TINY_VLA_EXAM=closed`; the starts are `data.val_layouts("6")` only.

## The environment (its own, outside the repository)

```
A=VLA_AREA/capstone
git clone -q --filter=blob:none --no-checkout https://github.com/huggingface/lerobot.git $A/src/lerobot
git -C $A/src/lerobot checkout -q 97683c4d08f458efd27f6fa67425fddfed0ca6c3
uv venv -q --python /usr/bin/python3.12 $A/venv
uv pip install -q --python $A/venv/bin/python "torch==2.14.1" torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python $A/venv/bin/python "lerobot[smolvla,training] @ $A/src/lerobot" \
    --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
```
Resolved (12-19; the full list is `$A/freeze-local.txt`, and the bundle's `constraints.txt` without torch): Python 3.12.3,
torch 2.14.1+cpu (the rented image's version, CUDA build there), torchvision 0.29.2, torchcodec 0.17.0, lerobot 0.7.2 at
97683c4d, transformers 5.22.2, accelerate 1.16.0, datasets 5.2.0, huggingface-hub 2.8.0, safetensors 0.8.0, numpy 2.5.5,
pyarrow 26.0.1, pillow 13.0.0, draccus 0.11.6, av 15.1.0, num2words 0.5.14, tokenizers 0.23.3.

```
cd tiny-wt/track1-vla
export TINY_VLA_EXAM=closed PY=VLA_AREA/capstone/venv/bin/python K=training/tiny_vla/capstone
```

## The commands, in order, with the last line each prints

1. `nice -n 19 $PY -B $K/fetch.py`
   `pins hold: lerobot 0.7.2 at 97683c4d, smolvla_base 5e8d12a6, backbone 4cde9d20; weights sha256 equal (…/reports/pins_check.json)`
2. `nice -n 19 $PY -B $K/make_dataset.py` (about 30 min write, 10 min read back)
   `dataset read back through the library: 6000 episodes, 135530 frames, every picture equal to the bench's byte for byte, N 8-move windows equal; … MB (…/reports/dataset.json)`
3. `nice -n 19 $PY -B $K/load_report.py --fb` (11 min on the kit's CPU)
   `load report passed: weights 5e8d12a6 loaded (500 tensors equal to the file), open parts as designed, our statistics in the processors, one forward and backward at batch 2 with plan 8 (…)`
4. `nice -n 19 $PY -B $K/evaluate.py --model ours --device cpu --threads 2` (5 min)
   `evaluated ours on 100 held-out practice starts end to end (jump on: 98/100; jump off: 100/100) -> …/results/eval/ours.json`
5. The local proofs (PROOFS.md): `evaluate.py --model published --n 4 --device cpu --dtype float32`,
   `finetune.sh smoke 3` with `PYTHON=$PY DEVICE=cpu WORKERS=1`, then `check_checkpoint.py` and `who_changed.py` on its
   checkpoint, and `record_n21.py --status proof --out <scratch>`.
6. `$K/make_bundle.sh`
   `bundle: …/bundle/capstone21.tar, <bytes> bytes (…), sha256 <sha>, <n> files, commit <commit>`
7. On the rented machine (one 24 GB card), in the unpacked bundle: `bash run.sh` (or the lead's job launcher on the
   unpacked folder, with no token sent). It prints a phase line for each of 0 check … 8 record, a heartbeat every
   60 s, and ends `[rent] done in <s>s; output <size>`. Bring back `output/`; then, here:
   `cp output/n21.json output/n21.npz content/courses/tiny-vla/recordings/` and commit them with the output's SHA256SUMS.

## The traps, and what the kit does about each (FACTS A6)

- **T1 statistics:** the trainer replaces the published SO-100 statistics with the dataset's when it does not resume;
  `check_checkpoint.py` proves every checkpoint's normalizer and unnormalizer hold ours, exactly.
- **T2 camera slots / T3 stale input features:** the published config keeps `camera1..3` (256 px) and a 6-number state
  as its input features (the trainer refreshes only the outputs, which become our 3 moves); with our one camera in
  `camera1` and `empty_cameras=2`, `prepare_images` gives exactly 3 pictures: ours (mask on) and two masked slots
  (the load report records the masks). The loss covers our 3 move numbers (output feature shape 3).
- **T4 resolution:** train and run both feed the 96 x 96 picture; the model enlarges it to 512 x 512 itself.
- **T5 schedule:** `--policy.scheduler_decay_steps=STEPS` (decision 7); the warmup stays the library's 1,000 steps.
- **T6 precision:** the library's default (bfloat16 backbone and expert, float32 small layers); nothing is set.
- **T7 freezing / compile:** the published default (`train_expert_only`), no compile.
- **T8 silent load gaps:** `load_vlm_weights=true` said explicitly, and the load report compares every tensor with the
  file: all 500 loaded and equal, none missing, none unexpected, none random.
- **T9 padded move numbers:** out of the loss; at run time only our 3 are read.
- **T10 the model card's raw frame:** `evaluate.py` always runs the processors first.
- **T11 chunk defaults:** plan 8, carry out 4 (decision 5).
- **T12 data loader crash:** not met on the kit's machine (workers 1 locally; 6 on the rental).
- **Never sent anywhere:** trackio off (it is on by default and syncs to a Space when logged in), nothing pushed,
  no token (own Hub cache; `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`), the Hub offline after `fetch.py`.
