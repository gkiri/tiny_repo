# Film 21's capstone kit: the proofs on the kit's machine (CPU), 12-19

The machine: 8 shared cores (AMD EPYC, AVX2, **no bfloat16 arithmetic**: a bfloat16 matrix product runs at 0.5 GFLOPS
against 27 GFLOPS in float32 on 4 threads), 24 GB, no GPU, film renders running beside. Every run under `nice -n 19`,
one model run at a time. The environment: `VLA_AREA/capstone/venv` (README, "The environment").
Each proof: its command (from the worktree root, `export TINY_VLA_EXAM=closed PY=VLA_AREA/capstone/venv/bin/python K=training/tiny_vla/capstone`),
its last line, and what it establishes. The JSON each wrote is under `VLA_AREA/capstone/`.

## 1. Pins (1 min 13 s)

`nice -n 19 $PY -B $K/fetch.py`
> pins hold: lerobot 0.7.2 at 97683c4d, smolvla_base 5e8d12a6, backbone 4cde9d20; weights sha256 equal (VLA_AREA/capstone/reports/pins_check.json)

smolvla_base `model.safetensors` 906,712,520 bytes, sha256 7cd549ac…01eb; the backbone's 2,029,990,624 bytes,
sha256 b9bfd456…b8c3; the installed lerobot's commit and `vla_utils.py` sha256 checked against `pins.json`.

## 2. The dataset, written whole and read back through the library (write 27.6 min, read back 4.8 min)

`nice -n 19 $PY -B $K/make_dataset.py`
> dataset read back through the library: 6000 episodes, 135530 frames, every picture equal to the bench's byte for byte, 168 8-move windows equal; 490 MB (VLA_AREA/capstone/reports/dataset.json)

Before writing, 62 demonstrations were rebuilt from their seeds and the operator's command at every tick equalled the
stored move (the action is the move carried out). Every one of the 135,530 frames was read through `LeRobotDataset`
and compared with a fresh render of the bench (picture byte for byte, hand, move, sentence, indices). 168 windows of the
trainer's own 8-move action window were compared, including episode ends (`action_is_pad`). 240 sentences, training
templates only. Statistics written by the library: hand mean (−0.100, 0.107, −0.018), std (0.469, 0.474, 1.000);
move mean (−0.012, 0.026, −0.018), std (0.750, 0.758, 1.000).

## 3. The load report, with one forward and backward pass at batch 2, plan 8 (11 min)

`nice -n 19 $PY -B $K/load_report.py --fb`
> load report passed: weights 5e8d12a6 loaded (500 tensors equal to the file), open parts as designed, our statistics in the processors, one forward and backward at batch 2 with plan 8 (VLA_AREA/capstone/reports/load_report.json)

The lines before it:
> [load] 450,046,176 numbers, 99,880,992 open (22.2%); tensors: {'loaded, equal': 500}; unexpected 0, shape mismatches 0, random 0
> [load] open parts ['action_in_proj', 'action_out_proj', 'action_time_mlp_in', 'action_time_mlp_out', 'expert', 'state_proj'] == design: True
> [fb] loss 3.9114, grads only on open parts: True, every open part got one: True, plan [2, 8, 3], 365.13 s, 1.39 TFLOP

Also recorded: no warning from the library; 3 pictures into the model, each [2, 3, 512, 512] (ours enlarged from 96, and
two masked slots: masks [[T, T], [F, F], [F, F]]); 64 tokens a picture; an end-of-episode frame's window
`action_is_pad` = 2 False then 6 True; the published statistics (SO-100 moves, 6 numbers, no hand) and ours, and the
processors holding ours.

## 4. A 3-step run with the library's trainer (19 min), its checkpoint reloaded, who changed

`PYTHON=$PY DEVICE=cpu WORKERS=1 nice -n 19 bash $K/finetune.sh smoke 3`
> [finetune] smoke done: 3 log windows, 286.887 s a step at batch 2; checkpoints [3] (VLA_AREA/capstone/runs/smoke/run.json)

The trainer's command is `runs/smoke.cmd` (the same flags as the rental, but batch 2, CPU, 3 steps); its config dump
shows chunk_size 8, n_action_steps 4, empty_cameras 2, load_vlm_weights true, the backbone at its pin,
scheduler_decay_steps = steps, warmup 1,000, push_to_hub false, trackio off. Losses 4.97, 5.05, 1.58 at rates
2e-7 to 4e-7 (warmup). The checkpoint: weights 906,712,552 bytes, optimizer state 412,659,164 bytes.

`nice -n 19 $PY -B $K/check_checkpoint.py VLA_AREA/capstone/runs/smoke/checkpoints/000003/pretrained_model`
> checkpoint 000003 passed: reloaded from its files in 39 s, the design's settings, our statistics in both processors (2 steps, exact) (VLA_AREA/capstone/results/checkpoints/000003.json)

`nice -n 19 $PY -B $K/who_changed.py --after VLA_AREA/capstone/runs/smoke/checkpoints/000003/pretrained_model`
> who changed passed: 6 locked parts (350,165,184 numbers) moved exactly 0: True; 6 open parts all moved: True (VLA_AREA/capstone/results/who_changed/000003.json)

| part | numbers | open | largest change | numbers changed |
|---|---:|---|---:|---:|
| vision encoder | 86,433,024 | locked | 0 | 0 |
| connector | 11,796,480 | locked | 0 | 0 |
| word table | 47,308,800 | locked | 0 | 0 |
| language layers | 157,317,120 | locked | 0 | 0 |
| language final norm | 960 | locked | 0 | 0 |
| lm_head | 47,308,800 | locked | 0 | 0 |
| expert | 98,245,840 | open | 7.15e-7 | 1,687,049 (bfloat16 50,581 of 96,607,440; float32 1,636,468 of 1,638,400) |
| state_proj | 31,680 | open | 6.0e-7 | 3,819 |
| action_in_proj | 23,760 | open | 6.03e-7 | 23,616 |
| action_out_proj | 23,072 | open | 6.03e-7 | 2,160 |
| action_time_mlp_in | 1,037,520 | open | 6.03e-7 | 1,036,806 |
| action_time_mlp_out | 519,120 | open | 6.03e-7 | 518,696 |

## 5. Our own model on the 100 held-out practice starts (5 min)

`nice -n 19 $PY -B $K/evaluate.py --model ours --device cpu --threads 2`
> evaluated ours on 100 held-out practice starts end to end (jump on: 98/100; jump off: 100/100) -> VLA_AREA/capstone/results/eval/ours.json

The same loop as the course's own rollout (`course_loop_equal` true in both modes); the course's check-6 validation
on 200 starts was 198/200. This file goes into the bundle, so the rental does not re-run our model.

## 6. SmolVLA through `evaluate.py`: the published model and the 3-step checkpoint, 4 practice starts (37 + 39 min)

Float32 on this CPU (`--dtype float32`, labelled in the JSON): bfloat16 here would take hours. The rental measures at
the library's precision, on 100 starts, both jump modes.

`nice -n 19 $PY -B $K/evaluate.py --model published --n 4 --jump on --device cpu --dtype float32 --threads 6 --batch 4 --out VLA_AREA/capstone/proof/eval/published.json`
> evaluated published on 4 held-out practice starts end to end (jump on: 0/4) -> VLA_AREA/capstone/proof/eval/published.json

`nice -n 19 $PY -B $K/evaluate.py --model VLA_AREA/capstone/runs/smoke/checkpoints/000003/pretrained_model --label 000003 --n 4 --jump on --device cpu --dtype float32 --threads 6 --batch 4 --out VLA_AREA/capstone/proof/eval/000003.json`
> evaluated 000003 on 4 held-out practice starts end to end (jump on: 0/4) -> VLA_AREA/capstone/proof/eval/000003.json

The published model, never shown this bench: 2 never picked, 2 picked the wrong badge (ticks 9 and 12). The 3-step
checkpoint did the same, as 3 steps at rates under 1e-6 should. Each look plans all 4 starts (8 moves, 10 flow steps),
and 4 of them are carried out: 20 looks in 2,204 s. The runs record tracks [4, 81, 4], moves [4, 80, 3] and plans
[4, 20, 8, 3].

## 7. The record, end to end (`--status proof`, never into content/)

`$PY -B $K/evaluate.py --model ours --n 4 --jump on --device cpu --threads 2 --out VLA_AREA/capstone/proof/eval/ours.json`
> evaluated ours on 4 held-out practice starts end to end (jump on: 4/4) -> VLA_AREA/capstone/proof/eval/ours.json

`$PY -B $K/record_n21.py --status proof --run VLA_AREA/capstone/runs/smoke --probe VLA_AREA/capstone/runs/smoke --results VLA_AREA/capstone/proof --out VLA_AREA/capstone/proof/n21_proof.json`
> record n21 (proof) -> VLA_AREA/capstone/proof/n21_proof.json: published 0/4, 000003 0/4, ours 4/4 (jump_on)

The record's checks all passed: same starts, seed and batch for every model; the evaluated weights' sha256 equals
the checked checkpoint's; statistics ours; locked parts 0. It holds pins, load report, statistics, dataset, chunk,
training curve, who changed, reload, the measures per start, and the npz of every track, move and plan.

## 8. The rental's steps that cannot run here

These were not run here: CUDA, the install from git with `constraints.txt` (dry-run resolved here: 85 packages, only
lerobot from git), the probe's decision (its parser was exercised on the smoke log), the pruning of checkpoints, and
`KEEP_WEIGHTS`.

## 9. After the first rental (12-19): the device audit, re-proved on the CPU

What happened on the first rental (RTX 4090, $0.03, 86 s; log
`rented-server-output/job.log`):
- Phases 0–2 passed: the image kept torch 2.14.1+cu132, the pins held, and the weights' sha256 matched.
- Phase 3 failed. `load_report.py` compared a file tensor (CPU) with the model's (cuda:0).
- This was never exercised on the CPU, where both live on the same device.

The audit's fixes (commit 878bab833) are listed in CAPSTONE-21-STATE.md §8. Fast re-proofs:
- `$PY -B $K/load_report.py --out <scratch>` (58 s, without `--fb`): passed. Its parts, statistics, not-equal, random
  and open lists are identical to the reports/load_report.json above.
- `$PY -B $K/check_checkpoint.py …/runs/smoke/checkpoints/000003/pretrained_model --out <scratch>`: passed. Its held
  statistics are identical to the first proof's.
- `$PY -B $K/record_n21.py --status proof --without-ours …` gave
  > record n21 (proof) -> …/n21_wo.json: published 0/4, 000003 0/4 (jump_on)
- `--status final --without-ours` is refused.
- The rehearsal's wrapper was tested on a mock: a failed step stops with exit 4, the collect trap runs, and the
  kept-checkpoint check holds.
- The rehearsal itself needs the card. It is how the next rental proves the rest before the long run.
