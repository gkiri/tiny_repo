#!/usr/bin/env bash
# rent_run.sh - film 21's whole rental, in order, on one 24 GB card (CAPSTONE-21-DESIGN.md §4). make_bundle.sh copies it
# into the bundle as run.sh; on the rented machine, from the unpacked bundle's folder, the lead runs only:
#
#     bash run.sh            (or the lead's job launcher, which runs ./run.sh in this folder and pulls ./output back)
#
# Phases (each prints a line; a heartbeat line every 60 s besides):
#   0 check     every bundle file against SHA256SUMS; CUDA present; the exam closed; no token in the environment
#   1 install   lerobot at the pinned commit with the versions resolved on the kit's machine (constraints.txt); the
#               machine's own CUDA torch is kept (the install refuses to replace it)
#   2 fetch     the published files at their pins, checked (fetch.py); from here the Hub is offline
#   2r rehearsal  every later phase in miniature on the card, in its own folder (about 8-10 min on a 4090): the load
#               report with --fb, the published model on 2 starts, a 3-step probe at the real batch, a 6-step run
#               keeping 3 and 6 (saving every step, so the pruning runs), check / who changed / 2 starts for each, a
#               proof record. The first failure stops the job with exit 4; then the folder is removed (REHEARSAL=0 skips)
#   3 load      the load report and one forward and backward pass at batch 2 with plan 8, on the card (load_report.py)
#   4 published SmolVLA as published, with our mapping, on the 100 held-out practice starts (evaluate.py)
#   5 probe     50 steps at batch 64 (always run): its seconds a step set the run's length unless STEPS is given (decision 7: 5,000; 10,000 if it fits in
#               2 hours); a run the probe says would pass MAX_RUN_S (3 h) stops here (FORCE=1 overrides)
#   6 run       the run, checkpoints kept at 1,000, 2,500, 5,000 (and 10,000)
#   7 measure   every kept checkpoint: reloaded and its statistics checked (check_checkpoint.py), who changed
#               (who_changed.py), the same 100 starts (evaluate.py)
#   8 record    n21.json + n21.npz (record_n21.py --status final), then SHA256SUMS of output/
# Everything to bring back is in ./output (small: JSON, logs, the record). The weights stay on the machine unless
# KEEP_WEIGHTS=1 (then the last checkpoint's pretrained_model, about the size of the published file, is copied too).
#
# Env: PYTHON (python), BATCH (64), WORKERS (6), MAX_RUN_S (10800), FORCE (0), STEPS (unset: the probe decides),
#      KEEP_WEIGHTS (0), SKIP_INSTALL (0), REHEARSAL (1: phase 2r runs; 0 skips it)
set -euo pipefail
export TINY_VLA_EXAM=closed
JOB="$(cd "$(dirname "$0")" && pwd)"
cd "$JOB"
PY="${PYTHON:-python}"
export CAPSTONE_AREA="$JOB/area" CAPSTONE_DATASET="$JOB/dataset/tiny_vla_demos" PYTHONUNBUFFERED=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_TOKEN_PATH
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
KIT="$JOB/code/training/tiny_vla/capstone"
OUT="$JOB/output"
mkdir -p "$OUT" "$CAPSTONE_AREA"
START=$(date +%s)
phase() { echo "$1" > "$OUT/phase.txt"; echo "[$(date -u +%T)] phase: $1 (elapsed $(( $(date +%s) - START ))s)"; }
( while sleep 60 </dev/null >/dev/null 2>&1; do
    echo "[$(date -u +%T)] heartbeat: phase=$(cat "$OUT/phase.txt" 2>/dev/null) elapsed=$(( $(date +%s) - START ))s"
  done ) &
HB=$!
collect() {
  kill "$HB" 2>/dev/null || true
  mkdir -p "$OUT/area"
  ( cd "$CAPSTONE_AREA" && find reports results runs -maxdepth 4 \( -name '*.json' -o -name '*.npz' -o -name '*.log' -o -name '*.cmd' \) \
      ! -path 'runs/*/checkpoints/*' 2>/dev/null | while read -r f; do mkdir -p "$OUT/area/$(dirname "$f")"; cp "$f" "$OUT/area/$f"; done ) || true
  for c in "$CAPSTONE_AREA"/runs/run/checkpoints/[0-9]*/pretrained_model; do   # the configs and processors, not weights
    [ -d "$c" ] || continue
    s="$(basename "$(dirname "$c")")"; mkdir -p "$OUT/area/checkpoints/$s"
    cp "$c"/*.json "$OUT/area/checkpoints/$s/" 2>/dev/null || true
    cp "$c"/policy_*processor*.safetensors "$OUT/area/checkpoints/$s/" 2>/dev/null || true
    sha256sum "$c/model.safetensors" > "$OUT/area/checkpoints/$s/model.safetensors.sha256" || true
  done
  ( cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS ) || true
  echo "[rent] done in $(( $(date +%s) - START ))s; output $(du -sh "$OUT" | cut -f1)"
}
trap collect EXIT

phase "0 check"
sha256sum -c --quiet SHA256SUMS || { echo "FAIL: the bundle does not match its SHA256SUMS"; exit 1; }
"$PY" -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('[rent] torch', torch.__version__, torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), 'GiB')"
TORCH_BEFORE="$("$PY" -c 'import torch; print(torch.__version__)')"
nvidia-smi > "$OUT/nvidia-smi.txt" 2>&1 || true

mkdir -p "$CAPSTONE_AREA/reports"
cp reports/dataset.json "$CAPSTONE_AREA/reports/"            # the dataset's report, written where the dataset was made

phase "1 install"
COMMIT="$(python3 -c "import json; print(json.load(open('$KIT/pins.json'))['lerobot']['commit'])")"
if [ "${SKIP_INSTALL:-0}" != 1 ]; then
  if command -v uv >/dev/null; then INSTALL=(uv pip install --python "$(command -v "$PY")"); else INSTALL=("$PY" -m pip install -q); fi
  "${INSTALL[@]}" -c constraints.txt "lerobot[smolvla,training] @ git+https://github.com/huggingface/lerobot@$COMMIT" 2>&1 | tail -n 3
fi
TORCH_AFTER="$("$PY" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__)')"
[ "$TORCH_BEFORE" = "$TORCH_AFTER" ] || { echo "FAIL: the install replaced torch ($TORCH_BEFORE -> $TORCH_AFTER)"; exit 1; }
"$PY" -m pip freeze > "$OUT/pip-freeze.txt" 2>/dev/null || true

phase "2 fetch"
"$PY" -B "$KIT/fetch.py"

if [ "${REHEARSAL:-1}" = 1 ]; then
  # The rehearsal: every script and every flag of the real phases, on the card, in a few minutes, in its own area
  # (nothing of it reaches the record). The first failure stops the job (exit 4) before anything long starts.
  phase "2r rehearsal"
  RA="$JOB/rehearsal"
  rm -rf -- "$RA"; mkdir -p "$RA/reports"
  ln -s "$CAPSTONE_AREA/hf" "$RA/hf"                          # the pinned files fetch.py checked, not a second copy
  cp "$CAPSTONE_AREA/reports/pins_check.json" "$CAPSTONE_AREA/reports/dataset.json" "$RA/reports/"
  r() { echo "[rehearsal] $*"; env CAPSTONE_AREA="$RA" "$@" || { echo "STOP (rehearsal, exit 4): failed: $*"; exit 4; }; }
  r "$PY" -B "$KIT/load_report.py" --fb --device cuda
  r "$PY" -B "$KIT/evaluate.py" --model published --n 2 --jump on --device cuda
  r env PYTHON="$PY" DEVICE=cuda BATCH="${BATCH:-64}" WORKERS="${WORKERS:-6}" PROBE_STEPS=3 PROBE_LOG_FREQ=1 \
      bash "$KIT/finetune.sh" probe
  r env PYTHON="$PY" DEVICE=cuda BATCH="${BATCH:-64}" WORKERS="${WORKERS:-6}" LOG_FREQ=1 SAVE_FREQ=1 KEEP="3 6" \
      bash "$KIT/finetune.sh" run 6
  kept="$(cd "$RA/runs/run/checkpoints" && ls -d [0-9]* | tr '\n' ' ')"
  [ "$kept" = "000003 000006 " ] || { echo "STOP (rehearsal, exit 4): kept checkpoints '$kept', expected 000003 000006"; exit 4; }
  for c in "$RA"/runs/run/checkpoints/[0-9]*/pretrained_model; do
    s="$(basename "$(dirname "$c")")"
    r "$PY" -B "$KIT/check_checkpoint.py" "$c" --device cuda
    r "$PY" -B "$KIT/who_changed.py" --after "$c"
    r "$PY" -B "$KIT/evaluate.py" --model "$c" --label "$s" --n 2 --jump on --device cuda
  done
  r "$PY" -B "$KIT/record_n21.py" --status proof --without-ours --gpu rehearsal --out "$RA/n21_rehearsal.json"
  mkdir -p "$OUT/rehearsal"                                   # its logs and JSON come back; its weights do not
  ( cd "$RA" && find . -maxdepth 4 \( -name '*.json' -o -name '*.log' -o -name '*.cmd' \) ! -path './runs/*/checkpoints/*' \
      ! -path './hf/*' | while read -r f; do mkdir -p "$OUT/rehearsal/$(dirname "$f")"; cp "$f" "$OUT/rehearsal/$f"; done )
  rm -rf -- "$RA"
  echo "[rent] rehearsal passed in $(( $(date +%s) - START ))s since the start"
fi

phase "3 load"
"$PY" -B "$KIT/load_report.py" --fb --device cuda

phase "4 published"
"$PY" -B "$KIT/evaluate.py" --model published --device cuda
mkdir -p "$CAPSTONE_AREA/results/eval"
cp "$JOB/ours/ours.json" "$JOB/ours/ours.npz" "$CAPSTONE_AREA/results/eval/"   # our model, measured on the kit's machine

phase "5 probe"                       # always: the record needs it; STEPS set by the lead overrides its decision
PYTHON="$PY" DEVICE=cuda BATCH="${BATCH:-64}" WORKERS="${WORKERS:-6}" bash "$KIT/finetune.sh" probe
if [ -z "${STEPS:-}" ]; then
  STEPS="$("$PY" -c "import json; print(json.load(open('$CAPSTONE_AREA/runs/probe/probe.json'))['decision_7']['steps'])")"
  FITS="$("$PY" -c "import json; print(json.load(open('$CAPSTONE_AREA/runs/probe/probe.json'))['decision_7']['fits_max_run_s'])")"
  if [ "$FITS" != True ] && [ "${FORCE:-0}" != 1 ]; then
    echo "STOP: the probe says $STEPS steps would take longer than MAX_RUN_S; ask the lead (FORCE=1 runs anyway)"; exit 3
  fi
fi

phase "6 run ($STEPS steps)"
PYTHON="$PY" DEVICE=cuda BATCH="${BATCH:-64}" WORKERS="${WORKERS:-6}" bash "$KIT/finetune.sh" run "$STEPS"

phase "7 measure"
for c in "$CAPSTONE_AREA"/runs/run/checkpoints/[0-9]*/pretrained_model; do
  s="$(basename "$(dirname "$c")")"
  echo "[rent] checkpoint $s"
  "$PY" -B "$KIT/check_checkpoint.py" "$c" --device cuda
  "$PY" -B "$KIT/who_changed.py" --after "$c"
  "$PY" -B "$KIT/evaluate.py" --model "$c" --label "$s" --device cuda
done

phase "8 record"
"$PY" -B "$KIT/record_n21.py" --status final --gpu "$("$PY" -c 'import torch; print(torch.cuda.get_device_name(0))')"
cp "$JOB/code/content/courses/tiny-vla/recordings/n21.json" "$JOB/code/content/courses/tiny-vla/recordings/n21.npz" "$OUT/"
if [ "${KEEP_WEIGHTS:-0}" = 1 ]; then
  last="$(ls -d "$CAPSTONE_AREA"/runs/run/checkpoints/[0-9]* | tail -n 1)"
  cp -r "$last/pretrained_model" "$OUT/last_pretrained_model"
fi
phase "done"
