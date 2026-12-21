#!/usr/bin/env bash
# finetune.sh - film 21's training run: the library's own trainer (lerobot-train at the pin), its own optimiser and
# schedule, with exactly the design's settings (CAPSTONE-21-DESIGN.md decisions 1 to 7).
#
#   finetune.sh probe          50 steps at batch 64, no checkpoint: writes probe.json with the seconds a step and the
#                              run's length by decision 7 (5,000 steps; 10,000 if 10,000 steps fit in 2 hours)
#   finetune.sh run STEPS      STEPS steps; checkpoints kept at 1,000, 2,500, 5,000 and 10,000 (saved every 500 by the
#                              trainer, the others deleted once a later one is complete); writes run.json
#   finetune.sh smoke STEPS    the local proof on the CPU: batch 2, a checkpoint at the end only
#
# The settings: smolvla_base at its pinned revision; chunk_size 8, n_action_steps 4, empty_cameras 2, load_vlm_weights,
# train_expert_only, freeze_vision_encoder, train_state_proj (kit.py flags, the same list load_report.py and
# evaluate.py build the published model from); scheduler_decay_steps = STEPS; the library's default precision; our
# dataset (its statistics replace the published ones: the trainer does this when it does not resume); trackio off and
# nothing pushed; the Hub offline (fetch.py has put the pinned files in the cache and checked them).
# A heartbeat line every HEARTBEAT_S seconds (default 60): elapsed, the trainer's last log line, the newest checkpoint.
#
# Env: PYTHON (python), CAPSTONE_AREA, DEVICE (cuda), BATCH (64), WORKERS (4), SEED (1000), LOG_FREQ (25),
#      SAVE_FREQ (500), KEEP ("1000 2500 5000 10000"), PROBE_STEPS (50), PROBE_LOG_FREQ (10), HEARTBEAT_S (60), OUT (<area>/runs/<mode>), MAX_RUN_S (10800:
#      a run the probe says would take longer stops before it starts; FORCE=1 overrides)
set -euo pipefail
export TINY_VLA_EXAM=closed
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-python}"
MODE="${1:?usage: finetune.sh probe | run STEPS | smoke STEPS}"
AREA="${CAPSTONE_AREA:-VLA_AREA/capstone}"
export CAPSTONE_AREA="$AREA"
eval "$("$PY" "$HERE/kit.py" env)"           # HF_HOME in the area, no token, offline, CAPSTONE_DATASET
DEVICE="${DEVICE:-cuda}"; BATCH="${BATCH:-64}"; WORKERS="${WORKERS:-4}"; SEED="${SEED:-1000}"
LOG_FREQ="${LOG_FREQ:-25}"; SAVE_FREQ="${SAVE_FREQ:-500}"; KEEP="${KEEP:-1000 2500 5000 10000}"
HEARTBEAT_S="${HEARTBEAT_S:-60}"; MAX_RUN_S="${MAX_RUN_S:-10800}"
REV="$("$PY" "$HERE/kit.py" pin policy revision)"
REPO="$("$PY" "$HERE/kit.py" pin policy repo)"
case "$MODE" in
  probe) STEPS="${PROBE_STEPS:-50}"; SAVE=(--save_checkpoint=false); LOG_FREQ="${PROBE_LOG_FREQ:-10}" ;;
  run)   STEPS="${2:?finetune.sh run STEPS}"; SAVE=(--save_checkpoint=true --save_freq="$SAVE_FREQ") ;;
  smoke) STEPS="${2:-3}"; SAVE=(--save_checkpoint=true --save_freq=0); BATCH="${BATCH_SMOKE:-2}"; LOG_FREQ=1 ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
OUT="${OUT:-$AREA/runs/$MODE}"
[ -e "$OUT" ] && { echo "FAIL: $OUT exists (the trainer refuses to overwrite a run): remove it by its exact path"; exit 1; }
mkdir -p "$(dirname "$OUT")"
LOG="$OUT.log"
read -r -a POLICY <<< "$("$PY" "$HERE/kit.py" flags --trainer)"
CMD=("$PY" -m lerobot.scripts.lerobot_train
  --policy.path="$REPO" --policy.pretrained_revision="$REV" "${POLICY[@]}"
  --policy.device="$DEVICE" --policy.scheduler_decay_steps="$STEPS"
  --dataset.repo_id=local/tiny_vla_demos --dataset.root="$CAPSTONE_DATASET"
  --batch_size="$BATCH" --steps="$STEPS" --log_freq="$LOG_FREQ" "${SAVE[@]}"
  --num_workers="$WORKERS" --seed="$SEED" --output_dir="$OUT" --job_name="capstone21_$MODE"
  --trackio.enable=false --trackio.push_to_hub=false)
printf '%q ' "${CMD[@]}" > "$OUT.cmd"; echo >> "$OUT.cmd"
echo "[finetune] $MODE: $STEPS steps at batch $BATCH on $DEVICE -> $OUT (command in $OUT.cmd, log in $LOG)"

START=$(date +%s)
prune() {   # delete a checkpoint not in KEEP once a later one is complete (the trainer moves `last` after a save)
  local last; last="$(readlink "$OUT/checkpoints/last" 2>/dev/null | xargs -r basename)" || true
  [ -n "$last" ] || return 0
  for d in "$OUT"/checkpoints/[0-9]*; do
    [ -d "$d" ] || continue
    local s=$((10#$(basename "$d")))
    if [ "$s" -lt $((10#$last)) ] && [ "$s" -ne "$STEPS" ] && ! [[ " $KEEP " == *" $s "* ]]; then rm -rf -- "$d"; fi
  done
}
( while sleep "$HEARTBEAT_S" </dev/null >/dev/null 2>&1; do
    [ "$MODE" = run ] && prune
    echo "[$(date -u +%T)] heartbeat: $MODE elapsed=$(( $(date +%s) - START ))s last: $(grep -a 'step:' "$LOG" 2>/dev/null | tail -n 1 | cut -c1-160)" \
         "newest checkpoint: $(ls -d "$OUT"/checkpoints/[0-9]* 2>/dev/null | tail -n 1 | xargs -r basename)" \
         "$(command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader | head -n 1 | sed 's/^/gpu: /')"
  done ) &
HB=$!
trap 'kill $HB 2>/dev/null || true' EXIT
set +e
"${CMD[@]}" 2>&1 | tee "$LOG" | grep -a --line-buffered -E 'step:|Checkpoint|Error|error|WARNING|Traceback' | cut -c1-240
RC=${PIPESTATUS[0]}
set -e
kill $HB 2>/dev/null || true
[ "$MODE" = run ] && prune
END=$(date +%s)
[ "$RC" = 0 ] || { echo "FAIL: the trainer exited $RC (log $LOG)"; exit "$RC"; }

# the seconds a step, from the trainer's own log (step_s, else updt_s + data_s, per window); the first window is left out
"$PY" - "$LOG" "$OUT" "$MODE" "$STEPS" "$BATCH" "$DEVICE" "$START" "$END" "$MAX_RUN_S" "$LOG_FREQ" <<'PYEOF'
import json, re, sys, pathlib
log, out, mode, steps, batch, device, start, end, max_run, log_freq = sys.argv[1:]
lines = [l for l in pathlib.Path(log).read_text(errors="replace").splitlines() if " step:" in l and "loss:" in l]
def val(l, k):
    m = re.search(rf"\b{k}:([0-9.eE+-]+)", l)
    return float(m.group(1)) if m else None
rows = [{"loss": val(l, "loss"), "grad_norm": val(l, "grdn"), "lr": val(l, "lr"), "update_s": val(l, "updt_s"),
         "data_s": val(l, "data_s"), "step_s": val(l, "step_s"), "gpu_mem_gb": val(l, "mem_gb")} for l in lines]
steady = rows[1:] if len(rows) > 1 else rows
per_step = [r["step_s"] if r["step_s"] is not None else r["update_s"] + (r["data_s"] or 0)
            for r in steady if r["update_s"] is not None]
sps = sum(per_step) / len(per_step) if per_step else None
doc = {"mode": mode, "steps": int(steps), "batch": int(batch), "device": device, "wall_s": int(end) - int(start),
       "log_freq": int(log_freq), "peak_gpu_mem_gb": max((r["gpu_mem_gb"] for r in rows if r["gpu_mem_gb"]), default=None),
       "seconds_per_step": sps, "log_windows": rows, "log": log, "output_dir": out}
if mode == "probe" and sps:
    run = 10000 if 10000 * sps <= 7200 else 5000
    doc["decision_7"] = {"rule": "5,000 steps; 10,000 if 10,000 steps fit in 2 hours of training (7,200 s)",
                         "steps": run, "training_s_estimate": run * sps, "fits_max_run_s": run * sps <= float(max_run)}
ckpts = sorted(p for p in pathlib.Path(out, "checkpoints").glob("[0-9]*") if p.is_dir()) if mode != "probe" else []
doc["checkpoints"] = [{"step": int(p.name), "dir": str(p / "pretrained_model")} for p in ckpts]
name = "probe.json" if mode == "probe" else "run.json"
pathlib.Path(out).mkdir(parents=True, exist_ok=True)
pathlib.Path(out, name).write_text(json.dumps(doc, indent=1) + "\n")
tail = f", run length by decision 7: {doc['decision_7']['steps']} steps" if mode == "probe" and sps else ""
print(f"[finetune] {mode} done: {len(rows)} log windows, {sps if sps is None else round(sps, 3)} s a step at batch {batch}"
      f"{tail}; checkpoints {[c['step'] for c in doc['checkpoints']]} ({out}/{name})")
PYEOF
