#!/usr/bin/env bash
# make_bundle.sh - the rental bundle: one archive in the data area with the code (from the commit HEAD, never the
# working tree), the dataset, the pins, our own model's measure, and run.sh (= rent_run.sh). No keys, no tokens, no
# exam, no weights of ours: it refuses if any file looks like one.
#
#   training/tiny_vla/capstone/make_bundle.sh        -> <area>/bundle/capstone21.tar + .sha256 + BUNDLE.json beside it
#
# Inside the archive (one folder, capstone21/): run.sh, requirements.txt (a comment: run.sh installs), constraints.txt
# (the versions resolved on the kit's machine, without torch, which the rented machine brings), code/ (the course's
# bench and render code, the capstone kit, CODE.json), dataset/tiny_vla_demos/, ours/ours.json + .npz, SHA256SUMS.
set -euo pipefail
export TINY_VLA_EXAM=closed
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(git -C "$HERE" rev-parse --show-toplevel)"
AREA="${CAPSTONE_AREA:-VLA_AREA/capstone}"
DATASET="${CAPSTONE_DATASET:-$AREA/dataset/tiny_vla_demos}"
OURS="${OURS_EVAL:-$AREA/results/eval/ours.json}"
VENV_PY="${PYTHON:-$AREA/venv/bin/python}"
STAGE="$AREA/bundle/capstone21"
TAR="$AREA/bundle/capstone21.tar"
COMMIT="$(git -C "$ROOT" rev-parse HEAD)"
[ -f "$DATASET/meta/info.json" ] || { echo "FAIL: no dataset at $DATASET (make_dataset.py first)"; exit 1; }
[ -f "$AREA/reports/dataset.json" ] || { echo "FAIL: no dataset report at $AREA/reports/dataset.json"; exit 1; }
[ -f "$OURS" ] && [ -f "${OURS%.json}.npz" ] || { echo "FAIL: no measure of our model at $OURS (evaluate.py --model ours)"; exit 1; }
DIRTY="$(git -C "$ROOT" status --porcelain -- training/tiny_vla/capstone | grep -v '^??' || true)"
[ -z "$DIRTY" ] || echo "note: the kit has uncommitted changes; the bundle takes the commit $COMMIT, not them"
rm -rf -- "$STAGE" "$TAR" "$TAR.sha256"
mkdir -p "$STAGE/code" "$STAGE/ours" "$STAGE/dataset"
FILES=$(git -C "$ROOT" ls-tree -r --name-only HEAD -- training/tiny_vla \
  | grep -E '^training/tiny_vla/((bench|render|data|demonstrator|splits|words|heads|expert|model|pointing|flow|exam_run)\.py|sprites\.json|capstone/[a-z_0-9]+\.(py|sh|json|md))$')
git -C "$ROOT" archive --format=tar HEAD $FILES | tar -x -C "$STAGE/code"
cp "$STAGE/code/training/tiny_vla/capstone/rent_run.sh" "$STAGE/run.sh"
printf '# film 21: run.sh installs lerobot at its pin itself (constraints.txt); nothing to install here\n' > "$STAGE/requirements.txt"
uv pip freeze --python "$VENV_PY" | grep -v -E '^(torch|torchvision|lerobot)[ =@]' \
  | sed -E 's/^(torchcodec==[0-9.]+)\+cpu$/\1/' > "$STAGE/constraints.txt"
grep -q '^transformers==' "$STAGE/constraints.txt" || { echo "FAIL: constraints.txt is empty"; exit 1; }
cp -r "$DATASET" "$STAGE/dataset/"
cp "$OURS" "${OURS%.json}.npz" "$STAGE/ours/"
mkdir -p "$STAGE/reports"                                   # the dataset's own report (the record carries it)
cp "$AREA/reports/dataset.json" "$STAGE/reports/"
cat > "$STAGE/code/CODE.json" <<EOF
{"commit": "$COMMIT", "staged": "$(date -u +%Y-%m-%dT%H:%M:%SZ)", "from": "git archive HEAD (make_bundle.sh)"}
EOF
# refuse anything that looks like a key, a token, the exam or our weights
BAD="$(cd "$STAGE" && find . -type f \( -name '.env' -o -name '*token*' -o -name '*.pem' -o -name 'apikeys*' -o -name 'exam.jsonl' \
  -o -name '*.pt' -o -name '*.ckpt' -o -path '*/exam/*' \) | head -5)"
[ -z "$BAD" ] || { echo "FAIL: the bundle would carry: $BAD"; exit 1; }
if grep -r -l -I -E '(hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})' "$STAGE" >/dev/null 2>&1; then
  echo "FAIL: a file in the bundle holds something like a key"; exit 1
fi
( cd "$STAGE" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS )
tar -C "$AREA/bundle" -cf "$TAR" capstone21
SHA="$(sha256sum "$TAR" | cut -d' ' -f1)"
echo "$SHA  capstone21.tar" > "$TAR.sha256"
BYTES="$(stat -c %s "$TAR")"
cat > "$AREA/bundle/BUNDLE.json" <<EOF
{"archive": "$TAR", "sha256": "$SHA", "bytes": $BYTES, "commit": "$COMMIT", "files": $(wc -l < "$STAGE/SHA256SUMS"),
 "dataset_bytes": $(du -sb "$STAGE/dataset" | cut -f1), "made": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
 "run_on_the_rented_machine": "tar -xf capstone21.tar && cd capstone21 && bash run.sh"}
EOF
echo "bundle: $TAR, $BYTES bytes ($(du -h "$TAR" | cut -f1)), sha256 $SHA, $(wc -l < "$STAGE/SHA256SUMS") files, commit ${COMMIT:0:9}"
