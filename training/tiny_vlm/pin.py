"""The pin: the one PhyllVLM v5 checkpoint (phyllv-3) every number of the Tiny VLM course comes from (ADR 0101).

    python3 -B training/tiny_vlm/pin.py --write   # copy from the source project, convert, write pin/PIN.json
    python3 -B training/tiny_vlm/pin.py --add-encoder-run   # add the encoder run's heads and log (below) to PIN.json
    python3 -B training/tiny_vlm/pin.py           # check: the files match PIN.json (and the source, when present)

The source is the founder's project (TINY_VLM_SRC, default below), read-only. Kept here:
  - pin/weights/ (git-ignored): the source's eye.pt (the vision encoder), phyllv.pt (the projector and the LLM after
    stage 2), the stage-1 projector and m9.pt (the base LLM); and, under the course's names (model.py), tiny_vlm.pt
    (the whole VLM) and llm_base.pt (the base LLM);
  - pin/tokenizer.json: the LLM's tokenizer;
  - pin/records/: the source runs' own reports, logs and test summaries, unchanged;
  - pin/PIN.json: every file's sha256, the parameter counts, and the source's git commit.
The vision encoder's own run folder stayed in the v4 project (TINY_VLM_V4): the v5 project imported only its eye.pt and
three records (tools/import_v4.py). Its pre-training heads (heads.pt, thrown away after pre-training) and its loss log
come from there, only after its eye.pt is proved to be the pinned weights/eye.pt, byte for byte.
The weights are converted by name only (KEY_MAP); no number changes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
PIN = HERE / "pin"
WEIGHTS = PIN / "weights"
SRC = Path(os.environ.get("TINY_VLM_SRC", "Newchar_LAB/phyll_VLM_v5"))
V4 = Path(os.environ.get("TINY_VLM_V4", "Newchar_LAB/phyll_VLM_v4"))
ENCODER_RUN = "runs/eye_m_100k"

# file in the pin <- file in the source project
WEIGHT_FILES = {
    "eye.pt": "runs/eye_m_100k/eye.pt",                       # the vision encoder, pre-trained (eye4m_92464ad1)
    "projector_stage1.pt": "runs/bridge_v4b/projector.pt",    # the projector after stage 1
    "phyllv.pt": "runs/talk_v5a_v4init/phyllv.pt",            # the projector and the LLM after stage 2 (phyllv-3)
    "m9.pt": "upstream/phyll_m9/best_model.pt",               # the base LLM, pre-trained on text only (Build Phyll)
}
COPIED = {
    "tokenizer.json": "upstream/m9_data/tokenizer.json",
    "records/llm/config.json": "upstream/phyll_m9/config.json",
    "records/vision_encoder/eye.json": "runs/eye_m_100k/eye.json",
    "records/vision_encoder/report.json": "runs/eye_m_100k/report.json",
    "records/vision_encoder/exam.json": "runs/eye_m_100k/exam.json",
    "records/stage1/report.json": "runs/bridge_v4b/report.json",
    "records/stage1/log.jsonl": "runs/bridge_v4b/log.jsonl",
    "records/stage2/report.json": "runs/talk_v5a_v4init/report.json",
    "records/stage2/log.jsonl": "runs/talk_v5a_v4init/log.jsonl",
    "records/stage2/decoding.json": "runs/talk_v5a_v4init/decoding.json",
    "records/stage2/decode_policy.json": "runs/talk_v5a_v4init/decode_policy.json",
    "records/stage2/text_regression.json": "runs/talk_v5a_v4init/text_regression.json",
    "records/test/exam_summary_v5_test.json": "runs/talk_v5a_v4init/exam_summary_v5_test.json",
}
# file in the pin <- file in the v4 project's encoder run (the same run as weights/eye.pt; add_encoder_run proves it)
FROM_ENCODER_RUN = {
    "weights/heads.pt": f"{ENCODER_RUN}/heads.pt",                       # the pre-training heads (V8, V9)
    "records/vision_encoder/log.jsonl": f"{ENCODER_RUN}/log.jsonl",      # the losses every 50 steps (V8's curves)
}

# the source's parameter names -> the course's (model.py); applied in order, first match wins
KEY_MAP = [
    (r"^embed\.", "vision_encoder.patch_embedding."),
    (r"^pos$", "vision_encoder.position_embedding"),
    (r"^blocks\.(\d+)\.ln1\.", r"vision_encoder.blocks.\1.norm1."),
    (r"^blocks\.(\d+)\.qkv\.", r"vision_encoder.blocks.\1.attn.qkv."),
    (r"^blocks\.(\d+)\.proj\.", r"vision_encoder.blocks.\1.attn.out."),
    (r"^blocks\.(\d+)\.ln2\.", r"vision_encoder.blocks.\1.norm2."),
    (r"^blocks\.(\d+)\.fc([12])\.", r"vision_encoder.blocks.\1.mlp.fc\2."),
    (r"^norm\.", "vision_encoder.norm."),
]
LLM_MAP = [
    (r"^tok_emb\.", "llm.token_embedding."),
    (r"^pos_emb\.", "llm.position_embedding."),
    (r"^blocks\.(\d+)\.ffn\.up\.", r"llm.blocks.\1.mlp.fc1."),
    (r"^blocks\.(\d+)\.ffn\.down\.", r"llm.blocks.\1.mlp.fc2."),
    (r"^", "llm."),                                           # norm1, attn.qkv, attn.out, norm2, norm, lm_head
]
PROJECTOR_MAP = [
    (r"^boi$", "projector.image_start"),
    (r"^eoi$", "projector.image_end"),
    (r"^", "projector."),                                     # norm, fc1, fc2, scale
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rename(state: dict, rules: list) -> dict:
    out = {}
    for k, v in state.items():
        for pat, rep in rules:
            if re.search(pat, k):
                out[re.sub(pat, rep, k, count=1)] = v
                break
        else:
            raise KeyError(f"no rule for {k}")
    return out


def course_state_dict(weights: Path = WEIGHTS) -> dict:
    """The pinned weights under the course's names: the stage-2 projector and LLM, the pre-trained encoder."""
    eye = torch.load(weights / "eye.pt", map_location="cpu", weights_only=True)
    talk = torch.load(weights / "phyllv.pt", map_location="cpu", weights_only=False)
    assert eye["config"] == {"size_name": "M", "image": 256, "patch": 32, "mlp": 4}, eye["config"]
    return rename(eye["state"], KEY_MAP) | rename(talk["projector"], PROJECTOR_MAP) | rename(talk["lm"], LLM_MAP)


def base_llm_state(weights: Path = WEIGHTS) -> dict:
    """The base LLM (before any image training) under the course's names, for llm.LLM."""
    m9 = torch.load(weights / "m9.pt", map_location="cpu", weights_only=False)["model_state_dict"]
    return {k.removeprefix("llm."): v for k, v in rename(m9, LLM_MAP).items()}


def counts(model) -> dict:
    from training.tiny_vlm.model import parameters
    return {"vision_encoder": parameters(model.vision_encoder), "projector": parameters(model.projector),
            "llm": parameters(model.llm), "total": parameters(model)}


def build():
    """A TinyVLM holding the pinned weights (strict: every parameter filled, none left over)."""
    from training.tiny_vlm.model import TinyVLM
    model = TinyVLM()
    model.load_state_dict(course_state_dict(), strict=True)
    return model.eval()


def write() -> None:
    if subprocess.run(["git", "-C", str(SRC), "status", "--porcelain"], capture_output=True, text=True).stdout.strip():
        sys.exit(f"pin: the source {SRC} has uncommitted changes; pin a committed state")
    head = subprocess.run(["git", "-C", str(SRC), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    for dst, src in WEIGHT_FILES.items():
        shutil.copyfile(SRC / src, WEIGHTS / dst)
    for dst, src in COPIED.items():
        (PIN / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SRC / src, PIN / dst)
    model = build()
    torch.save({"state_dict": model.state_dict(), "pin": "phyllv-3"}, WEIGHTS / "tiny_vlm.pt")
    torch.save({"state_dict": base_llm_state(), "pin": "phyllv-3 (the base LLM m9)"}, WEIGHTS / "llm_base.pt")
    talk = torch.load(WEIGHTS / "phyllv.pt", map_location="cpu", weights_only=False)
    eye = json.loads((PIN / "records/vision_encoder/eye.json").read_text())
    pin = {
        "model": "phyllv-3",
        "what": "PhyllVLM v5, the founder's from-scratch VLM: the vision encoder eye4m_92464ad1, the stage-1 projector "
                "of bridge_v4b, and the projector and LLM after stage 2 (talk_v5a_v4init)",
        "chosen_by": "the founder, 2026-11-05 (T1-F-25): PhyllVLM v5 phyllv-3 is Tiny VLM's specimen",
        "source": {"root": str(SRC), "git_head": head, "runs": sorted({s.split('/')[1] for s in WEIGHT_FILES.values()})},
        "vision_encoder": {"name": eye["name"], "sha256_matches_name": sha256(WEIGHTS / "eye.pt").startswith(eye["name"][-8:])},
        "stage2_info": talk["info"],
        "provenance_note": "the released checkpoint's stage 2 continued from an earlier stage-2 run (on other examples, its checkpoint chosen by another rule) "
                           "(stage2_info.init_talk); the course teaches the clean recipe and takes every number from here",
        "parameters": counts(model),
        "scale": float(talk["projector"]["scale"]),
        "sha256": {p: sha256(PIN / p) for p in sorted(COPIED)} | {f"weights/{p}": sha256(WEIGHTS / p) for p in sorted(WEIGHT_FILES)},
        "tiny_vlm.pt": "weights/tiny_vlm.pt holds the same tensors under the course's names (check() compares them "
                       "tensor by tensor; its file bytes depend on the torch version)",
    }
    (PIN / "PIN.json").write_text(json.dumps(pin, indent=1, sort_keys=True) + "\n")
    print(f"pin: wrote {PIN / 'PIN.json'}: {pin['parameters']}")
    add_encoder_run()


def add_encoder_run() -> None:
    """Copy the encoder run's heads and loss log from the v4 project, once its eye.pt is proved to be the pinned one."""
    pin = json.loads((PIN / "PIN.json").read_text())
    theirs = sha256(V4 / ENCODER_RUN / "eye.pt")
    if theirs != pin["sha256"]["weights/eye.pt"]:
        sys.exit(f"pin: {V4 / ENCODER_RUN}/eye.pt is not the pinned weights/eye.pt; not the same run")
    for dst, src in FROM_ENCODER_RUN.items():
        (PIN / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(V4 / src, PIN / dst)
        pin["sha256"][dst] = sha256(PIN / dst)
    pin["source"]["encoder_run"] = {"root": str(V4), "run": ENCODER_RUN, "eye_pt_sha256": theirs,
                                    "files": sorted(FROM_ENCODER_RUN.values())}
    (PIN / "PIN.json").write_text(json.dumps(pin, indent=1, sort_keys=True) + "\n")
    print(f"pin: added {', '.join(sorted(FROM_ENCODER_RUN))} from {V4 / ENCODER_RUN}")


def check() -> int:
    pin = json.loads((PIN / "PIN.json").read_text())
    bad = 0
    for p, want in pin["sha256"].items():
        f = PIN / p
        if not f.exists():
            print(f"pin: {p} is missing (python3 -B training/tiny_vlm/pin.py --write)"); bad += 1
        elif sha256(f) != want:
            print(f"pin: {p} differs from PIN.json"); bad += 1
    if SRC.exists():
        for dst, src in (WEIGHT_FILES | COPIED).items():
            key = f"weights/{dst}" if dst in WEIGHT_FILES else dst
            if (SRC / src).exists() and sha256(SRC / src) != pin["sha256"][key]:
                print(f"pin: the source's {src} has changed since the pin"); bad += 1
    if V4.exists() and "encoder_run" in pin["source"]:
        for dst, src in FROM_ENCODER_RUN.items():
            if (V4 / src).exists() and sha256(V4 / src) != pin["sha256"][dst]:
                print(f"pin: the encoder run's {src} has changed since the pin"); bad += 1
    if not bad:
        model = build()
        if counts(model) != pin["parameters"]:
            print(f"pin: parameters {counts(model)} != {pin['parameters']}"); bad += 1
        saved = torch.load(WEIGHTS / "tiny_vlm.pt", map_location="cpu", weights_only=True)["state_dict"]
        live = model.state_dict()
        if saved.keys() != live.keys() or any(not torch.equal(saved[k], live[k]) for k in live):
            print("pin: weights/tiny_vlm.pt does not hold the pinned tensors"); bad += 1
        from training.tiny_vlm.llm import LLM
        base = LLM()
        base.load_state_dict(base_llm_state(), strict=True)
        saved = torch.load(WEIGHTS / "llm_base.pt", map_location="cpu", weights_only=True)["state_dict"]
        if saved.keys() != base.state_dict().keys() or any(not torch.equal(saved[k], v) for k, v in base.state_dict().items()):
            print("pin: weights/llm_base.pt does not hold the base LLM's tensors"); bad += 1
    print(f"pin: {'OK' if not bad else f'{bad} problem(s)'} ({pin['model']}, {pin['parameters']['total']:,} parameters)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parent.parent))
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--add-encoder-run", action="store_true")
    a = ap.parse_args()
    if a.write:
        write()
    elif a.add_encoder_run:
        add_encoder_run()
    sys.exit(check())
