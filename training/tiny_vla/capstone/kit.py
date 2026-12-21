"""kit.py - what every script of film 21's capstone kit shares: the pins, the paths, the design's settings, and the
mapping of our bench into SmolVLA and of its moves back out (CAPSTONE-21-DESIGN.md, decisions 1 to 9).

Import it before lerobot, transformers or huggingface_hub: it points the Hub cache at the kit's own folder in the data
area and makes sure no token is ever sent (the published files are public; nothing of ours goes to the Hub).

    CAPSTONE_AREA   the data area (default VLA_AREA/capstone; the rented machine sets its own)
    TINY_VLA_EXAM   must be "closed": the exam is spent, and nothing here may read it

`python kit.py flags [--trainer]` prints the policy settings as command-line flags: finetune.sh passes exactly these to
the library's trainer, and load_report.py and evaluate.py build the published model from the same list.
`python kit.py env` prints the same Hub rules as shell lines for the trainer's own process; `python kit.py pin policy
revision` prints one pin.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]                      # the worktree root (or the bundle's code/ folder)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if os.environ.get("TINY_VLA_EXAM") != "closed":
    raise SystemExit("the capstone kit runs only with TINY_VLA_EXAM=closed (the exam is spent and stays shut)")

AREA = Path(os.environ.get("CAPSTONE_AREA", "VLA_AREA/capstone"))
# The Hub: our own cache, no token from anywhere (a stored token or an inherited variable would be sent otherwise).
os.environ["HF_HOME"] = str(AREA / "hf")
os.environ["HF_LEROBOT_HOME"] = str(AREA / "lerobot_home")
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
# Offline unless fetching: after fetch.py has checked the pins, every file comes from the cache, never the Hub's latest.
if os.environ.get("CAPSTONE_FETCH") != "1":
    os.environ["HF_HUB_OFFLINE"] = "1"
for _k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH"):
    os.environ.pop(_k, None)

PINS = json.loads((HERE / "pins.json").read_text())

# --- the dataset (decision 2) -------------------------------------------------------------------------------------------
DATASET_REPO = "local/tiny_vla_demos"       # a local name only: the dataset is never pushed
DATASET = Path(os.environ.get("CAPSTONE_DATASET", str(AREA / "dataset" / "tiny_vla_demos")))
FPS = 10
CAMERA, STATE, ACTION = "observation.images.camera1", "observation.state", "action"
FEATURES = {
    CAMERA: {"dtype": "image", "shape": (96, 96, 3), "names": ["height", "width", "channels"]},
    STATE: {"dtype": "float32", "shape": (3,), "names": ["x", "y", "magnet"]},
    ACTION: {"dtype": "float32", "shape": (3,), "names": ["dx", "dy", "magnet"]},
}

# --- the policy settings (decisions 3, 5, 6) ----------------------------------------------------------------------------
DESIGN = {
    "chunk_size": 8,                 # plan 8
    "n_action_steps": 4,             # carry out 4
    "empty_cameras": 2,              # slots 2 and 3 masked, so slot 1 stays slot 1
    "load_vlm_weights": True,        # said explicitly (T8)
    "train_expert_only": True,       # the published default of who learns
    "freeze_vision_encoder": True,
    "train_state_proj": True,
}
VLM_PINNED = f"{PINS['vlm']['repo']}@{PINS['vlm']['revision']}"
# Parts that learn under decision 6 (the names are kit.part_of's).
OPEN_PARTS = ("expert", "state_proj", "action_in_proj", "action_out_proj", "action_time_mlp_in", "action_time_mlp_out")


def policy_flags(trainer=False, device=None):
    """The settings as draccus flags; with trainer=True prefixed --policy. for lerobot-train."""
    flags = [f"--{k}={str(v).lower() if isinstance(v, bool) else v}" for k, v in DESIGN.items()]
    flags += [f"--vlm_model_name={VLM_PINNED}", "--push_to_hub=false"]
    if device:
        flags.append(f"--device={device}")
    return [f"--policy.{f[2:]}" for f in flags] if trainer else flags


def check_config(cfg, where):
    """Refuse a policy config that is not the design's (a checkpoint, or the published model with our mapping)."""
    bad = {k: getattr(cfg, k) for k, v in DESIGN.items() if getattr(cfg, k) != v}
    out = getattr(cfg, "output_features", {}) or {}
    if ACTION not in out or tuple(out[ACTION].shape) != (3,):
        bad["output_features"] = {k: tuple(v.shape) for k, v in out.items()}
    if bad:
        raise SystemExit(f"{where}: settings differ from CAPSTONE-21-DESIGN.md: {bad}")


# --- parts of the model (decision 6's proof) ----------------------------------------------------------------------------
PART_RULES = (
    ("model.vlm_with_expert.vlm.model.vision_model.", "vision encoder"),
    ("model.vlm_with_expert.vlm.model.connector.", "connector"),
    ("model.vlm_with_expert.vlm.model.text_model.embed_tokens.", "word table"),
    ("model.vlm_with_expert.vlm.model.text_model.layers.", "language layers"),
    ("model.vlm_with_expert.vlm.model.text_model.norm.", "language final norm"),
    ("model.vlm_with_expert.vlm.lm_head.", "lm_head"),
    ("model.vlm_with_expert.lm_expert.", "expert"),
    ("model.state_proj.", "state_proj"),
    ("model.action_in_proj.", "action_in_proj"),
    ("model.action_out_proj.", "action_out_proj"),
    ("model.action_time_mlp_in.", "action_time_mlp_in"),
    ("model.action_time_mlp_out.", "action_time_mlp_out"),
)


def part_of(name):
    for prefix, part in PART_RULES:
        if name.startswith(prefix):
            return part
    return "other"


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def tensor_digest(tensors):
    """sha256 over (name, dtype, shape, bytes) of tensors in name order: one fingerprint per part."""
    import torch
    h = hashlib.sha256()
    for name in sorted(tensors):
        t = tensors[name].detach().cpu().contiguous()
        h.update(f"{name}:{t.dtype}:{tuple(t.shape)};".encode())
        h.update(t.view(torch.uint8).numpy().tobytes() if t.dtype == torch.bfloat16 else t.numpy().tobytes())
    return h.hexdigest()


# --- the Hub files, at their pins ---------------------------------------------------------------------------------------
def snapshot(which, offline=True):
    """The local folder of pins[which] ("policy" or "vlm") at its pinned revision."""
    from huggingface_hub import snapshot_download
    pin = PINS[which]
    patterns = pin.get("allow_patterns") or pin.get("files")
    return Path(snapshot_download(pin["repo"], revision=pin["revision"], allow_patterns=patterns,
                                  local_files_only=offline, token=False))


# --- building SmolVLA the way the library's trainer does ----------------------------------------------------------------
def dataset_meta():
    from lerobot.datasets import LeRobotDatasetMetadata
    return LeRobotDatasetMetadata(DATASET_REPO, root=DATASET)


def published_config(device):
    """smolvla_base's config at its pin with the design's settings, parsed as lerobot-train parses --policy.path."""
    from lerobot.configs.policies import PreTrainedConfig
    import lerobot.policies.smolvla.configuration_smolvla  # noqa: F401  (registers the "smolvla" type)
    cfg = PreTrainedConfig.from_pretrained(PINS["policy"]["repo"], revision=PINS["policy"]["revision"],
                                           cli_overrides=policy_flags(device=device))
    return cfg


def processor_overrides(policy, stats, device):
    """The overrides lerobot-train passes when it loads the published processors (lerobot_train.py, not resuming)."""
    return (
        {"device_processor": {"device": device},
         "normalizer_processor": {"features": {**policy.config.input_features, **policy.config.output_features},
                                  "norm_map": policy.config.normalization_mapping, "stats": stats},
         "rename_observations_processor": {"rename_map": {}}},
        {"unnormalizer_processor": {"features": policy.config.output_features,
                                    "norm_map": policy.config.normalization_mapping, "stats": stats}},
    )


def load_published(device="cpu"):
    """(policy, preprocess, postprocess, meta): smolvla_base at its pin, mapped to our bench with our statistics,
    exactly as the trainer builds it at step 0 (make_policy with our dataset's metadata, then the published
    processors with our statistics in the normalizer and unnormalizer)."""
    from lerobot.policies import make_policy, make_pre_post_processors
    meta = dataset_meta()
    cfg = published_config(device)
    policy = make_policy(cfg=cfg, ds_meta=meta)
    pre_o, post_o = processor_overrides(policy, meta.stats, device)
    pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=cfg.pretrained_path,
                                         pretrained_revision=cfg.pretrained_revision, dataset_stats=meta.stats,
                                         preprocessor_overrides=pre_o, postprocessor_overrides=post_o)
    check_config(policy.config, "the published model with our mapping")
    return policy, pre, post, meta


def load_checkpoint(path, device="cpu"):
    """(policy, preprocess, postprocess): a saved checkpoint (…/checkpoints/<step>/pretrained_model), reloaded from
    its own files: its weights, its config and its saved processors (our statistics inside)."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    path = Path(path)
    cfg = PreTrainedConfig.from_pretrained(path, cli_overrides=[f"--device={device}"])
    policy = SmolVLAPolicy.from_pretrained(path, config=cfg)
    pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=path,
                                         preprocessor_overrides={"device_processor": {"device": device}})
    check_config(policy.config, str(path))
    return policy, pre, post


# --- our bench in, its moves out (decisions 3 and 9) --------------------------------------------------------------------
def model_inputs(image, state, sentences):
    """A batch as the trainer's data loader gives it: the 96 x 96 picture as float [n, 3, 96, 96] in [0, 1] (the PNG's
    bytes / 255), the hand's 3 numbers, the order's sentence. The model enlarges the picture to 512 x 512 itself."""
    import torch
    image = torch.as_tensor(image)
    return {CAMERA: image.permute(0, 3, 1, 2).float() / 255.0,
            STATE: torch.as_tensor(state).float(),
            "task": list(sentences)}


def to_commands(actions):
    """The model's moves in the course's scale -> the bench's integers: x4, round half away from zero, clamp to -4..4;
    magnet on above 0 (the course's own rule, heads.unit_to_commands)."""
    from training.tiny_vla.heads import unit_to_commands
    return unit_to_commands(actions)


def plain(v):
    """A flat list of numbers from a tensor on any device, or an array: always read on the CPU."""
    import numpy as np
    import torch
    if isinstance(v, torch.Tensor):
        return v.detach().cpu().to(torch.float64).reshape(-1).tolist()
    return np.asarray(v, dtype=np.float64).reshape(-1).tolist()


def held_statistics(proc):
    """The hand's and the moves' mean and std that each normalising step of a processor holds, read on the CPU
    (its `stats`, from which it rebuilds the tensors it computes with on its device)."""
    out = {}
    for step in proc.steps:
        st = getattr(step, "stats", None)
        if st:
            out[type(step).__name__] = {k: {s: plain(st[k][s]) for s in ("mean", "std") if s in st[k]}
                                        for k in st if k in (STATE, ACTION)}
    return out


def write_json(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1) + "\n")
    return path


def shell_env():
    """The same Hub rules for a child process (the library's trainer), as shell lines."""
    keys = ("HF_HOME", "HF_LEROBOT_HOME", "HF_HUB_DISABLE_IMPLICIT_TOKEN", "HF_HUB_DISABLE_TELEMETRY", "HF_HUB_OFFLINE")
    lines = [f"export {k}={os.environ[k]}" for k in keys if k in os.environ]
    lines += ["unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_TOKEN_PATH", f"export CAPSTONE_DATASET={DATASET}"]
    return "\n".join(lines)


if __name__ == "__main__":
    if sys.argv[1:2] == ["flags"]:
        print(" ".join(policy_flags(trainer="--trainer" in sys.argv)))
    elif sys.argv[1:2] == ["env"]:
        print(shell_env())
    elif sys.argv[1:2] == ["pin"]:
        print(PINS[sys.argv[2]][sys.argv[3]])
