"""make_dataset.py - our 6,000 demonstrations as the library's dataset (CAPSTONE-21-DESIGN.md decision 2).

One episode per demonstration, one frame per tick, 10 frames a second, written with LeRobotDataset v3.0 at the pinned
code. Per frame:
  observation.images.camera1  the bench camera's 96 x 96 picture (render.py), stored as PNG inside the parquet files:
                              pictures, not video, so nothing is lost (a badge is a few pixels wide)
  observation.state           the hand's 3 numbers in the course's scale (bench.scaled_state: x, y in [-1, 1], magnet
                              off -1 / on +1)
  action                      the move carried out at that tick, in the course's scale (dx/4, dy/4, magnet -1/+1): the
                              operator's command at that tick, which is the first slot of the course's 8-move label
                              (demonstrator.demonstrate: "commands[t] what the operator did"); the bump of a disturbed
                              demonstration is the bench pushing, not a move carried out, so it is not in the action
  task                        the order's sentence ("put the coral star in the striped tray"); training templates only
Only the training demonstrations of training/tiny_vla/manifests (the ones our own model learned from); never the exam,
never the held-out templates, never the validation streams.

    TINY_VLA_EXAM=closed nice -n 19 python training/tiny_vla/capstone/make_dataset.py           write, then --check
    ... make_dataset.py --check                                                                  read back only
    ... make_dataset.py --limit 20 --root /tmp/x                                                 a small trial

--check reads the dataset back through the library: every frame's picture (as the trainer's loader gives it, x255)
equals the bench's picture byte for byte, every state, action and sentence equals the source, and the 8-move window the
trainer builds for the plan (delta timestamps from chunk_size=8) equals the operator's next 8 commands, padded and
flagged past the episode's end. It writes <area>/reports/dataset.json.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kit  # noqa: E402

import numpy as np  # noqa: E402

from training.tiny_vla import bench as B  # noqa: E402
from training.tiny_vla import data as D  # noqa: E402
from training.tiny_vla import words as W  # noqa: E402
from training.tiny_vla.demonstrator import command  # noqa: E402
from training.tiny_vla.render import render_batch  # noqa: E402


def source():
    """The training demonstrations, per frame, checked against MANIFEST.json's fingerprint."""
    import json
    manifest = json.loads((D.MANIFESTS / "MANIFEST.json").read_text())
    demos = dict(np.load(D.MANIFESTS / "demos.npz"))
    if D.digest(demos) != manifest["demos"]["sha256"]:
        raise SystemExit("demos.npz does not match MANIFEST.json")
    frames = D.demo_frames("train")
    n = len(demos["length"])
    starts = np.concatenate([[0], np.cumsum(demos["length"])])
    sentences = [W.sentence(int(demos["kinds"][i][demos["order"][i][0]]), int(demos["order"][i][1]),
                            int(demos["order"][i][2])) for i in range(n)]
    for i in range(n):
        if int(demos["order"][i][2]) not in W.TRAIN_DATA_TEMPLATES:
            raise SystemExit(f"demonstration {i} uses template {demos['order'][i][2]}: not a training template")
    rec = frames["records"]
    scale = B.HI - B.LO
    state = np.stack([(2 * rec[:, B.MX] - B.LO - B.HI) / scale, (2 * rec[:, B.MY] - B.LO - B.HI) / scale,
                      2.0 * rec[:, B.ON] - 1.0], axis=1).astype(np.float32)
    first = frames["actions"][:, 0, :].astype(np.float32)               # the command carried out at this tick
    action = np.stack([first[:, 0] / 4, first[:, 1] / 4, first[:, 2] * 2 - 1], axis=1).astype(np.float32)
    return dict(manifest=manifest, demos=demos, frames=frames, starts=starts, sentences=sentences, state=state,
                action=action, commands=frames["actions"][:, 0, :])


def check_commands_are_carried_out(src, sample=60):
    """The action is the command the operator carried out: rebuild sampled demonstrations from their seeds
    (data.make_demo) and compare the operator's command at every tick with the stored first slot."""
    rng = np.random.default_rng(0)
    picks = sorted(set([0, len(src["sentences"]) - 1] + rng.choice(len(src["sentences"]), sample, replace=False).tolist()))
    for i in picks:
        layout, order, level, states, result = D.make_demo("train", i)
        cmds = np.array([command(s, order) for s in states], dtype=np.int8)
        a, b = src["starts"][i], src["starts"][i + 1]
        if not np.array_equal(cmds, src["commands"][a:b]):
            raise SystemExit(f"demonstration {i}: the stored first slot is not the operator's command")
    return picks


def write(root, limit, threads):
    import torch
    from lerobot.datasets import LeRobotDataset
    torch.set_num_threads(1)
    src = source()
    picks = check_commands_are_carried_out(src)
    n = len(src["sentences"]) if not limit else limit
    if root.exists():
        raise SystemExit(f"{root} exists: remove it by its exact path first")
    ds = LeRobotDataset.create(kit.DATASET_REPO, fps=kit.FPS, features=kit.FEATURES, root=root,
                               robot_type="tiny_vla_badge_bench", use_videos=False, image_writer_threads=threads)
    t0 = time.time()
    rec = src["frames"]["records"]
    for i in range(n):
        a, b = src["starts"][i], src["starts"][i + 1]
        images = render_batch(rec[a:b])
        if W.encode(src["sentences"][i]) != src["frames"]["words"][a].tolist():
            raise SystemExit(f"demonstration {i}: the sentence does not encode to the stored words")
        for f in range(b - a):
            ds.add_frame({kit.CAMERA: images[f], kit.STATE: src["state"][a + f], kit.ACTION: src["action"][a + f],
                          "task": src["sentences"][i]})
        ds.save_episode()
        if (i + 1) % 250 == 0 or i + 1 == n:
            print(f"[dataset] {i + 1}/{n} episodes, {b} frames, {time.time() - t0:.0f} s", flush=True)
    ds.finalize()
    return dict(episodes=n, frames=int(src["starts"][n]), write_s=round(time.time() - t0, 1),
                commands_rebuilt_from_seeds=len(picks))


def check(root, limit):
    """Read back through the library; returns the report (raises on any difference)."""
    import torch
    from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.datasets.factory import resolve_delta_timestamps
    torch.set_num_threads(1)                              # small tensors: threads only contend on a busy machine
    src = source()
    meta = LeRobotDatasetMetadata(kit.DATASET_REPO, root=root)
    n = len(src["sentences"]) if not limit else limit
    frames = int(src["starts"][n])
    if meta.total_episodes != n or meta.total_frames != frames or meta.fps != kit.FPS:
        raise SystemExit(f"meta: {meta.total_episodes} episodes, {meta.total_frames} frames, fps {meta.fps}; "
                         f"expected {n}, {frames}, {kit.FPS}")
    for key, ft in kit.FEATURES.items():
        got = meta.features[key]
        if got["dtype"] != ft["dtype"] or tuple(got["shape"]) != ft["shape"]:
            raise SystemExit(f"feature {key}: {got}")
    ds = LeRobotDataset(kit.DATASET_REPO, root=root)
    rec = src["frames"]["records"]
    t0 = time.time()
    for i in range(n):
        a, b = src["starts"][i], src["starts"][i + 1]
        images = render_batch(rec[a:b])
        items = ds.__getitems__(list(range(int(a), int(b))))   # the batched path the trainer's DataLoader takes
        for f in range(b - a):
            item = items[f]
            pic = item[kit.CAMERA].numpy() * np.float32(255)  # float [3, 96, 96] in [0, 1], as the trainer's loader gives it
            back = np.round(pic).astype(np.uint8).transpose(1, 2, 0)
            if back.tobytes() != images[f].tobytes() or not np.array_equal(pic, np.round(pic)):
                raise SystemExit(f"frame {a + f} (demonstration {i}, tick {f}): the picture differs from the bench's")
            if (not np.array_equal(item[kit.STATE].numpy(), src["state"][a + f])
                    or not np.array_equal(item[kit.ACTION].numpy(), src["action"][a + f])
                    or item["task"] != src["sentences"][i] or int(item["episode_index"]) != i
                    or int(item["frame_index"]) != f):
                raise SystemExit(f"frame {a + f}: state, action, sentence or index differs from the source")
        if (i + 1) % 500 == 0 or i + 1 == n:
            print(f"[check] {i + 1}/{n} episodes equal, {time.time() - t0:.0f} s", flush=True)
    # the plan's window, as the trainer builds it (delta timestamps from the policy's chunk_size)
    cfg = kit.published_config("cpu")
    delta = resolve_delta_timestamps(cfg, meta)
    win = LeRobotDataset(kit.DATASET_REPO, root=root, delta_timestamps=delta)
    rng = np.random.default_rng(1)
    probes = []
    for i in rng.choice(n, min(n, 40), replace=False).tolist() + [0, n - 1]:
        a, b = int(src["starts"][i]), int(src["starts"][i + 1])
        for f in sorted({0, b - a - 1, b - a - 3, (b - a) // 2}):
            if f < 0:
                continue
            item = win[a + f]
            want = np.stack([src["action"][min(a + f + k, b - 1)] for k in range(cfg.chunk_size)])
            pad = np.array([a + f + k >= b for k in range(cfg.chunk_size)])
            if (tuple(item[kit.ACTION].shape) != (cfg.chunk_size, 3) or not np.array_equal(item[kit.ACTION].numpy(), want)
                    or not np.array_equal(item["action_is_pad"].numpy(), pad)):
                raise SystemExit(f"frame {a + f}: the 8-move window differs from the operator's next 8 commands")
            probes.append(a + f)
    stats = {k: {s: np.asarray(v).tolist() for s, v in meta.stats[k].items()} for k in (kit.STATE, kit.ACTION)}
    files = sorted(p for p in root.rglob("*") if p.is_file())
    return dict(root=str(root), episodes=n, frames=frames, fps=meta.fps, codebase_version=meta.info.get("codebase_version"),
                features={k: meta.features[k] for k in kit.FEATURES}, tasks=len(meta.tasks),
                delta_timestamps={k: list(v) for k, v in (delta or {}).items()}, window_probes=len(probes),
                window_rule="action window k = the action at tick t+k of the same episode; past the end, the last "
                            "frame's action repeated and action_is_pad true (the loss leaves those out)",
                stats=stats, check_s=round(time.time() - t0, 1),
                bytes=sum(p.stat().st_size for p in files), files=len(files),
                sha256={str(p.relative_to(root)): kit.sha256_file(p) for p in files if p.suffix != ".png"})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=kit.DATASET)
    ap.add_argument("--limit", type=int, default=0, help="only the first N demonstrations (a trial)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--check", action="store_true", help="read back only")
    args = ap.parse_args()
    report = {}
    if not args.check:
        report["write"] = write(args.root, args.limit, args.threads)
    report["check"] = check(args.root, args.limit)
    report["source"] = {"manifest_demos_sha256": source()["manifest"]["demos"]["sha256"],
                        "demos": "training/tiny_vla/manifests/demos.npz (training split only)"}
    name = "dataset.json" if not args.limit else f"dataset_trial{args.limit}.json"
    out = kit.write_json(kit.AREA / "reports" / name, report)
    c = report["check"]
    print(f"dataset read back through the library: {c['episodes']} episodes, {c['frames']} frames, every picture equal "
          f"to the bench's byte for byte, {c['window_probes']} 8-move windows equal; {c['bytes'] / 1e6:.0f} MB ({out})")


if __name__ == "__main__":
    main()
