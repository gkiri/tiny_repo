"""export_onnx.py - a Tiny VLA policy as small ONNX graphs for the browser, checked against PyTorch (SPEC §9 item 2).

The browser plans the way the model was built to: the trunk once, then the expert K times on the trunk's cached
keys and values, with the Euler step x <- x + dt * v done in TypeScript between expert calls
(src/specimen/tiny-vla/engine/policy.ts). So a policy is a folder of graphs and a manifest:

  trunk.onnx          image uint8 [1,96,96,3], words int64 [1,W], state float32 [1,3]
                      -> the cache (keys_0..keys_5 and values_0..values_5, float32 [1,6,N,32]), prefix_mask bool [1,N],
                         point_logits [1,S,2,144] and point_offsets [1,S,2,144,2]: where the model points (a Lab draws it)
  expert_<head>.onnx  the cache, prefix_mask, state, x float32 [1,8,3], t float32 [1]
                      -> velocity [1,8,3] (flow), actions [1,8,3] (l1, squared) or logits [1,8,20] (tokens)
  tail.onnx           only with --lean: the rest of the last trunk block, for the last pointing map
  manifest.json       what the runtime reads: the head, the files and their sha256, the options below, the parity
  golden.json         one real observation, one noise and PyTorch's answer, for a page to check itself against

N = 144 patches + W words + 1 state + 1 "where" = 162 when W = 16. S = the pointing sites in the trunk's output:
2 (after block 3, after block 6), or 1 with --lean (tail.onnx gives the second). The runtime wires the graphs by
name: every input of the expert (or the tail) that the trunk also outputs is passed straight through.

The options are speed experiments. None retrains, shrinks or changes a weight:
  --graph clean   (default) attention written out as softmax(q k^T / sqrt(d) + mask) v, and the cache as one tensor
                  per layer. The PyTorch exporter turns scaled_dot_product_attention into about 15 small operators per
                  layer, with a NaN guard over every score, and a stacked cache must be split again inside the expert at
                  every step. Same arithmetic, other order: floats move in the last digits.
  --graph torch   the graphs as the PyTorch exporter writes them from model.py (the first export). Stacked cache named
                  keys and values [6,1,6,N,32].
  --lean          the trunk stops as soon as it has the last block's keys and values. The expert reads only keys and
                  values, so the rest of the last block (attention, MLP, the last pointing map) cannot change a command:
                  tail.onnx does that work after the plan, only for the drawing. The cache is the same, bit for bit.
                  The saving reaches the arm only when the runtime is asked for the last map later (policy.ts,
                  lastMap 'later'); by default a plan still waits for both maps.
  --words trim    the words input takes only the real words: the runtime drops the trailing <pad> slots, keeping at least
                  one so the blank order still works. Masked slots added nothing, so this is the same model with fewer
                  tokens, but sums run over fewer terms in another order.
  --int8          the weights of every matrix multiply stored as 8-bit integers (onnxruntime's dynamic quantization):
                  about a quarter of the download, and activations rounded to 8 bits on the fly. This CHANGES the
                  model's numbers: an option to rule on, never a default. Its differences are reported, not held to 1e-4.

Every output is compared with PyTorch on a real validation frame; the largest difference must be at most 1e-4, else
the script fails. One whole plan is compared end to end. The model files are git-ignored: record their sha256.

    python -m training.tiny_vla.export_onnx --checkpoint W.pt --head flow --out DIR     # trained (its EMA weights)
    python -m training.tiny_vla.export_onnx --size small --out DIR                      # untrained, for timing only
"""
if __package__ in (None, ""):  # run as a file (python training/tiny_vla/export_onnx.py): import as the package
    import sys
    from pathlib import Path
    sys.path[0] = str(Path(__file__).resolve().parents[2])  # the worktree root, in place of this folder
    import training.tiny_vla  # noqa: F401
    __package__ = "training.tiny_vla"

import argparse
import base64
import hashlib
import json
from pathlib import Path
import time
import warnings

import numpy as np
import torch
from torch import nn

from .expert import SUFFIX_AR, Cache
from .flow import euler_times
from .heads import HEADS, load_trunk_state, make_head, make_trunk, token_decode, unit_to_commands
from .model import VLAConfig, parameter_count, patchify

FORMAT = "tiny-vla-policy/1"
TOLERANCE = 1e-4
OPSET = 17
OUTPUT_NAME = {"flow": "velocity", "l1": "actions", "squared": "actions", "tokens": "logits"}


# --- the graphs -------------------------------------------------------------------------------------------------------------

def additive_mask(allowed):
    """bool -> float32: 0 where a query may read a key, -inf where it may not (softmax then gives it exactly 0)."""
    return torch.where(allowed, torch.zeros((), dtype=torch.float32), torch.full((), float("-inf")))


def attend_written_out(q, k, v, bias, scale):
    """model.attend with every step in sight: softmax(q k^T * scale + bias) v. bias is 0 or -inf (additive_mask)."""
    return ((q @ k.transpose(-1, -2)) * scale + bias).softmax(dim=-1) @ v


def cache_names(depth):
    return [f"keys_{i}" for i in range(depth)] + [f"values_{i}" for i in range(depth)]


class TrunkGraph(nn.Module):
    """(image, words, state) -> the cache, the prefix mask and the pointing maps (and, lean, what the tail needs)."""

    def __init__(self, trunk, graph="clean", lean=False):
        super().__init__()
        self.trunk, self.graph, self.lean = trunk, graph, lean
        self.scale = trunk.config.head_width ** -0.5

    def output_names(self):
        if self.graph == "torch":
            return ["keys", "values", "prefix_mask", "point_logits", "point_offsets"]
        names = cache_names(self.trunk.config.depth) + ["prefix_mask", "point_logits", "point_offsets"]
        return names + (["tail_x", "tail_q"] if self.lean else [])

    def embed(self, image, words, state):
        """Trunk.embed_prefix for any number of words W: the word positions are cut to W, and the state and "where"
        tokens follow the words, so "where" is always the last token. Nothing in the trunk depends on where those two
        sit (they carry no position vector), so the numbers are the same as with 16 slots."""
        trunk, cfg = self.trunk, self.trunk.config
        patches = trunk.patch_embedding(patchify(image, cfg.patch_size)) if cfg.stem == "patch" else trunk.conv_stem(image)
        patches = patches + (trunk.patch_row[:, None, :] + trunk.patch_col[None, :, :]).reshape(cfg.num_patches, -1)
        words_x = trunk.word_embedding(words) + trunk.word_position[: words.shape[1]]
        batch = image.shape[0]
        state_x = trunk.state_proj(state.float())[:, None]
        tokens = torch.cat([patches, words_x, state_x, trunk.where.expand(batch, 1, -1)], dim=1)
        valid = torch.cat([torch.ones(batch, cfg.num_patches, dtype=torch.bool), words != cfg.pad_id,
                           torch.ones(batch, 2, dtype=torch.bool)], dim=1)
        return tokens, valid

    def point(self, site, x):
        """Trunk.point, reading "where" as the last token."""
        normed = self.trunk.point_norms[site](x)
        return self.trunk.pointing[site](normed[:, :self.trunk.config.num_patches], normed[:, -1])

    def forward(self, image, words, state):
        cfg = self.trunk.config
        if self.graph == "torch":  # the exporter's own reading of model.py
            out = self.trunk(image, words, state)
            logits = torch.stack([p[0] for p in out.points], dim=1)
            offsets = torch.stack([p[1] for p in out.points], dim=1)
            return torch.stack(out.keys), torch.stack(out.values), out.prefix_mask, logits, offsets
        x, valid = self.embed(image, words, state)
        bias = additive_mask(valid)[:, None, None, :]  # one row for every query: padding is never read
        keys, values, points, tail = [], [], [], ()
        for index, block in enumerate(self.trunk.blocks):
            q, k, v = block.qkv(x)
            keys.append(k)
            values.append(v)
            if self.lean and index + 1 == cfg.depth:
                tail = (x, q)  # the expert has all it needs: stop here, and hand the rest to tail.onnx
                break
            x = block.finish(x, attend_written_out(q, k, v, bias, self.scale))
            if index + 1 == cfg.mark_after:  # Trunk.after_block: point, then add the marks back to the patches
                logits, offsets = self.point(0, x)
                x = torch.cat([self.trunk.marks(x[:, :cfg.num_patches], logits), x[:, cfg.num_patches:]], dim=1)
                points.append((logits, offsets))
            elif index + 1 == cfg.depth:
                points.append(self.point(1, x))
        logits = torch.stack([p[0] for p in points], dim=1)
        offsets = torch.stack([p[1] for p in points], dim=1)
        return (*keys, *values, valid, logits, offsets, *tail)


class TailGraph(nn.Module):
    """--lean: the last trunk block's attention and MLP, then the last pointing map. Only the drawing needs it."""

    def __init__(self, trunk_graph):
        super().__init__()
        self.trunk_graph = trunk_graph
        last = trunk_graph.trunk.config.depth - 1
        self.input_names = ["tail_x", "tail_q", f"keys_{last}", f"values_{last}", "prefix_mask"]

    def forward(self, tail_x, tail_q, keys_last, values_last, prefix_mask):
        bias = additive_mask(prefix_mask)[:, None, None, :]
        mixed = attend_written_out(tail_q, keys_last, values_last, bias, self.trunk_graph.scale)
        logits, offsets = self.trunk_graph.point(1, self.trunk_graph.trunk.blocks[-1].finish(tail_x, mixed))
        return logits[:, None], offsets[:, None]


class ExpertGraph(nn.Module):
    """One expert pass on a cached trunk, plus the head's last layer."""

    def __init__(self, head, graph="clean"):
        super().__init__()
        self.head, self.graph = head, graph
        cfg = head.config
        self.depth, self.scale = cfg.depth, cfg.head_width ** -0.5
        cache = ["keys", "values"] if graph == "torch" else cache_names(cfg.depth)
        self.input_names = cache + ["prefix_mask", "state", "x", "t"]
        own = torch.ones(len(SUFFIX_AR), len(SUFFIX_AR), dtype=torch.bool)
        own[0, 1:] = False  # the expert's state token reads the trunk and itself, never the actions
        self.register_buffer("own", own, persistent=False)

    def allowed(self, prefix_mask):
        """bool [B, 9, N + 9]: ActionExpert.suffix_mask built from tensors, so N may vary (--words trim)."""
        rows = len(SUFFIX_AR)
        return torch.cat([prefix_mask[:, None, :].expand(-1, rows, -1),
                          self.own[None].expand(prefix_mask.shape[0], -1, -1)], dim=2)

    def forward(self, *inputs):
        if self.graph == "torch":
            keys, values, prefix_mask, state, x, t = inputs
            cache = Cache(list(keys.unbind(0)), list(values.unbind(0)), prefix_mask)
            return self.head.action_out_proj(self.head.expert(cache, state, x, t))
        keys, values = inputs[:self.depth], inputs[self.depth:2 * self.depth]
        prefix_mask, state, x, t = inputs[2 * self.depth:]
        expert = self.head.expert
        s, cond = expert.embed_suffix(state, x, t)
        bias = additive_mask(self.allowed(prefix_mask))[:, None]
        for block, trunk_k, trunk_v in zip(expert.blocks, keys, values):
            q, k, v = block.qkv(s, cond)  # the expert's own keys and values join the trunk's of the same layer
            mixed = attend_written_out(q, torch.cat([trunk_k, k], dim=2), torch.cat([trunk_v, v], dim=2), bias, self.scale)
            s = block.finish(s, mixed, cond)
        return self.head.action_out_proj(expert.head_input(s, cond))


# --- building, loading, checking ------------------------------------------------------------------------------------------

def export(module, args, path, input_names, output_names, dynamic_axes=None):
    """The TorchScript exporter at opset 17: fast, and small graphs."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(module, args, str(path), dynamo=False, opset_version=OPSET, input_names=input_names,
                          output_names=output_names, dynamic_axes=dynamic_axes)
    return f"torchscript, opset {OPSET}"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def randomize(module, seed, scale=0.05):
    """Fill every parameter with small random numbers (norm scales near 1). An untrained expert has shut gates and a
    zero last layer, so it answers 0 whatever it reads, and a parity check on it would prove nothing."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in module.named_parameters():
            noise = torch.randn(p.shape, generator=gen) * scale
            p.copy_(1 + noise if "norm" in name and name.endswith("weight") else noise)
    return module


def load_models(checkpoint, head_kind, config, seed):
    """The trunk and head of a train.py checkpoint (its EMA weights), or random ones when there is none."""
    trunk, head = make_trunk(config, seed), make_head(head_kind, config, seed)
    randomize(trunk, seed + 100)
    randomize(head, seed + 200)
    source = {"what": f"untrained, every parameter random (seed {seed}), so the parity check exercises every layer"}
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        weights = state["ema"] if "ema" in state else state["model"]  # train.py saves the averaged weights as "ema"
        load_trunk_state(trunk, state, str(checkpoint))  # refuses a trunk of another size or stem
        prefix = f"heads.{head_kind}." if any(k.startswith("heads.") for k in weights) else "head."
        if prefix == "head." and state.get("config", {}).get("head") not in (None, head_kind):
            raise SystemExit(f"{checkpoint} holds a {state['config']['head']} head, not {head_kind}")
        head.load_state_dict({k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)})
        source = {"what": "EMA weights" if "ema" in state else "weights", "checkpoint": str(checkpoint),
                  "sha256": sha256(checkpoint), "step": state.get("step"),
                  "stage": state.get("config", {}).get("stage"), "demos": state.get("config", {}).get("demos")}
    return trunk.eval(), head.eval(), source


def real_observation():
    """The first frame of validation layout 0 (check 1): a real picture, sentence and state, never an exam layout."""
    from . import data
    from .bench import BatchBench
    obs = BatchBench().reset(data.val_layouts("1")[:1])
    return {k: torch.as_tensor(v) for k, v in obs.items()}


def word_count(words, pad_id):
    """--words trim: how many slots the runtime keeps (the words before the padding, at least one)."""
    return max(1, int((words[0] != pad_id).sum()))


def quantize(path):
    """--int8: rewrite one graph with 8-bit matrix weights (onnxruntime.quantization, dynamic, signed weights)."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    tmp = path.with_suffix(".fp32.onnx")
    path.rename(tmp)
    quantize_dynamic(str(tmp), str(path), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
    tmp.unlink()


def biggest(a, b):
    return float(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)).max())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default=None, help="default training/tiny_vla/browser/models/<size>")
    parser.add_argument("--size", default="auto", choices=("auto", "base", "small"),
                        help="untrained exports: the size to build (auto = small); with --checkpoint: its own size")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--head", default="flow", choices=HEADS)
    parser.add_argument("--graph", default="clean", choices=("clean", "torch"))
    parser.add_argument("--lean", action="store_true")
    parser.add_argument("--words", default="fixed", choices=("fixed", "trim"))
    parser.add_argument("--int8", action="store_true")
    parser.add_argument("--steps", type=int, default=4, help="flow steps of the golden plan, and the manifest's default")
    parser.add_argument("--execute", type=int, default=4, help="commands carried out per look: the manifest's default")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    if args.graph == "torch" and (args.lean or args.words == "trim"):
        raise SystemExit("--lean and --words trim are written for --graph clean")
    torch.set_num_threads(args.threads)

    import onnx
    import onnxruntime as ort

    config = VLAConfig() if args.size == "auto" else VLAConfig(size=args.size)
    if args.checkpoint:  # rebuild what the checkpoint was trained with; an explicit size must agree with it
        config = VLAConfig.from_run(torch.load(args.checkpoint, map_location="cpu", weights_only=False)["config"])
        if args.size not in ("auto", config.size):
            raise SystemExit(f"{args.checkpoint} holds a {config.size} model, not {args.size}")
    out = Path(args.out or Path(__file__).resolve().parent / "browser" / "models" / config.size)
    out.mkdir(parents=True, exist_ok=True)
    for stale in ("tail.onnx", *(f"expert_{h}.onnx" for h in HEADS)):  # a folder holds one policy
        (out / stale).unlink(missing_ok=True)
    trunk, head, source = load_models(args.checkpoint, args.head, config, args.seed)
    obs = real_observation()
    image, words, state = obs["image"], obs["words"], obs["state"]
    kept = word_count(words, config.pad_id) if args.words == "trim" else config.max_words
    words_in = words[:, :kept]
    x = torch.randn(1, config.horizon, config.action_dim, generator=torch.Generator().manual_seed(args.seed + 2))
    t = torch.tensor([0.75 if args.head == "flow" else 0.0])
    if args.head != "flow":
        x = torch.zeros_like(x)  # the one-pass heads always read zeros and t = 0 (heads.ActionHead.blank_input)

    trunk_graph = TrunkGraph(trunk, args.graph, args.lean).eval()
    expert_graph = ExpertGraph(head, args.graph).eval()
    trunk_names = trunk_graph.output_names()
    trunk_path, expert_path, tail_path = out / "trunk.onnx", out / f"expert_{args.head}.onnx", out / "tail.onnx"
    tokens_axis = {"words": {1: "words"}} if args.words == "trim" else None
    t0 = time.time()
    with torch.no_grad():
        trunk_args = (image, words_in, state)
        trunk_out = dict(zip(trunk_names, trunk_graph(*trunk_args)))
        expert_args = tuple(trunk_out[n] for n in expert_graph.input_names[:-3]) + (state, x, t)
        dyn = None
        if tokens_axis:
            dyn = {**tokens_axis, "prefix_mask": {1: "tokens"}, "tail_x": {1: "tokens"}, "tail_q": {2: "tokens"},
                   **{n: {2: "tokens"} for n in cache_names(config.depth)}}
        how = export(trunk_graph, trunk_args, trunk_path, ["image", "words", "state"], trunk_names,
                     {k: v for k, v in dyn.items() if k in trunk_names + ["words"]} if dyn else None)
        export(expert_graph, expert_args, expert_path, expert_graph.input_names, [OUTPUT_NAME[args.head]],
               {k: v for k, v in dyn.items() if k in expert_graph.input_names} if dyn else None)
        if args.lean:
            tail_graph = TailGraph(trunk_graph).eval()
            tail_args = tuple(trunk_out[n] for n in tail_graph.input_names)
            export(tail_graph, tail_args, tail_path, tail_graph.input_names, ["point_logits", "point_offsets"],
                   {k: v for k, v in dyn.items() if k in tail_graph.input_names} if dyn else None)
    graphs = [trunk_path, expert_path] + ([tail_path] if args.lean else [])
    if args.int8:
        for path in graphs:
            quantize(path)
    export_s = time.time() - t0
    for path in graphs:
        onnx.checker.check_model(str(path))

    # --- parity: the ONNX graphs (onnxruntime, CPU) against the PyTorch modules, on the same real frame ---------------------
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    session = {p.name: ort.InferenceSession(str(p), options, providers=["CPUExecutionProvider"]) for p in graphs}
    run = lambda p, feeds: dict(zip([o.name for o in session[p.name].get_outputs()], session[p.name].run(None, feeds)))
    np_obs = {"image": image.numpy(), "words": words_in.numpy(), "state": state.numpy()}
    got = run(trunk_path, np_obs)
    with torch.no_grad():
        ref = trunk(image, words, state)
        cache = Cache.from_trunk(ref)
        kept_tokens = list(range(config.num_patches + kept)) + [config.state_index, config.where_index]
        ref_k = [k[:, :, kept_tokens].numpy() for k in ref.keys]
        ref_v = [v[:, :, kept_tokens].numpy() for v in ref.values]
        if args.graph == "torch":
            got_k, got_v = list(got["keys"]), list(got["values"])
        else:
            got_k = [got[f"keys_{i}"] for i in range(config.depth)]
            got_v = [got[f"values_{i}"] for i in range(config.depth)]
        diff = {"cache": max(biggest(a, b) for a, b in zip(got_k + got_v, ref_k + ref_v))}
        ref_points = [(lg.numpy(), of.numpy()) for lg, of in ref.points]
        sites = got["point_logits"].shape[1]
        if args.lean:
            tail_feeds = {n: got[n] for n in TailGraph(trunk_graph).input_names}
            tail = run(tail_path, tail_feeds)
            got_points = [(got["point_logits"][:, 0], got["point_offsets"][:, 0]),
                          (tail["point_logits"][:, 0], tail["point_offsets"][:, 0])]
        else:
            got_points = [(got["point_logits"][:, s], got["point_offsets"][:, s]) for s in range(sites)]
        diff["pointing"] = max(max(biggest(g[0], r[0]), biggest(g[1], r[1])) for g, r in zip(got_points, ref_points))
        mask_equal = bool(np.array_equal(got["prefix_mask"], ref.prefix_mask[:, kept_tokens].numpy()))
        if args.graph == "clean" and args.words == "fixed":  # the hand-built expert mask is the model's own
            mask_equal &= bool(torch.equal(expert_graph.allowed(ref.prefix_mask), head.expert.suffix_mask(ref.prefix_mask)))

        expert_feeds = {n: got[n] for n in expert_graph.input_names[:-3]}
        step = lambda xx, tt: run(expert_path, {**expert_feeds, "state": state.numpy(), "x": xx, "t": tt})[
            OUTPUT_NAME[args.head]]
        ref_step = head.action_out_proj(head.expert(cache, state, x, t))
        diff["expert_step"] = biggest(step(x.numpy(), t.numpy()), ref_step.numpy())

        # one whole plan, both ways, from the same noise: the trunk once, the expert K times, Euler in between
        noise = torch.randn(1, config.horizon, config.action_dim, generator=torch.Generator().manual_seed(args.seed + 3))
        if args.head == "flow":
            xr, xo = noise.clone(), noise.numpy().copy()
            times = euler_times(args.steps)
            for t_now, t_next in zip(times[:-1], times[1:]):
                xr = xr + (t_next - t_now) * head.velocity(cache, state, xr, t_now)
                v = step(xo, np.array([t_now], dtype=np.float32))
                xo = (xo + np.float32(t_next - t_now) * v).astype(np.float32)
            answer_ref, answer_onnx = xr, xo
        else:
            answer_ref, answer_onnx = ref_step.float(), step(x.numpy(), t.numpy())
        diff[f"plan_{args.steps if args.head == 'flow' else 1}_steps"] = biggest(answer_onnx, answer_ref.numpy())
        unit_ref = token_decode(answer_ref, "likely") if args.head == "tokens" else answer_ref
        unit_onnx = token_decode(torch.as_tensor(answer_onnx), "likely") if args.head == "tokens" else torch.as_tensor(answer_onnx)
        commands_ref, commands_onnx = unit_to_commands(unit_ref), unit_to_commands(unit_onnx)

    worst = max(diff.values())
    passed = bool((worst <= TOLERANCE or args.int8) and mask_equal)
    golden = {
        "what": "one real validation frame, one noise and PyTorch's answer, for a page to check itself against",
        "head": args.head, "steps": args.steps if args.head == "flow" else 1,
        "image_b64": base64.b64encode(image.numpy().tobytes()).decode(), "image_shape": list(image.shape),
        "words": words[0].tolist(), "state": state[0].tolist(), "noise": noise.reshape(-1).tolist(),
        "answer": answer_ref.reshape(-1).tolist(), "answer_is": OUTPUT_NAME[args.head] if args.head != "flow" else "chunk",
        "commands": commands_ref.reshape(-1).tolist(),
    }
    (out / "golden.json").write_text(json.dumps(golden))
    files = {"trunk": trunk_path, "expert": expert_path, **({"tail": tail_path} if args.lean else {})}
    manifest = {
        "format": FORMAT, "head": args.head, "size": config.size, "config": config.__dict__,
        "graph": {"style": args.graph, "lean": args.lean, "words": args.words, "int8": args.int8, "opset": OPSET,
                  "exporter": how, "seconds": round(export_s, 1)},
        "defaults": {"steps": args.steps if args.head == "flow" else 1, "execute": args.execute},
        "files": {k: {"name": p.name, "sha256": sha256(p), "bytes": p.stat().st_size} for k, p in files.items()},
        "golden": {"name": "golden.json", "sha256": sha256(out / "golden.json")},
        "source": source,
        "parameters": {"trunk": parameter_count(trunk), "expert": parameter_count(head.expert),
                       "last_layer": parameter_count(head.action_out_proj),
                       "total": parameter_count(trunk) + parameter_count(head)},
        "parity": {"max_abs_difference_vs_pytorch": diff, "masks_equal": mask_equal,
                   "golden_commands_equal": bool(torch.equal(commands_ref, commands_onnx)),
                   "tolerance": None if args.int8 else TOLERANCE, "passed": passed,
                   "how": "onnxruntime (CPU) against PyTorch on validation layout 0, check 1, first frame"},
        "versions": {"torch": torch.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({"out": str(out), "graph": manifest["graph"], "bytes": sum(f["bytes"] for f in manifest["files"].values()),
                      **manifest["parity"]}, indent=1))
    if not passed:
        raise SystemExit(f"ONNX differs from PyTorch by {worst:.2e} (> {TOLERANCE}) or a mask differs")
    return manifest


if __name__ == "__main__":
    main()
