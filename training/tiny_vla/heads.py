"""heads.py - four ways to turn the expert into commands, on one design (SPEC §6, "Four heads, one expert").

The four heads are the same action expert (expert.py) with a different last layer and a different input:

  head       expert input            last layer       loss                         plan
  l1         zeros, t = 0            128 -> 3         |a_hat - a|                  one pass
  squared    zeros, t = 0            128 -> 3         (a_hat - a)^2                one pass
  tokens     zeros, t = 0            128 -> 9+9+2     cross-entropy per slot       one pass, decoded three ways
  flow       x_t, t ~ Beta(1.5, 1)   128 -> 3         (v - (noise - a))^2          K expert passes (flow.py)

**The comparison is fair by construction.** make_heads builds the four experts from one seed, so every parameter but
the last layer starts with identical values; train.py feeds them the very same batches, steps, learning rate and
weight averaging. Each head then trains its own copy (they share the design and the starting point, not the
weights while training: a shared expert would let one loss shape the others). The tests check both.

**Our commands are whole numbers, so tokens lose nothing here.** A chunk is 8 slots of (dx, dy, magnet) with dx and
dy in -4..4 and the magnet off or on: 9 + 9 + 2 classes per slot cover every command exactly, where a real robot's
continuous motion would be cut into bins. That favours the token head, and the course says so.

Actions inside the model are scaled to [-1, 1]: dx/4, dy/4, and the magnet as off = -1, on = +1. To execute, the
motion is multiplied back by 4, rounded half away from zero (the bench's own rounding rule) and clamped to [-4, 4];
the magnet is on if its value is above 0.

Token decodes (all from the same weights):
  likely    the most likely class of each group;
  expected  the probability-weighted mean of each group's values (then executed like a regression output);
  sampled   one class per group, drawn independently per slot from its probabilities.
"""
import torch
from torch import nn
import torch.nn.functional as F

from .expert import ActionExpert, Cache
from .flow import flow_target, noisy_actions, sample_actions, sample_time
from .model import Trunk, VLAConfig

HEADS = ("l1", "squared", "tokens", "flow")
TOKEN_DECODES = ("likely", "expected", "sampled")
MOTION_CLASSES = 9  # dx (or dy) in -4..4
MAGNET_CLASSES = 2  # 0 = off, 1 = on


# --- commands <-> the model's [-1, 1] scale --------------------------------------------------------------------------------

def actions_to_unit(actions):
    """int8 [..., 3] (dx, dy in -4..4; magnet 0 = off, 1 = on) -> float [..., 3] in [-1, 1]."""
    actions = torch.as_tensor(actions).float()
    return torch.stack([actions[..., 0] / 4, actions[..., 1] / 4, actions[..., 2] * 2 - 1], dim=-1)


def round_half_away(x):
    """Round half away from zero, the bench's rule (round_div), not Python's half-to-even."""
    return torch.sign(x) * torch.floor(x.abs() + 0.5)


def unit_to_commands(unit):
    """float [..., 3] in the model's scale -> int8 [..., 3] commands the bench executes."""
    motion = round_half_away(unit[..., :2].float() * 4).clamp(-4, 4)
    magnet = (unit[..., 2] > 0).float()
    return torch.cat([motion, magnet[..., None]], dim=-1).to(torch.int8)


# --- the losses and the token decodes, on plain tensors (the tests fit them on free parameters) ----------------------------

TOKEN_WIDTH = 2 * MOTION_CLASSES + MAGNET_CLASSES  # 20 logits per slot


def regression_loss(pred, actions, kind):
    """Mean |error| (kind "l1", best answer: the median) or mean error^2 ("squared", best answer: the mean)."""
    error = pred - actions
    return error.abs().mean() if kind == "l1" else error.square().mean()


def token_classes(actions):
    """Unit-scale actions [..., 3] -> class indices (dx, dy, magnet), each [...] long: dx = -4 is class 0."""
    motion = round_half_away(actions[..., :2] * 4).long() + 4
    return motion[..., 0], motion[..., 1], (actions[..., 2] > 0).long()


def token_groups(logits):
    """[..., 20] -> (dx logits [..., 9], dy logits [..., 9], magnet logits [..., 2])."""
    return logits.split([MOTION_CLASSES, MOTION_CLASSES, MAGNET_CLASSES], dim=-1)


def token_loss(logits, actions):
    """The mean of the three groups' cross-entropies, over every slot."""
    pairs = zip(token_groups(logits), token_classes(actions))
    losses = [F.cross_entropy(g.reshape(-1, g.shape[-1]), y.reshape(-1)) for g, y in pairs]
    return sum(losses) / len(losses)


def token_probabilities(logits):
    return [g.softmax(dim=-1) for g in token_groups(logits)]


def group_values(device=None):
    """What each class means in the model's scale: dx and dy class i -> (i - 4) / 4; magnet off -> -1, on -> +1."""
    motion = torch.arange(MOTION_CLASSES, dtype=torch.float32, device=device) / 4 - 1
    return motion, motion, torch.tensor([-1.0, 1.0], device=device)


def token_decode(logits, decode="likely", generator=None):
    """[..., 20] logits -> unit-scale actions [..., 3], decoded one of three ways (TOKEN_DECODES)."""
    probs = token_probabilities(logits.float())
    values = group_values(logits.device)
    if decode == "likely":
        picks = [vals[p.argmax(dim=-1)] for p, vals in zip(probs, values)]
    elif decode == "expected":
        picks = [p @ vals for p, vals in zip(probs, values)]
    elif decode == "sampled":
        picks = []
        for p, vals in zip(probs, values):
            drawn = torch.multinomial(p.reshape(-1, p.shape[-1]), 1, generator=generator).view(p.shape[:-1])
            picks.append(vals[drawn])
    else:
        raise ValueError(f"decode must be one of {TOKEN_DECODES}")
    return torch.stack(picks, dim=-1)


# --- the heads ------------------------------------------------------------------------------------------------------------

class ActionHead(nn.Module):
    """An expert plus its last layer (openpi's action_out_proj). Subclasses say what goes in and how to score."""

    kind = None

    def __init__(self, config, out_features):
        super().__init__()
        self.config = config
        self.expert = ActionExpert(config)
        self.action_out_proj = nn.Linear(config.expert_width, out_features)
        nn.init.zeros_(self.action_out_proj.weight)  # every head's first answer is 0 (or a uniform token guess)
        nn.init.zeros_(self.action_out_proj.bias)

    def blank_input(self, state):
        """Zero actions and t = 0: the input of the three one-pass heads."""
        batch = state.shape[0]
        zeros = torch.zeros(batch, self.config.horizon, self.config.action_dim, device=state.device)
        return zeros, torch.zeros(batch, device=state.device)

    def one_pass(self, cache, state):
        x, t = self.blank_input(state)
        return self.action_out_proj(self.expert(cache, state, x, t))


class RegressionHead(ActionHead):
    """l1 or squared: one pass, the 8 x 3 numbers directly. L1's best answer is the median, squared error's the mean."""

    def __init__(self, config, kind):
        if kind not in ("l1", "squared"):
            raise ValueError(kind)
        super().__init__(config, config.action_dim)
        self.kind = kind

    def loss(self, cache, state, actions, generator=None):
        return regression_loss(self.one_pass(cache, state).float(), actions, self.kind)

    def plan(self, cache, state, generator=None, **_):
        return self.one_pass(cache, state).float()


class TokenHead(ActionHead):
    """tokens: per slot, 9 classes for dx, 9 for dy, 2 for the magnet, predicted in parallel (no left-to-right order)."""

    kind = "tokens"

    def __init__(self, config):
        super().__init__(config, TOKEN_WIDTH)

    def logits(self, cache, state):
        """[B, 8, 20]: per slot, 9 dx logits, 9 dy logits, 2 magnet logits."""
        return self.one_pass(cache, state).float()

    def loss(self, cache, state, actions, generator=None):
        return token_loss(self.logits(cache, state), actions)

    def probabilities(self, cache, state):
        return token_probabilities(self.logits(cache, state))

    def plan(self, cache, state, generator=None, decode="likely", **_):
        return token_decode(self.logits(cache, state), decode, generator)


class FlowHead(ActionHead):
    """flow: the expert reads a noisy chunk x_t and the time t and returns the arrow v ≈ noise - action (flow.py)."""

    kind = "flow"

    def __init__(self, config):
        super().__init__(config, config.action_dim)

    def velocity(self, cache, state, x, t):
        if not torch.is_tensor(t):
            t = torch.full((x.shape[0],), float(t), device=x.device)
        return self.action_out_proj(self.expert(cache, state, x, t)).float()

    def loss(self, cache, state, actions, generator=None):
        """Random draws, in order: the time t, then the noise."""
        t = sample_time(actions.shape[0], generator, actions.device)
        noise = torch.randn(actions.shape, generator=generator, device=actions.device)
        v = self.velocity(cache, state, noisy_actions(actions, noise, t), t)
        return (v - flow_target(actions, noise)).square().mean()

    def plan(self, cache, state, generator=None, steps=4, path=None, **_):
        """K Euler steps from fresh noise; the cache is the trunk's single pass, reused at every step."""
        shape = (state.shape[0], self.config.horizon, self.config.action_dim)
        noise = torch.randn(shape, generator=generator, device=state.device)
        return sample_actions(lambda x, t: self.velocity(cache, state, x, t), noise, steps, path)


def make_head(kind, config=None, seed=0):
    """One head whose expert starts from the values `seed` gives (the same for every kind)."""
    config = config or VLAConfig()
    if kind not in HEADS:
        raise ValueError(f"head must be one of {HEADS}")
    with torch.random.fork_rng(devices=[]):  # seed locally; the caller's random stream is left as it was
        torch.manual_seed(seed)  # the expert is built first, so every kind draws the same expert values
        if kind in ("l1", "squared"):
            return RegressionHead(config, kind)
        return TokenHead(config) if kind == "tokens" else FlowHead(config)


def make_trunk(config=None, seed=0):
    """The trunk, its values drawn from `seed` (locally, like make_head)."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return Trunk(config or VLAConfig())


def load_trunk_state(trunk, state, source="the checkpoint"):
    """Copy a train.py checkpoint's trunk (its averaged weights) into `trunk`. A trunk of another size or stem is
    refused with a message that says so, before any tensor shape could complain."""
    theirs, ours = VLAConfig.from_run(state.get("config", {})), trunk.config
    if (theirs.size, theirs.stem) != (ours.size, ours.stem):
        raise SystemExit(f"{source} holds a {theirs.size} trunk ({theirs.stem} stem), but this builds a {ours.size} "
                         f"trunk ({ours.stem} stem): pass --size {theirs.size} --stem {theirs.stem}, or leave both on auto")
    weights = state.get("ema", state.get("model"))
    rows = weights["trunk.word_embedding.weight"].shape[0]
    if rows != ours.vocab_size:
        raise SystemExit(f"{source} was trained with {rows} words, but words.py now has {ours.vocab_size}: "
                         "retrain the trunk on the current vocabulary")
    trunk.load_state_dict({k[len("trunk."):]: v for k, v in weights.items() if k.startswith("trunk.")})
    return trunk


def make_heads(config=None, seed=0, kinds=HEADS):
    """The heads of training stage 2: identical experts (same seed), different last layers."""
    return nn.ModuleDict({kind: make_head(kind, config, seed) for kind in kinds})


# --- a whole policy -------------------------------------------------------------------------------------------------------

class Policy(nn.Module):
    """A trunk and one head: (image, words, state) -> a chunk of 8 commands."""

    def __init__(self, trunk, head):
        super().__init__()
        self.trunk, self.head = trunk, head

    def cache(self, obs):
        return Cache.from_trunk(self.trunk(obs["image"], obs["words"], obs["state"]))

    @torch.no_grad()
    def plan(self, obs, generator=None, **decode):
        """Unit-scale actions [B, 8, 3]; unit_to_commands turns them into what the bench executes."""
        return self.head.plan(self.cache(obs), obs["state"].float(), generator, **decode)
