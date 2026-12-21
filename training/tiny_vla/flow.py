"""flow.py - flow matching on chunks of 8 commands, in openpi's code convention (SPEC §6, R2 Q3).

Time follows openpi's *code*, not the pi0 paper: t = 1 is pure noise and t = 0 is the action chunk.
(openpi's comment: "yes, this is the opposite of the pi0 paper, and I'm sorry". Tiny Flow Matching used the same
direction, so a graduate of that course meets nothing new.)

  the straight line   x_t = t * noise + (1 - t) * action
  the target          u = noise - action             = dx_t/dt, the same at every t on one line
  training times      t ~ Beta(1.5, 1), scaled to [0.001, 1]: more practice near the noise end
  walking back        x <- x + dt * v,  dt = -1/K    Euler, from t = 1 down to t = 0 in K equal steps

Beta(1.5, 1) has the closed form t = U^(1/1.5) for U uniform in [0, 1) (its CDF is t^1.5), which lets one seeded
generator draw it; openpi draws jax.random.beta(rng, 1.5, 1) * 0.999 + 0.001, the same law.

The trunk runs once per plan; only the expert repeats (heads.FlowHead.plan passes a cached trunk). With K = 4,
one plan is one trunk pass and four expert passes.
"""
import torch

T_MIN = 0.001  # openpi: beta * 0.999 + 0.001, so t never reaches exactly 0 in training


def sample_time(n, generator=None, device="cpu"):
    """n training times from Beta(1.5, 1), scaled to [0.001, 1]."""
    u = torch.rand(n, generator=generator, device=device)
    return u.pow(1 / 1.5) * (1 - T_MIN) + T_MIN


def noisy_actions(actions, noise, t):
    """The point at time t on the straight line from the action (t = 0) to the noise (t = 1)."""
    t = t.view(-1, *([1] * (actions.dim() - 1)))
    return t * noise + (1 - t) * actions


def flow_target(actions, noise):
    """dx_t/dt along that line: noise - action. It does not depend on t."""
    return noise - actions


def euler_times(steps):
    """The K + 1 times of a K-step walk: 1, 1 - 1/K, ..., 0 (exact fractions, so K steps end at exactly 0)."""
    return [1 - i / steps for i in range(steps + 1)]


def sample_actions(velocity, noise, steps=4, path=None):
    """Walk from the noise (t = 1) to an action chunk (t = 0) in `steps` Euler steps: x <- x + dt * v.

    velocity(x, t): the expert's arrow at the points x [B, 8, 3] and the time t (a float); dt = -1/steps.
    path: if a list is given, the chunk after every step is appended to it (the Lab draws this).
    """
    x = noise
    times = euler_times(steps)
    for t, t_next in zip(times[:-1], times[1:]):
        x = x + (t_next - t) * velocity(x, t)
        if path is not None:
            path.append(x)
    return x


def exact_velocity(action):
    """The true arrow field when the only possible chunk is `action`: v(x, t) = (x - action) / t.

    On the line x_t = t * noise + (1 - t) * action it equals noise - action, the training target. Euler steps on it
    land on the action exactly, whatever K: the tests use it to pin the sign and the direction of time.
    """
    return lambda x, t: (x - action) / t
