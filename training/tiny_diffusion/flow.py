"""flow.py - DoodleFlow: teach the doodle transformer the arrows, then walk back along them (R4-R7).

Time follows pico-faces' code: t = 0 is the doodle and t = 1 is pure noise.

  the straight line   z_t = (1 - t)·x0 + t·ε
  the arrow           v = dz_t/dt = ε - x0          the same at every t on one line
  training            a doodle, a noise image, a time; regress the arrow (squared error)
  walking back        z <- z - (t - t_next)·v       Euler, from t = 1 down to t = 0, K equal steps
  guidance            v = v∅ + w·(v_c - v∅)          ask without and with the class, then stretch

toy2d.py is the same recipe on 2-D dots (R1-R4), with its own small loss and sampler.

This v is flow's velocity. Diffusion's "v-prediction" (ddpm.py, diffusion_v) is a·ε - σ·x0, another arrow
with the same letter.
"""
import torch
import torch.nn.functional as F

from dit import NULL_CLASS, drop_labels


def blend(x0, eps, t):
    """The point at time t on the straight line from the doodle x0 (t = 0) to the noise ε (t = 1)."""
    t = t.view(-1, 1, 1, 1)
    return (1 - t) * x0 + t * eps


def arrow(x0, eps):
    """dz_t/dt along that line: ε - x0, the training target. It does not depend on t."""
    return eps - x0


def sample_times(n, generator=None, device="cpu", kind="logit-normal"):
    """The training times. Logit-normal (the default; SD3, pico-faces): t = sigmoid(u), u ~ N(0, 1), so most
    practice lands near t = 0.5. Uniform (the ablation R12 shows): every t in (0, 1) equally often."""
    if kind == "uniform":
        return torch.rand(n, generator=generator, device=device)
    return torch.sigmoid(torch.randn(n, generator=generator, device=device))


def flow_loss(model, x0, y, generator=None, p_drop=0.1, time_sampling="logit-normal"):
    """One batch of the flow objective. Random draws, in order: label dropout, t, ε.

    Next to ddpm_loss, three lines differ: the time (here logit-normal), the blend (here the straight
    line) and the target (here the arrow). The net, the labels and the squared error are the same.
    """
    y = drop_labels(y, p_drop, generator)
    t = sample_times(x0.shape[0], generator, x0.device, time_sampling)  # the time: logit-normal by default
    eps = torch.randn(x0.shape, generator=generator, device=x0.device)
    zt = blend(x0, eps, t)  # the blend: the straight line
    target = arrow(x0, eps)  # the target: the arrow
    return F.mse_loss(model(zt, t, y), target)


# --- the two guesses inside one arrow (Z6's dictionary, the flow side) --------------------------------------------------
# t is one number, or a [B] tensor with one time per image (as blend takes it).

def per_image(t):
    """A [B] tensor of times becomes [B, 1, 1, 1], one per image; a plain number stays as it is."""
    return t.view(-1, 1, 1, 1) if torch.is_tensor(t) else t


def x0_from_velocity(z, v, t):
    """Follow the arrow to t = 0: the doodle this arrow points from, x0 = z - t·v."""
    return z - per_image(t) * v


def eps_from_velocity(z, v, t):
    """Follow it to t = 1: the noise it points to, ε = z + (1 - t)·v."""
    return z + (1 - per_image(t)) * v


# --- sampling -----------------------------------------------------------------------------------------------------------

def velocity(model, z, t, y):
    """The net's arrow at one time t (a number) for a batch."""
    return model(z, torch.full((z.shape[0],), t, device=z.device), y)


def guided_velocity(model, z, t, y, w=None):
    """Classifier-free guidance: v∅ + w·(v_c - v∅). w = None asks once, with the class only.

    w = 1 gives the plain class answer; w > 1 stretches past it, away from the classless answer.
    """
    v_class = velocity(model, z, t, y)
    if w is None:
        return v_class
    v_null = velocity(model, z, t, torch.full_like(y, NULL_CLASS))
    return v_null + w * (v_class - v_null)


@torch.no_grad()
def euler_sample(model, noise, y, k, w=None, path=None):
    """Walk from pure noise (t = 1) to a doodle (t = 0) in k equal Euler steps, t_i = 1 - i/k.

    noise: a doodles.SeededNoise; one draw, the starting z (so one seed gives one doodle).
    path: if a list is given, the state after every step is appended to it.
    """
    z = noise.draw()
    for i in range(k):
        t, t_next = 1 - i / k, 1 - (i + 1) / k
        z = z - (t - t_next) * guided_velocity(model, z, t, y, w)
        if path is not None:
            path.append(z)
    return z
