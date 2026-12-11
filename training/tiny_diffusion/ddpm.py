"""ddpm.py - DoodleDiffusion: the noise chain, the noise guess, and the ways back (S1-S8).

Time follows DDPM's code: step t counts up from 0 (the clean doodle) to T = 1000 (almost pure noise).

  one step of the chain  z_t = √(1 - β_t)·z_{t-1} + √β_t·ε       shrink a little, add a little noise
  the jump               z_t = a_t·x0 + σ_t·ε, with a_t = √ᾱ_t, σ_t = √(1 - ᾱ_t), ᾱ_t = (1 - β_1)···(1 - β_t)
                         a² + σ² = 1, so (signal, noise) walks an arc. The jump has the chain's distribution
                         at step t, not its path: one ε held across t is not the chain.
  training               guess the noise: ‖ε - ε̂(z_t, t)‖²
  subtract the guess     x̂0 = (z_t - σ_t·ε̂) / a_t, exact for any guess
  the ways back          DDIM (η = 0): freeze both guesses, turn the two dials to the next level
                         ancestral (η = 1): denoise, then re-noise a little less, partly with fresh noise
  guidance               ε̂ = ε̂∅ + w·(ε̂_c - ε̂∅)
  inpainting             at every step, noise the known half to the current level and paste it (RePaint)

The schedule is DDPM's own: β rises linearly from 1e-4 to 0.02 over T = 1000 steps (Ho et al. 2020). It is
also the schedule of google/ddpm-cifar10-32, the real model S9-S13 open, so the learner meets one ᾱ table
twice. Doodles never walk all 1000 steps back: the samplers take K evenly spaced steps (respace).

The net reads time as t / T, so in both products its input 1 means pure noise (dit.time_embedding).
Nothing is clipped: x̂0 is used as the net gives it (clipping would break "DDIM = Euler", Z6).
All sampling noise comes from a doodles.SeededNoise; each sampler states the order of its draws.
"""
import math

import torch
import torch.nn.functional as F

from dit import NULL_CLASS, drop_labels

T = 1000
BETAS = torch.cat([torch.zeros(1, dtype=torch.float64),  # β_0 = 0: step 0 is the clean doodle
                   torch.linspace(1e-4, 0.02, T, dtype=torch.float64)])  # β_1 ... β_T
ALPHA_BAR = torch.cumprod(1 - BETAS, dim=0)  # ᾱ_0 = 1, ᾱ_1, ..., ᾱ_T: the signal's share of the power


def dials(t):
    """The two dials at step t: a = √ᾱ_t, the signal kept, and σ = √(1 - ᾱ_t), the noise added.

    t is an int (two numbers back) or a [B] tensor of steps (two [B, 1, 1, 1] tensors back).
    """
    if torch.is_tensor(t):
        alpha_bar = ALPHA_BAR.to(t.device)[t].view(-1, 1, 1, 1)
        return alpha_bar.sqrt().float(), (1 - alpha_bar).sqrt().float()
    alpha_bar = ALPHA_BAR[t].item()
    return math.sqrt(alpha_bar), math.sqrt(1 - alpha_bar)


def chain_step(z_prev, t, eps):
    """One link of the chain, step t - 1 -> t: shrink the signal a little, add a little noise."""
    beta = BETAS[t].item()
    return math.sqrt(1 - beta) * z_prev + math.sqrt(beta) * eps


def q_sample(x0, t, eps):
    """The jump: from the clean doodle straight to step t, z_t = a_t·x0 + σ_t·ε."""
    a, sigma = dials(t)
    return a * x0 + sigma * eps


def ddpm_loss(model, x0, y, generator=None, p_drop=0.1):
    """One batch of the ε objective. Random draws, in order: label dropout, t, ε.

    Next to flow_loss, three lines differ: the time (here a uniform step), the blend (here the jump on the
    arc) and the target (here the noise itself). The net, the labels and the squared error are the same.
    """
    y = drop_labels(y, p_drop, generator)
    t = torch.randint(1, T + 1, (x0.shape[0],), generator=generator, device=x0.device)  # the time: a uniform step
    eps = torch.randn(x0.shape, generator=generator, device=x0.device)
    zt = q_sample(x0, t, eps)  # the blend: the jump on the arc
    target = eps  # the target: the noise
    return F.mse_loss(model(zt, t / T, y), target)


# --- three names for one guess (Z6's dictionary, the diffusion side); a and σ from dials ----------------------------

def x0_from_eps(z, eps_hat, a, sigma):
    """Subtract the guess: x̂0 = (z - σ·ε̂) / a. A perfect guess gives back x0 exactly."""
    return (z - sigma * eps_hat) / a


def eps_from_x0(z, x0_hat, a, sigma):
    """The other way round: ε̂ = (z - a·x̂0) / σ."""
    return (z - a * x0_hat) / sigma


def diffusion_v(x0, eps, a, sigma):
    """Diffusion's v-prediction, v = a·ε - σ·x0 (Salimans and Ho, 2022): the velocity along the arc, per unit
    of angle. Not flow's arrow ε - x0 (flow.arrow), the velocity along a straight line."""
    return a * eps - sigma * x0


def x0_from_v(z, v, a, sigma):
    """x0 = a·z - σ·v (true because a² + σ² = 1)."""
    return a * z - sigma * v


def eps_from_v(z, v, a, sigma):
    """ε = σ·z + a·v (true because a² + σ² = 1)."""
    return sigma * z + a * v


# --- the net's guess, with and without the class ------------------------------------------------------------------------

def predict_eps(model, z, t, y):
    """The net's noise guess at step t (an int), for a batch."""
    steps = torch.full((z.shape[0],), t, device=z.device)
    return model(z, steps / T, y)


def guided_eps(model, z, t, y, w=None):
    """Classifier-free guidance on ε: ε̂∅ + w·(ε̂_c - ε̂∅). w = None asks once, with the class only."""
    eps_class = predict_eps(model, z, t, y)
    if w is None:
        return eps_class
    eps_null = predict_eps(model, z, t, torch.full_like(y, NULL_CLASS))
    return eps_null + w * (eps_class - eps_null)


# --- one step back, three ways ------------------------------------------------------------------------------------------

def respace(k):
    """K evenly spaced steps from T down to 0, in integers: K = 4 gives [1000, 750, 500, 250, 0]."""
    return [T - (i * T) // k for i in range(k + 1)]


def ddim_step(x0_hat, eps_hat, a_next, sigma_next):
    """Deterministic DDIM (η = 0): freeze both guesses, turn the two dials to the next level."""
    return a_next * x0_hat + sigma_next * eps_hat


def ancestral_step(x0_hat, eps_hat, t, s, fresh, eta=1.0):
    """From step t down to step s < t: denoise, then re-noise a little less.

    z_s is rebuilt from the guess x̂0 with the noise level s needs, σ_s: a share of it fresh, the rest the old
    guess ε̂. eta = 1 takes DDPM's share (its posterior q(z_s | z_t, x̂0)); eta = 0 takes none, which is
    ddim_step. Values in between are S5's dial. eta must lie in [0, 1].
    """
    ab_t, ab_s = ALPHA_BAR[t].item(), ALPHA_BAR[s].item()
    fresh_sigma = eta * math.sqrt((1 - ab_s) / (1 - ab_t) * (1 - ab_t / ab_s))
    kept_sigma = math.sqrt(1 - ab_s - fresh_sigma ** 2)  # the rest of σ_s, so the powers add up to 1 - ᾱ_s
    return math.sqrt(ab_s) * x0_hat + kept_sigma * eps_hat + fresh_sigma * fresh


def jump_up(z, s, t, fresh):
    """The chain run forward from step s up to step t > s in one jump (RePaint's way back up)."""
    kept = ALPHA_BAR[t].item() / ALPHA_BAR[s].item()  # the signal's share that survives s -> t
    return math.sqrt(kept) * z + math.sqrt(1 - kept) * fresh


# --- the samplers -------------------------------------------------------------------------------------------------------

@torch.no_grad()
def ddim_sample(model, noise, y, k, w=None, path=None):
    """Deterministic DDIM in k respaced steps from T to 0.

    Noise: one draw, the start z_T (a_T is tiny, so pure noise stands in for z_T), then none.
    path: if a list is given, the state after every step is appended to it.
    """
    z = noise.draw()
    steps = respace(k)
    for t, s in zip(steps, steps[1:]):
        eps_hat = guided_eps(model, z, t, y, w)
        x0_hat = x0_from_eps(z, eps_hat, *dials(t))
        z = ddim_step(x0_hat, eps_hat, *dials(s))
        if path is not None:
            path.append(z)
    return z


@torch.no_grad()
def ancestral_sample(model, noise, y, k, w=None, eta=1.0, path=None):
    """Ancestral sampling (DDPM's when eta = 1) in k respaced steps from T to 0.

    Noise: z_T, then one fresh draw per step, the last one too (there it is multiplied by 0), so the
    position in the stream depends on k only.
    """
    z = noise.draw()
    steps = respace(k)
    for t, s in zip(steps, steps[1:]):
        eps_hat = guided_eps(model, z, t, y, w)
        x0_hat = x0_from_eps(z, eps_hat, *dials(t))
        z = ancestral_step(x0_hat, eps_hat, t, s, noise.draw(), eta)
        if path is not None:
            path.append(z)
    return z


@torch.no_grad()
def inpaint(model, noise, known, mask, y, k, resample=0, w=None, eta=1.0, clean_paste=False, path=None):
    """Finish a doodle: keep `known` where `mask` is True and draw the rest (S7, S8).

    Every step down is an ancestral step for the whole picture; then the known half, noised to the new
    level, is pasted over it, so both halves carry the same amount of noise. The net never trained on masks:
    it only sees a noisy doodle whose halves may disagree at the seam. RePaint's resampling lets them agree:
    jump back up one step and redo it, `resample` more times per step (each redo costs passes).
    clean_paste=True pastes the clean known half instead: S7's Predict, whose answer our prototype run measured.

    Noise: z_T; then for each step and each attempt at it: the jump-up draw (redos only), the fresh draw
    of the ancestral step, the draw that noises the known half (drawn even when clean_paste is on, so both
    pastes see the same stream).
    The known half of the result is `known`, bit for bit.
    """
    z = noise.draw()
    steps = respace(k)
    for t, s in zip(steps, steps[1:]):
        redos = resample if s > 0 else 0  # the last step lands on clean pixels: nothing to harmonise after it
        for attempt in range(1 + redos):
            if attempt > 0:
                z = jump_up(z, s, t, noise.draw())  # back up to level t, to try this step again
            eps_hat = guided_eps(model, z, t, y, w)
            x0_hat = x0_from_eps(z, eps_hat, *dials(t))
            drawn = ancestral_step(x0_hat, eps_hat, t, s, noise.draw(), eta)
            noised = q_sample(known, s, noise.draw())  # the known half at level s
            z = torch.where(mask, known if clean_paste else noised, drawn)
        if path is not None:
            path.append(z)
    return torch.where(mask, known, z)  # level 0 is clean (ᾱ_0 = 1): the known half as it was given
