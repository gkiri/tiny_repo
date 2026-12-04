/*
 * samplers.ts - the ways back from noise to a doodle, in TypeScript: training/tiny_diffusion/flow.py and ddpm.py.
 *
 *   DoodleFlow       Euler: z <- z - (t - t_next)·v, from t = 1 to t = 0 in K equal steps          flow.euler_sample
 *   DoodleDiffusion  DDIM (η = 0): freeze both guesses, turn the two dials to the next level         ddpm.ddim_sample
 *                    ancestral (η = 1): denoise, then re-noise a little less, partly fresh noise     ddpm.ancestral_sample
 *                    inpainting: every step, noise the known half to the new level and paste it      ddpm.inpaint
 *   both             classifier-free guidance: ask without the class and with it, then stretch:
 *                    answer = a∅ + w·(a_c - a∅)
 *
 * Every random number comes from noise.ts's PCG32, one stream per image, in the order each Python sampler states,
 * so one seed gives one doodle in PyTorch, here and on a Pi. Each picture is 784 float32 pixels in -1..1.
 * The elementwise steps follow torch's float32 arithmetic: each multiply and add is rounded to float32 (Math.fround;
 * a product or sum of two float32 values is exact in a double, so one fround is torch's own rounding).
 * Gate: tools/track1/check-tg-engine.mjs dit, against PyTorch on both pins.
 */
import { PCG32, floatNormals } from './noise.ts';
import { IMAGE, NULL_CLASS, forward, type DitWeights } from './dit.ts';

const PIXELS = IMAGE * IMAGE;
const f32 = Math.fround;

/** One image's sampling noise (doodles.SeededNoise for one seed): each draw is the stream's next 784 centred normals. */
export class SeededNoise {
  private readonly stream: PCG32;
  constructor(seed: number) {
    this.stream = new PCG32(seed);
  }
  draw(): Float32Array {
    return floatNormals(this.stream, PIXELS);
  }
}

/** Called after every step with the step's index, the new picture and the net's (guided) answer at that step. */
export type OnStep = (step: number, z: Float32Array, answer: Float32Array) => void;

/** a·x + b·y in float32, torch's order: (a·x) + (b·y). a and b are numbers (cast to float32), x and y pictures. */
function blend2(a: number, x: Float32Array, b: number, y: Float32Array): Float32Array {
  const fa = f32(a), fb = f32(b);
  return x.map((xi, i) => f32(f32(fa * xi) + f32(fb * y[i]!)));
}

/** The net's answer with classifier-free guidance: a∅ + w·(a_c - a∅). w = null asks once, with the class only. */
export function guided(net: DitWeights, z: Float32Array, t: number, y: number, w: number | null): Float32Array {
  const withClass = forward(net, z, t, y);
  if (w === null) return withClass;
  const without = forward(net, z, t, NULL_CLASS);
  const fw = f32(w);
  return without.map((a0, i) => f32(a0 + f32(fw * f32(withClass[i]! - a0))));
}

// ---------------------------------------------------------------------------------------------------------- DoodleFlow

/** flow.euler_sample: K equal Euler steps, t_i = 1 - i/K, from one draw of noise (one seed, one doodle). */
export function eulerSample(net: DitWeights, noise: SeededNoise, y: number, k: number, w: number | null = null, onStep?: OnStep): Float32Array {
  let z = noise.draw();
  for (let i = 0; i < k; i++) {
    const t = 1 - i / k, tNext = 1 - (i + 1) / k;
    const v = guided(net, z, f32(t), y, w);
    const dt = f32(t - tNext);
    z = z.map((zi, j) => f32(zi - f32(dt * v[j]!)));
    onStep?.(i, z, v);
  }
  return z;
}

// ----------------------------------------------------------------------------------------------- DoodleDiffusion's dials

export const T = 1000;

/** x = m · 2^e exactly (m a signed integer), for a finite float64. */
function float64Parts(x: number): [bigint, number] {
  const v = new DataView(new ArrayBuffer(8));
  v.setFloat64(0, x);
  const hi = v.getUint32(0), lo = v.getUint32(4), exp = (hi >>> 20) & 0x7ff;
  let m = (BigInt(hi & 0xfffff) << 32n) | BigInt(lo);
  if (exp) m |= 1n << 52n;
  return [hi >>> 31 ? -m : m, (exp || 1) - 1075];
}

/** C's fma(a, b, c): a·b + c computed exactly, rounded once to float64 (nearest, ties to even; normal range). */
function fma(a: number, b: number, c: number): number {
  const [ma, ea] = float64Parts(a), [mb, eb] = float64Parts(b), [mc, ec] = float64Parts(c);
  const mp = ma * mb, ep = ea + eb;
  if (mp === 0n) return c;
  if (mc === 0n) return Number(mp) * 2 ** ep;
  const k = Math.min(ep, ec);
  return Number((mp << BigInt(ep - k)) + (mc << BigInt(ec - k))) * 2 ** k;
}

/**
 * torch.linspace(start, end, steps) in float64, as torch's CPU kernel computes it: the first half counts up from
 * start, the second down from end, and each entry is one fused multiply-add (the kernel is compiled with FMA
 * contraction), so `start + step * i` and `end - step * (steps - i - 1)` are each rounded once, not twice.
 * The plain two-rounding form differs from torch in 216 of the 1,000 β (163 of the 1,001 ᾱ; RN1, s01_chain.json).
 */
function linspace(start: number, end: number, steps: number): Float64Array {
  const step = (end - start) / (steps - 1);
  const halfway = Math.floor(steps / 2);
  return Float64Array.from({ length: steps }, (_, i) => (i < halfway ? fma(step, i, start) : fma(-step, steps - i - 1, end)));
}

/** ddpm.ALPHA_BAR: ᾱ_0 = 1, then the running product of (1 - β_t), with β rising linearly from 1e-4 to 0.02; byte-equal to torch's. */
export const ALPHA_BAR: Float64Array = (() => {
  const betas = linspace(1e-4, 0.02, T);
  const out = new Float64Array(T + 1);
  out[0] = 1;
  for (let t = 1; t <= T; t++) out[t] = out[t - 1]! * (1 - betas[t - 1]!);
  return out;
})();

/** ddpm.dials: at step t, a = √ᾱ_t (the signal kept) and σ = √(1 - ᾱ_t) (the noise added). */
export function dials(t: number): { a: number; sigma: number } {
  return { a: Math.sqrt(ALPHA_BAR[t]!), sigma: Math.sqrt(1 - ALPHA_BAR[t]!) };
}

/** ddpm.respace: K evenly spaced integer steps from T down to 0 (K = 4: 1000, 750, 500, 250, 0). */
export function respace(k: number): number[] {
  return Array.from({ length: k + 1 }, (_, i) => T - Math.floor((i * T) / k));
}

/** ddpm.x0_from_eps: subtract the guess, x̂0 = (z - σ·ε̂) / a. */
export function x0FromEps(z: Float32Array, epsHat: Float32Array, a: number, sigma: number): Float32Array {
  const fa = f32(a), fs = f32(sigma);
  return z.map((zi, i) => f32(f32(zi - f32(fs * epsHat[i]!)) / fa));
}

/** ddpm.q_sample: the jump from the clean doodle straight to step t, a_t·x0 + σ_t·ε. */
export function qSample(x0: Float32Array, t: number, eps: Float32Array): Float32Array {
  const { a, sigma } = dials(t);
  return blend2(a, x0, sigma, eps);
}

/** The net's (guided) noise guess at integer step t: the net reads time as t / T. */
function guessNoise(net: DitWeights, z: Float32Array, t: number, y: number, w: number | null): Float32Array {
  return guided(net, z, f32(t / T), y, w);
}

/**
 * ddpm.ancestral_step, from step t down to s < t: rebuild z_s from x̂0 with the noise level s needs, σ_s, a share of it
 * fresh and the rest the old guess. η = 1 is DDPM's share; η = 0 takes none, which is DDIM.
 */
export function ancestralStep(x0Hat: Float32Array, epsHat: Float32Array, t: number, s: number, fresh: Float32Array, eta = 1): Float32Array {
  const abT = ALPHA_BAR[t]!, abS = ALPHA_BAR[s]!;
  const freshSigma = eta * Math.sqrt(((1 - abS) / (1 - abT)) * (1 - abT / abS));
  const keptSigma = Math.sqrt(1 - abS - freshSigma ** 2); // the rest of σ_s, so the powers add up to 1 - ᾱ_s
  const kept = blend2(Math.sqrt(abS), x0Hat, keptSigma, epsHat);
  const ff = f32(freshSigma);
  return kept.map((v, i) => f32(v + f32(ff * fresh[i]!)));
}

/** ddpm.jump_up: the chain run forward from step s up to step t > s in one jump (RePaint's way back up). */
export function jumpUp(z: Float32Array, s: number, t: number, fresh: Float32Array): Float32Array {
  const kept = ALPHA_BAR[t]! / ALPHA_BAR[s]!;
  return blend2(Math.sqrt(kept), z, Math.sqrt(1 - kept), fresh);
}

// ------------------------------------------------------------------------------------------------- the three ways back

/** ddpm.ddim_sample: deterministic DDIM in K respaced steps. Noise: one draw, the start, then none. */
export function ddimSample(net: DitWeights, noise: SeededNoise, y: number, k: number, w: number | null = null, onStep?: OnStep): Float32Array {
  let z = noise.draw();
  const steps = respace(k);
  for (let i = 0; i < k; i++) {
    const t = steps[i]!, s = steps[i + 1]!;
    const epsHat = guessNoise(net, z, t, y, w);
    const { a, sigma } = dials(t);
    const next = dials(s);
    z = blend2(next.a, x0FromEps(z, epsHat, a, sigma), next.sigma, epsHat); // ddpm.ddim_step
    onStep?.(i, z, epsHat);
  }
  return z;
}

/**
 * One start, other fresh draws (S1 ruling 7; Q7's SplitNoise(start_seed, fresh_seed); measure/s05_jiggle.py's split):
 * the first draw is the start z_T, startSeed's first draw; every later draw is freshSeed's stream read in order from
 * its first draw, one a step (the last too). Passed to ancestralSample, eight fresh seeds give eight endings from one
 * start. Golden: RN4's endings (records/s05/s05_jiggle.json), pixel for pixel.
 */
export class SplitNoise extends SeededNoise {
  private readonly fresh: SeededNoise;
  private started = false;
  constructor(startSeed: number, freshSeed: number) {
    super(startSeed);
    this.fresh = new SeededNoise(freshSeed);
  }
  override draw(): Float32Array {
    if (this.started) return this.fresh.draw();
    this.started = true;
    return super.draw();
  }
}

/** ddpm.ancestral_sample: K respaced steps. Noise: the start, then one fresh draw per step (the last one too). */
export function ancestralSample(net: DitWeights, noise: SeededNoise, y: number, k: number, w: number | null = null, eta = 1, onStep?: OnStep): Float32Array {
  let z = noise.draw();
  const steps = respace(k);
  for (let i = 0; i < k; i++) {
    const t = steps[i]!, s = steps[i + 1]!;
    const epsHat = guessNoise(net, z, t, y, w);
    const { a, sigma } = dials(t);
    z = ancestralStep(x0FromEps(z, epsHat, a, sigma), epsHat, t, s, noise.draw(), eta);
    onStep?.(i, z, epsHat);
  }
  return z;
}

/** Where the mask is set, `known`; elsewhere, `drawn` (torch.where). */
function paste(mask: Uint8Array, known: Float32Array, drawn: Float32Array): Float32Array {
  return drawn.map((v, i) => (mask[i] ? known[i]! : v));
}

export interface InpaintOptions { resample?: number; w?: number | null; eta?: number; cleanPaste?: boolean; onStep?: OnStep }

/**
 * ddpm.inpaint: keep `known` where `mask` is 1 and draw the rest (S7, S8). Each step down is an ancestral step for the
 * whole picture; then the known half, noised to the new level, is pasted over it. `resample` redoes each step (but the
 * last) that many more times, jumping back up first (RePaint). cleanPaste pastes the clean known half instead.
 * Noise, per step and per attempt: the jump-up draw (redos only), the ancestral fresh draw, the known half's draw.
 * The known half of the result is `known`, bit for bit.
 */
export function inpaint(net: DitWeights, noise: SeededNoise, known: Float32Array, mask: Uint8Array, y: number, k: number, opts: InpaintOptions = {}): Float32Array {
  const { resample = 0, w = null, eta = 1, cleanPaste = false, onStep } = opts;
  let z = noise.draw();
  const steps = respace(k);
  for (let i = 0; i < k; i++) {
    const t = steps[i]!, s = steps[i + 1]!;
    const redos = s > 0 ? resample : 0; // the last step lands on clean pixels: nothing to harmonise after it
    let epsHat: Float32Array = new Float32Array(PIXELS);
    for (let attempt = 0; attempt <= redos; attempt++) {
      if (attempt > 0) z = jumpUp(z, s, t, noise.draw());
      epsHat = guessNoise(net, z, t, y, w);
      const { a, sigma } = dials(t);
      const drawn = ancestralStep(x0FromEps(z, epsHat, a, sigma), epsHat, t, s, noise.draw(), eta);
      const noised = qSample(known, s, noise.draw());
      z = paste(mask, cleanPaste ? known : noised, drawn);
    }
    onStep?.(i, z, epsHat);
  }
  return paste(mask, known, z); // level 0 is clean: the known half exactly as it was given
}

/** doodles.half_mask: [H]'s mask, 1 where the doodle is known (columns 0..13), 784 values. */
export function halfMask(columns = 14): Uint8Array {
  return Uint8Array.from({ length: PIXELS }, (_, i) => (i % IMAGE < columns ? 1 : 0));
}

/** doodles.to_pixels: -1..1 -> 0..255, clamped and rounded (a drawn doodle can overshoot). Half-way rounds to even, as torch. */
export function toPixels(z: Float32Array): Uint8Array {
  return Uint8Array.from(z, (v) => {
    const x = f32(f32(Math.min(1, Math.max(-1, v)) + 1) * 127.5);
    const r = Math.round(x);
    return r - x === 0.5 && r % 2 === 1 ? r - 1 : r;
  });
}
