/*
 * dit.ts - the doodle transformer that denoises (Z3, Z4), in TypeScript: training/tiny_diffusion/dit.py's forward pass.
 *
 * One net, two products: DoodleFlow (doodleflow@7e0b4218) answers an arrow, DoodleDiffusion (doodlediffusion@c65f74ff)
 * answers the noise. Both are this net with their own weights. The pass, stage by stage (read dit.py beside it):
 *
 *   condition  c = time_mlp(time_embedding(t)) + class_embedding[y]               [64]
 *   tokens     x = patch_embedding(patchify(z)) + positions                       [49, 64]
 *   4 blocks   x += gate1 · attention(rms(x)·(1 + scale1) + shift1)               adaLN-zero: six vectors from c
 *              x += gate2 · mlp(rms(x)·(1 + scale2) + shift2)                     MLP 64 -> 256 -> 64, ReLU²
 *   answer     unpatchify(final(rms(x)·(1 + scale) + shift))                      [784], one picture
 *
 * Attention has 4 heads of width 16, unmasked, with qk-RMSNorm, scores scaled by 1/√16. RMSNorm's eps is 1e-6.
 *
 * Arithmetic, as Tiny ViT's Lab engine: every stage is stored as float32 (Float32Array), every dot product and every
 * mean accumulates in a JavaScript number (float64). The time features follow torch's float32 steps (Math.fround at
 * each one), because t·1000 reaches 1000 and float32's rounding there is part of the model.
 * Gate: tools/track1/check-tg-engine.mjs dit, every stage within 2e-4 of PyTorch on both pins.
 *
 * Weights: src/specimen/tiny-generate/data/<pin>-weights.json (training/tiny_diffusion/goldens/export_dit_goldens.py,
 * the pins' EMA tensors under their state_dict names, float32 little-endian in base64). Plain erasable TypeScript.
 */

export const IMAGE = 28, PATCH = 4, GRID = 7, TOKENS = 49, PATCH_WIDTH = 16;
export const WIDTH = 64, DEPTH = 4, HEADS = 4, HEAD_WIDTH = 16, MLP_WIDTH = 256;
export const NUM_CLASSES = 10;
export const NULL_CLASS = NUM_CLASSES; // row 10 of the class table: "no class", the answer guidance compares against
const RMS_EPS = 1e-6;
const MAX_PERIOD = 10000;
const f32 = Math.fround;

// ------------------------------------------------------------------------------------------------------------ weights

/** One nn.Linear: weight [outDim, inDim] row-major (torch's layout) and bias [outDim]. */
export interface Linear { inDim: number; outDim: number; weight: Float32Array; bias: Float32Array }

export interface BlockWeights {
  modulation: Linear; // 64 -> 384: scale1, shift1, gate1, scale2, shift2, gate2
  qkv: Linear; // 64 -> 192: queries, keys, values
  qNorm: Float32Array; kNorm: Float32Array; // [16] each: qk-RMSNorm's gains
  out: Linear; // 64 -> 64
  mlpIn: Linear; mlpOut: Linear; // 64 -> 256 -> 64
}

export interface DitWeights {
  model: string; // e.g. "doodleflow@7e0b4218"
  method: 'flow' | 'ddpm';
  patchEmbedding: Linear; // 16 -> 64
  timeIn: Linear; timeOut: Linear; // time_mlp: 64 -> 64, SiLU, 64 -> 64
  classEmbedding: Float32Array; // [11, 64]
  blocks: BlockWeights[];
  finalModulation: Linear; // 64 -> 128: scale, shift
  final: Linear; // 64 -> 16
}

/** <pin>-weights.json as written: tensors under their state_dict names, float32 little-endian bytes in base64. */
export interface DitWeightsFile {
  model: string; method: 'flow' | 'ddpm'; sha256?: string;
  tensors: Record<string, { shape: number[]; data: string }>;
}

function fromBase64(s: string): Uint8Array {
  if (typeof atob === 'function') return Uint8Array.from(atob(s), (ch) => ch.charCodeAt(0));
  return new Uint8Array((globalThis as unknown as { Buffer: { from(s: string, e: string): Uint8Array } }).Buffer.from(s, 'base64'));
}

/** Little-endian float32 bytes in base64 -> Float32Array. */
export function f32FromBase64(s: string): Float32Array {
  const bytes = fromBase64(s);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return Float32Array.from({ length: bytes.byteLength / 4 }, (_, i) => view.getFloat32(i * 4, true));
}

/** The pin's tensors as the pass reads them. A tensor of the wrong size stops the decode here, not deep in the pass. */
export function decodeWeights(json: DitWeightsFile | string): DitWeights {
  const file: DitWeightsFile = typeof json === 'string' ? (JSON.parse(json) as DitWeightsFile) : json;
  const tensor = (name: string, size: number): Float32Array => {
    const entry = file.tensors[name];
    if (!entry) throw new Error(`${file.model}: no tensor ${name}`);
    const data = f32FromBase64(entry.data);
    if (data.length !== size) throw new Error(`${name}: ${data.length} values, expected ${size}`);
    return data;
  };
  const linear = (name: string, inDim: number, outDim: number): Linear => ({
    inDim, outDim, weight: tensor(`${name}.weight`, inDim * outDim), bias: tensor(`${name}.bias`, outDim),
  });
  const block = (i: number): BlockWeights => ({
    modulation: linear(`blocks.${i}.modulation.1`, WIDTH, 6 * WIDTH),
    qkv: linear(`blocks.${i}.attention.qkv`, WIDTH, 3 * WIDTH),
    qNorm: tensor(`blocks.${i}.attention.q_norm.weight`, HEAD_WIDTH),
    kNorm: tensor(`blocks.${i}.attention.k_norm.weight`, HEAD_WIDTH),
    out: linear(`blocks.${i}.attention.out`, WIDTH, WIDTH),
    mlpIn: linear(`blocks.${i}.mlp.0`, WIDTH, MLP_WIDTH),
    mlpOut: linear(`blocks.${i}.mlp.2`, MLP_WIDTH, WIDTH),
  });
  return {
    model: file.model, method: file.method,
    patchEmbedding: linear('patch_embedding', PATCH_WIDTH, WIDTH),
    timeIn: linear('time_mlp.0', WIDTH, WIDTH), timeOut: linear('time_mlp.2', WIDTH, WIDTH),
    classEmbedding: tensor('class_embedding.weight', (NUM_CLASSES + 1) * WIDTH),
    blocks: Array.from({ length: DEPTH }, (_, i) => block(i)),
    finalModulation: linear('final_modulation.1', WIDTH, 2 * WIDTH),
    final: linear('final', WIDTH, PATCH_WIDTH),
  };
}

// ------------------------------------------------------------------------------------------------------------ kernels

/** rows [n, inDim] · Wᵀ + b -> [n, outDim] (nn.Linear). Each dot product is summed in a float64. */
export function linear(layer: Linear, rows: Float32Array, n: number): Float32Array {
  const { inDim, outDim, weight, bias } = layer;
  const out = new Float32Array(n * outDim);
  for (let r = 0; r < n; r++) {
    for (let o = 0; o < outDim; o++) {
      let sum = bias[o]!;
      for (let i = 0; i < inDim; i++) sum += weight[o * inDim + i]! * rows[r * inDim + i]!;
      out[r * outDim + o] = sum;
    }
  }
  return out;
}

/** RMSNorm over each row of width `dim`: divide by √(mean of squares + eps), then (if given) times the gain. */
export function rmsNorm(x: Float32Array, n: number, dim: number, gain: Float32Array | null = null): Float32Array {
  const out = new Float32Array(n * dim);
  for (let r = 0; r < n; r++) {
    let squares = 0;
    for (let i = 0; i < dim; i++) squares += x[r * dim + i]! ** 2;
    const inv = 1 / Math.sqrt(squares / dim + RMS_EPS);
    for (let i = 0; i < dim; i++) out[r * dim + i] = x[r * dim + i]! * inv * (gain ? gain[i]! : 1);
  }
  return out;
}

const silu = (a: number): number => a / (1 + Math.exp(-a));

/** A vector's slice [from, from + WIDTH): one of the modulation's six (or the final's two) vectors. */
const part = (v: Float32Array, k: number): Float32Array => v.subarray(k * WIDTH, (k + 1) * WIDTH);

/** adaLN: every token, normalised, times (1 + scale), plus shift (per channel). */
function modulate(x: Float32Array, scale: Float32Array, shift: Float32Array): Float32Array {
  const normed = rmsNorm(x, TOKENS, WIDTH);
  return normed.map((v, j) => v * (1 + scale[j % WIDTH]!) + shift[j % WIDTH]!);
}

/** x + gate · branch, per channel (the residual add with adaLN-zero's gate). */
function gatedAdd(x: Float32Array, gate: Float32Array, branch: Float32Array): Float32Array {
  return x.map((v, j) => v + gate[j % WIDTH]! * branch[j]!);
}

// ------------------------------------------------------------------------------------------------- where and when

/** patchify: 784 pixels -> [49, 16], patches row by row, each patch's 16 pixels row by row (dit.patchify, 1 channel). */
export function patchify(pixels: Float32Array): Float32Array {
  const out = new Float32Array(TOKENS * PATCH_WIDTH);
  for (let r = 0; r < GRID; r++) {
    for (let c = 0; c < GRID; c++) {
      for (let py = 0; py < PATCH; py++) {
        for (let px = 0; px < PATCH; px++) {
          out[(r * GRID + c) * PATCH_WIDTH + py * PATCH + px] = pixels[(r * PATCH + py) * IMAGE + c * PATCH + px]!;
        }
      }
    }
  }
  return out;
}

/** unpatchify: patchify's exact inverse, [49, 16] -> 784 pixels. */
export function unpatchify(patches: Float32Array): Float32Array {
  const out = new Float32Array(IMAGE * IMAGE);
  for (let r = 0; r < GRID; r++) {
    for (let c = 0; c < GRID; c++) {
      for (let py = 0; py < PATCH; py++) {
        for (let px = 0; px < PATCH; px++) {
          out[(r * PATCH + py) * IMAGE + c * PATCH + px] = patches[(r * GRID + c) * PATCH_WIDTH + py * PATCH + px]!;
        }
      }
    }
  }
  return out;
}

/**
 * dit.sincos_positions: [49, 64], fixed. Channels 0..31 say the row, 32..63 the column; each half is 16 sines then
 * 16 cosines at frequencies 1/10000^(k/16). Computed in float64, stored as float32 (as torch does).
 */
export function sincosPositions(): Float32Array {
  const quarter = WIDTH / 4;
  const omega = Array.from({ length: quarter }, (_, k) => 1 / MAX_PERIOD ** (k / quarter));
  const out = new Float32Array(TOKENS * WIDTH);
  for (let token = 0; token < TOKENS; token++) {
    const coords = [Math.floor(token / GRID), token % GRID]; // row, then column
    coords.forEach((position, half) => {
      for (let k = 0; k < quarter; k++) {
        const angle = position * omega[k]!;
        out[token * WIDTH + half * 2 * quarter + k] = Math.sin(angle);
        out[token * WIDTH + half * 2 * quarter + quarter + k] = Math.cos(angle);
      }
    });
  }
  return out;
}

const POSITIONS = sincosPositions();

/** The time features' 32 frequencies, exp(-ln(10000)·k/32), in torch's float32 steps. */
export function timeFrequencies(): Float32Array {
  const half = WIDTH / 2;
  const logPeriod = f32(-Math.log(MAX_PERIOD));
  return Float32Array.from({ length: half }, (_, k) => Math.exp(f32(f32(logPeriod * k) / half)));
}

const FREQS = timeFrequencies();

/** dit.time_embedding: t in [0, 1] (1 = pure noise) -> [64], cosines then sines of t·1000 at the 32 frequencies. */
export function timeEmbedding(t: number): Float32Array {
  const half = WIDTH / 2;
  const out = new Float32Array(WIDTH);
  for (let k = 0; k < half; k++) {
    const angle = f32(f32(f32(t) * FREQS[k]!) * 1000);
    out[k] = Math.cos(angle);
    out[half + k] = Math.sin(angle);
  }
  return out;
}

/** The condition: one vector that says when (t) and what (y). y = NULL_CLASS asks without a class. */
export function condition(w: DitWeights, t: number, y: number): Float32Array {
  const hidden = linear(w.timeIn, timeEmbedding(t), 1).map(silu);
  const time = linear(w.timeOut, hidden, 1);
  return time.map((v, j) => v + w.classEmbedding[y * WIDTH + j]!);
}

// ------------------------------------------------------------------------------------------------------- one block

/** One head's attention over the 49 tokens: softmax(q·kᵀ/√16)·v. q, k, v are [49, 16]. Returns [49, 16]. */
function attendOneHead(q: Float32Array, k: Float32Array, v: Float32Array): Float32Array {
  const out = new Float32Array(TOKENS * HEAD_WIDTH);
  const scores = new Float64Array(TOKENS);
  const scale = 1 / Math.sqrt(HEAD_WIDTH);
  for (let i = 0; i < TOKENS; i++) {
    let max = -Infinity;
    for (let j = 0; j < TOKENS; j++) {
      let dot = 0;
      for (let d = 0; d < HEAD_WIDTH; d++) dot += q[i * HEAD_WIDTH + d]! * k[j * HEAD_WIDTH + d]!;
      scores[j] = f32(dot) * scale;
      max = Math.max(max, scores[j]!);
    }
    let sum = 0;
    for (let j = 0; j < TOKENS; j++) sum += (scores[j] = Math.exp(scores[j]! - max));
    for (let d = 0; d < HEAD_WIDTH; d++) {
      let mixed = 0;
      for (let j = 0; j < TOKENS; j++) mixed += (scores[j]! / sum) * v[j * HEAD_WIDTH + d]!;
      out[i * HEAD_WIDTH + d] = mixed;
    }
  }
  return out;
}

/** Columns [from, from + 16) of every token of a [49, 192] qkv table: one head's queries, keys or values. */
function headSlice(qkv: Float32Array, from: number): Float32Array {
  const out = new Float32Array(TOKENS * HEAD_WIDTH);
  for (let i = 0; i < TOKENS; i++) out.set(qkv.subarray(i * 3 * WIDTH + from, i * 3 * WIDTH + from + HEAD_WIDTH), i * HEAD_WIDTH);
  return out;
}

/** dit.Attention: queries, keys and values, qk-RMSNorm per head, four heads side by side, then the output layer. */
export function attention(b: BlockWeights, x: Float32Array): Float32Array {
  const qkv = linear(b.qkv, x, TOKENS);
  const heads = new Float32Array(TOKENS * WIDTH);
  for (let h = 0; h < HEADS; h++) {
    const q = rmsNorm(headSlice(qkv, h * HEAD_WIDTH), TOKENS, HEAD_WIDTH, b.qNorm);
    const k = rmsNorm(headSlice(qkv, WIDTH + h * HEAD_WIDTH), TOKENS, HEAD_WIDTH, b.kNorm);
    const v = headSlice(qkv, 2 * WIDTH + h * HEAD_WIDTH);
    const mixed = attendOneHead(q, k, v);
    for (let i = 0; i < TOKENS; i++) heads.set(mixed.subarray(i * HEAD_WIDTH, (i + 1) * HEAD_WIDTH), i * WIDTH + h * HEAD_WIDTH);
  }
  return linear(b.out, heads, TOKENS);
}

/** The block's MLP: 64 -> 256, ReLU², 256 -> 64. */
export function mlp(b: BlockWeights, x: Float32Array): Float32Array {
  const hidden = linear(b.mlpIn, x, TOKENS).map((a) => (a > 0 ? a * a : 0));
  return linear(b.mlpOut, hidden, TOKENS);
}

/** dit.AdaLNZeroBlock: from c, six vectors; then the gated attention branch and the gated MLP branch. */
export function block(b: BlockWeights, x: Float32Array, c: Float32Array): Float32Array {
  const six = linear(b.modulation, c.map(silu), 1); // scale1, shift1, gate1, scale2, shift2, gate2
  const afterAttention = gatedAdd(x, part(six, 2), attention(b, modulate(x, part(six, 0), part(six, 1))));
  return gatedAdd(afterAttention, part(six, 5), mlp(b, modulate(afterAttention, part(six, 3), part(six, 4))));
}

// --------------------------------------------------------------------------------------------------- the whole pass

/** Every stage of one pass: the condition, the tokens in, each block's output, and the answer (a picture). */
export interface DitTrace { condition: Float32Array; tokens: Float32Array; blocks: Float32Array[]; answer: Float32Array }

/** One pass with every stage kept. z: 784 pixels (one noisy doodle); t in [0, 1], 1 = pure noise; y a class or NULL_CLASS. */
export function forwardTrace(w: DitWeights, z: Float32Array, t: number, y: number): DitTrace {
  const c = condition(w, t, y);
  const tokens = linear(w.patchEmbedding, patchify(z), TOKENS).map((v, j) => v + POSITIONS[j]!);
  const blocks: Float32Array[] = [];
  let x: Float32Array = tokens;
  for (const b of w.blocks) blocks.push((x = block(b, x, c)));
  const two = linear(w.finalModulation, c.map(silu), 1); // scale, shift
  const answer = unpatchify(linear(w.final, modulate(x, part(two, 0), part(two, 1)), TOKENS));
  return { condition: c, tokens, blocks, answer };
}

/** The net's answer for one doodle: an arrow (DoodleFlow) or a noise guess (DoodleDiffusion), 784 pixels. */
export function forward(w: DitWeights, z: Float32Array, t: number, y: number): Float32Array {
  return forwardTrace(w, z, t, y).answer;
}

/** dit.multiply_adds: the matrix products of one pass for one image (R8: a doodle costs K × passes × this). */
export function multiplyAdds(): number {
  const n = TOKENS, d = WIDTH, p = PATCH_WIDTH;
  const block = d * 6 * d // the modulation layer (once per image)
    + n * d * 3 * d // queries, keys and values
    + 2 * n * n * d // scores, then mixing the values (all heads together)
    + n * d * d // the attention's output layer
    + 2 * n * d * MLP_WIDTH; // the MLP's two layers
  return n * p * d + 2 * d * d + DEPTH * block + d * 2 * d + n * d * p;
}
