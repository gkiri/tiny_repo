/*
 * noise.ts - the starting noise of the pico-faces engine, in TypeScript.
 *
 * Byte-equal to the upstream C (cpldcpu/pico-faces: engine/src/prng.c and the
 * noise step of engine/src/dit.c), and to training/tiny_diffusion/rfnoise.py.
 * Read rfnoise.py first: the recipe is the same, step by step.
 *
 * No dependencies. Runs in browsers and under Node 24, which strips these
 * types natively, so only erasable syntax is used (no enums, no namespaces,
 * no parameter properties).
 *
 * The 64-bit PCG state is a BigInt, and every product is wrapped with the
 * mask. The CLT sums are integers of at most 12 * 4095, exact in a double,
 * so this path never touches a float and needs no Math.fround.
 */

const MULT = 6364136223846793005n; // PCG multiplier
const INC = 1442695040888963407n; // PCG increment: the default stream, odd
const MASK64 = (1n << 64n) - 1n; // every 64-bit product is reduced mod 2^64

export class PCG32 {
  private state: bigint;

  constructor(seed: number | bigint) {
    // C: state = 0; state = INC; state += seed; state = state * MULT + INC
    const s = (INC + BigInt(seed)) & MASK64;
    this.state = (s * MULT + INC) & MASK64;
  }

  /** One raw 32-bit output (XSH-RR). Returns an unsigned value in 0 .. 2^32 - 1. */
  nextU32(): number {
    const x = this.state;
    const count = Number(x >> 59n); // the top 5 bits pick the rotation
    this.state = (x * MULT + INC) & MASK64; // advance the LCG
    const y = x ^ (x >> 18n); // xorshift, on the OLD state
    const out = Number((y >> 27n) & 0xffffffffn);
    // rotate right by count; (32 - count) & 31 keeps the shift in range
    return ((out >>> count) | (out << ((32 - count) & 31))) >>> 0;
  }

  /** The next n raw outputs (the same numbers as n calls to nextU32). */
  u32s(n: number): Uint32Array {
    const out = new Uint32Array(n);
    for (let i = 0; i < n; i++) out[i] = this.nextU32();
    return out;
  }

  /**
   * n CLT-12 normals as int32 in Q12 (sigma 4096). Each takes 12 consecutive
   * draws: sum the top 12 bits of each, then subtract 24576.
   */
  normals(n: number): Int32Array {
    const out = new Int32Array(n);
    for (let i = 0; i < n; i++) {
      let acc = 0;
      for (let j = 0; j < 12; j++) acc += this.nextU32() >>> 20;
      out[i] = acc - 24576;
    }
    return out;
  }
}

/**
 * n normals as float32, as rfnoise.float_normals: (int + 6) / 4096 when
 * centred (the doodle and smiley samplers), int / 4096 when not (the engine's
 * own numbers, scaled). A seed starts a new stream; a PCG32 continues its own.
 *
 * Centred because CLT-12 subtracts 24576 while twelve top-12-bit values
 * average 12 * 2047.5 = 24570, so the engine's normals have mean -6/4096; the
 * engine keeps its integers, and our samplers shift them by exactly 6.
 *
 * Exact, so the bits equal numpy's: int + 6 is an integer with |v| <= 24570
 * (|int| <= 24576 when not centred), below 2^24, so a float32 as it stands;
 * dividing by 4096 = 2^12 only moves the exponent. The division is exact in a
 * double, and the Float32Array store rounds nothing.
 */
export function floatNormals(rng: PCG32 | number | bigint, n: number, centred = true): Float32Array {
  const source = rng instanceof PCG32 ? rng : new PCG32(rng);
  const shift = centred ? 6 : 0;
  return Float32Array.from(source.normals(n), (v) => (v + shift) / 4096);
}

/**
 * The engine's starting latent: int16, flat, row-major [tokens][features]
 * (index = token * features + feature). Q12: 4096 is 1.0 (noise = int / 4096).
 * The clamp matches rf_sat16 in C, which stops at -32767 (not -32768). It never
 * fires here (CLT-12 stays within -24576 .. 24564); it is kept to match the C.
 */
export function initialLatent(seed: number | bigint, tokens = 64, features = 32): Int16Array {
  const z = new PCG32(seed).normals(tokens * features);
  return Int16Array.from(z, (v) => Math.max(-32767, Math.min(32767, v)));
}
