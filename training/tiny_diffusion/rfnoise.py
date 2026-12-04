"""rfnoise.py - the starting noise of the pico-faces engine, in numpy.

Byte-equal to the upstream C (cpldcpu/pico-faces: engine/src/prng.c, and the
noise step of engine/src/dit.c). One seed gives one latent everywhere: here,
in the browser Labs (noise.ts), and on the Pi.

The whole recipe, in four steps:
  1. Seed:    state = ((0 * MULT + INC) + seed) * MULT + INC      (mod 2^64)
  2. Draw:    PCG32 (XSH-RR) turns the 64-bit state into a 32-bit word.
  3. Normal:  add 12 words, keeping the top 12 bits of each, then subtract 24576.
              The result is an integer (Q12): sigma is 4096, and no float appears.
  4. Latent:  clamp to [-32767, 32767] and store as int16, 64 tokens x 32
              features, filled row by row (index = token * 32 + feature).
              The clamp never fires (CLT-12 stays within -24576 .. 24564);
              it is kept to match the C.

The engine keeps these integers as C makes them (PCG32.normals, initial_latent):
the face engine and its goldens depend on them. Our float samplers (the doodles,
the smiley) centre them first, with float_normals. CLT-12 subtracts 24576, but
twelve top-12-bit values average 12 x 2047.5 = 24570, so the engine's normals
have mean -6/4096. One starting draw never notices; the many fresh draws of an
ancestral chain add it up. Adding 6 is exact integer arithmetic, and
(int + 6) / 4096 is exact in float32 (|int + 6| <= 24570 < 2^24, and 4096 is a
power of two), so the centred floats have the same bits in numpy and TypeScript.
"""
import numpy as np

MULT = 6364136223846793005  # PCG multiplier (Knuth's MMIX constant)
INC = 1442695040888963407  # PCG increment: the default stream, odd
MASK64 = (1 << 64) - 1  # every 64-bit product is reduced mod 2^64
U64 = np.uint64


def _lcg_states(s0, n):
    """States s_0 .. s_n of the LCG  s -> s * MULT + INC  mod 2^64, from s0.

    Jump-ahead: s_k = MULT^k * s0 + INC * (1 + MULT + ... + MULT^(k-1)).
    Both powers come from cumulative products and sums on uint64 arrays,
    which wrap around silently, so all n+1 states are computed at once.
    """
    pw = np.ones(n + 1, dtype=U64)  # pw[k] = MULT^k
    pw[1:] = np.cumprod(np.full(n, MULT, dtype=U64))
    geo = np.zeros(n + 1, dtype=U64)  # geo[k] = 1 + MULT + ... + MULT^(k-1)
    geo[1:] = np.cumsum(pw[:-1])
    return pw * U64(s0) + U64(INC) * geo  # wraps mod 2^64


class PCG32:
    """PCG32 with the engine's fixed stream. Same numbers as rf_pcg32_* in C."""

    def __init__(self, seed):
        s = (INC + seed) & MASK64  # C: state = 0; state = INC; state += seed
        self.state = (s * MULT + INC) & MASK64  # ... and one more step

    def next_u32(self):
        """One raw 32-bit output (slow, one at a time: for reading the algorithm)."""
        x = self.state
        count = x >> 59  # the top 5 bits pick the rotation
        self.state = (x * MULT + INC) & MASK64  # advance the LCG
        x ^= x >> 18  # xorshift, on the OLD state
        out = (x >> 27) & 0xFFFFFFFF  # keep 32 bits
        return ((out >> count) | (out << ((32 - count) & 31))) & 0xFFFFFFFF

    def u32s(self, n):
        """The next n raw outputs at once (the same numbers as n calls to next_u32)."""
        s = _lcg_states(self.state, n)
        self.state = int(s[n])  # the state after the n-th draw
        x = s[:n]
        count = (x >> U64(59)).astype(np.uint32)
        x = x ^ (x >> U64(18))
        out = ((x >> U64(27)) & U64(0xFFFFFFFF)).astype(np.uint32)
        rot = (np.uint32(32) - count) & np.uint32(31)  # rotate right by count
        return (out >> count) | (out << rot)

    def normals(self, n):
        """n CLT-12 normals as int32 in Q12 (sigma 4096).

        Each normal takes 12 consecutive draws: sum the top 12 bits of each,
        then subtract 24576. Integer sums are exact, so the order of adding
        does not matter here.
        """
        top12 = self.u32s(12 * n) >> np.uint32(20)  # values 0 .. 4095
        acc = top12.reshape(n, 12).sum(axis=1, dtype=np.int32)
        return (acc - np.int32(24576)).astype(np.int32)


def float_normals(seed_or_rng, n, centred=True):
    """n normals as float32: (int + 6) / 4096 when centred (mean 0, our samplers),
    int / 4096 when not (the engine's own numbers, scaled).

    seed_or_rng: a seed (a new stream) or a PCG32 (its stream continues).
    """
    rng = seed_or_rng if isinstance(seed_or_rng, PCG32) else PCG32(seed_or_rng)
    ints = rng.normals(n) + (6 if centred else 0)  # exact: int32, |value| <= 24576 (24570 when centred)
    return ints.astype(np.float32) / np.float32(4096)  # exact: a power-of-two scale


def initial_latent(seed, tokens=64, features=32):
    """The engine's starting latent: int16, shape (tokens, features).

    Q12 units: 4096 is 1.0 in the course's scale (noise = int / 4096).
    The clamp matches rf_sat16 in C (it stops at -32767, not -32768). It never fires here (CLT-12 stays
    within -24576 .. 24564); it is kept so the code reads like the C.
    """
    z = PCG32(seed).normals(tokens * features)
    return np.clip(z, -32767, 32767).astype(np.int16).reshape(tokens, features)


if __name__ == "__main__":
    print("seed 1, first 8 latent values:", initial_latent(1).ravel()[:8].tolist())
