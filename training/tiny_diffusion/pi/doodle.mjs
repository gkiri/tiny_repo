// doodle.mjs - the doodle TS engine under Node: R8's `draw` (DoodleFlow, Euler) and S8's `finish` (DoodleDiffusion, inpainting).
//
//   node doodle.mjs draw   [--k 8] [--w 2] [--seed 1] [--class cat] [--runs 10] [--warmup 2] [--out x.pgm] [--record r.json]
//   node doodle.mjs finish [--k 20] [--w 2] [--resample 0] [--seed 1] [--class cat] [--known half.pgm] [--runs ...] [...]
//
// The same engine the browser runs (src/specimen/tiny-generate/engine/*.ts; Node >= 22.18 strips their types natively).
// Before any timing, the parity gate runs against PyTorch's goldens (training/tiny_diffusion/goldens/dit_goldens.json):
// every pass stage <= 2e-4, the gated sampler's steps <= 2e-4 and final <= 1e-3, the inpainted known half exact. A failed
// gate prints the reason, writes no timing and exits 1.
//
// Then: `warmup` untimed doodles, `runs` timed doodles (one image each, the same seed), and one JSON line: the setting, the
// count (K × passes × one pass's multiply-adds), ms per image (median, p10, p90), the picture's CRC-32 (of its 784 uint8
// pixels; reported, not promised, on this float path), the machine, and a label: "device" only on a Raspberry Pi (its
// /proc/device-tree/model), else "x86 container proxy" on x86-64, else "not a device number".
//
// Where the files are: next to this script in a bundle (./engine, ./data, ./dit_goldens.json), else the repo's own paths.
// `finish --known` takes a 28×28 binary PGM (P5, 0..255, ink white); without it, the followed half-doodle [H] from the goldens.
// The known half is columns 0..13 (doodles.HALF_COLUMNS).

import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { arch, cpus, platform } from 'node:os';
import { dirname, join } from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO = join(HERE, '../../..');
const pick = (bundled, repo) => (existsSync(join(HERE, bundled)) ? join(HERE, bundled) : join(REPO, repo));
const ENGINE = pick('engine', 'src/specimen/tiny-generate/engine');
const DATA = pick('data', 'src/specimen/tiny-generate/data');
const GOLDENS = pick('dit_goldens.json', 'training/tiny_diffusion/goldens/dit_goldens.json');
const CLASSES = ['airplane', 'apple', 'bicycle', 'cat', 'clock', 'fish', 'flower', 'house', 'star', 'umbrella'];

const dit = await import(pathToFileURL(join(ENGINE, 'dit.ts')).href);
const samplers = await import(pathToFileURL(join(ENGINE, 'samplers.ts')).href);

// ------------------------------------------------------------------------------------------------------------ settings

const DEFAULTS = {
  draw: { pin: 'doodleflow', k: 8, w: 2, resample: 0 }, // DoodleFlow's operating point (followed.FLOW_PIN)
  finish: { pin: 'doodlediffusion', k: 20, w: 2, resample: 0 }, // S7/S8: ancestral, η 1, w 2
};

function parseArgs(argv) {
  const [command, ...rest] = argv;
  if (!(command in DEFAULTS)) throw new Error('usage: node doodle.mjs draw|finish [--k K] [--w W] [--seed S] ...');
  const opts = { command, ...DEFAULTS[command], seed: 1, class: 'cat', runs: 10, warmup: 2, out: null, record: null, known: null };
  for (let i = 0; i < rest.length; i += 2) {
    const key = rest[i].replace(/^--/, ''), value = rest[i + 1];
    if (!(key in opts) || value === undefined) throw new Error(`unknown or empty option ${rest[i]}`);
    opts[key] = ['out', 'record', 'known', 'class'].includes(key) ? value : key === 'w' && value === 'none' ? null : Number(value);
  }
  opts.y = CLASSES.indexOf(opts.class);
  if (opts.y < 0) throw new Error(`class must be one of ${CLASSES.join(', ')}`);
  return opts;
}

// --------------------------------------------------------------------------------------------------------- small tools

const CRC_TABLE = Uint32Array.from({ length: 256 }, (_, n) => {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  return c >>> 0;
});

/** CRC-32 (IEEE, zlib's) of a byte array, as 8 hex digits. */
function crc32(bytes) {
  let c = 0xffffffff;
  for (const b of bytes) c = CRC_TABLE[(c ^ b) & 0xff] ^ (c >>> 8);
  return ((c ^ 0xffffffff) >>> 0).toString(16).padStart(8, '0');
}

const f32Of = (t) => {
  const b = Buffer.from(t.b64, 'base64');
  return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
};

function maxDiff(a, b) {
  if (a.length !== b.length) return Infinity;
  let worst = 0;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Math.abs(a[i] - b[i]));
  return worst;
}

/** A 28×28 P5 PGM -> 784 values in -1..1 (doodles.to_signed). */
function readPgm(path) {
  const bytes = readFileSync(path);
  const header = bytes.subarray(0, 64).toString('latin1').match(/^P5\s+(\d+)\s+(\d+)\s+(\d+)\s/);
  if (!header || header[1] !== '28' || header[2] !== '28' || header[3] !== '255') throw new Error(`${path}: want a 28×28 P5 PGM, max 255`);
  const pixels = bytes.subarray(header[0].length, header[0].length + 784);
  return Float32Array.from(pixels, (p) => Math.fround(p / 127.5) - 1);
}

function writePgm(path, pixels) {
  writeFileSync(path, Buffer.concat([Buffer.from('P5\n28 28\n255\n', 'latin1'), Buffer.from(pixels)]));
}

function machine() {
  const tree = '/proc/device-tree/model';
  const model = existsSync(tree) ? readFileSync(tree, 'latin1').replace(/\0/g, '').trim() : '';
  const label = model.startsWith('Raspberry Pi') ? 'device' : arch() === 'x64' ? 'x86 container proxy' : 'not a device number';
  return { model: model || cpus()[0]?.model || 'unknown', arch: arch(), platform: platform(), cores: cpus().length, node: process.version, label };
}

// ------------------------------------------------------------------------------------------------------- the parity gate

/** The goldens' forward passes and the gated sampler, against this machine's engine. Returns the failures (empty: pass). */
function parityGate(golden, nets, gatedSampler) {
  const failures = [];
  for (const f of golden.forward) {
    const trace = dit.forwardTrace(nets[f.pin], f32Of(f.z), Math.fround(f.t), f.y);
    const stages = [trace.condition, trace.tokens, ...trace.blocks, trace.answer];
    const wanted = [f.stages.condition, f.stages.tokens, ...f.stages.blocks, f.stages.answer];
    const worst = Math.max(...stages.map((s, i) => maxDiff(s, f32Of(wanted[i]))));
    if (!(worst <= golden.tolStage)) failures.push(`${f.pin} pass t ${f.t} y ${f.y}: ${worst}`);
  }
  const c = golden.samplers.find(gatedSampler);
  const steps = [];
  const noise = new samplers.SeededNoise(c.seed);
  const onStep = (_i, z) => steps.push(z);
  const net = nets[c.pin];
  const known = c.known ? f32Of(c.known) : null;
  const final = c.sampler === 'euler'
    ? samplers.eulerSample(net, noise, c.class, c.k, c.w, onStep)
    : samplers.inpaint(net, noise, known, samplers.halfMask(c.maskColumns), c.class, c.k, { resample: c.resample, w: c.w, onStep });
  const worstStep = Math.max(...steps.map((z, i) => maxDiff(z, f32Of(c.steps[i]))));
  if (!(worstStep <= golden.tolStage)) failures.push(`${c.sampler} steps: ${worstStep}`);
  const dFinal = maxDiff(final, f32Of(c.final));
  if (!(dFinal <= golden.tolFinal)) failures.push(`${c.sampler} final: ${dFinal}`);
  if (known && !known.every((v, i) => i % 28 >= c.maskColumns || Object.is(final[i], v))) failures.push('known half not exact');
  return failures;
}

// ---------------------------------------------------------------------------------------------------------------- main

const opts = parseArgs(process.argv.slice(2));
const golden = JSON.parse(readFileSync(GOLDENS, 'utf8'));
const nets = Object.fromEntries(Object.keys(golden.pins).map((key) => [key, dit.decodeWeights(readFileSync(join(DATA, `${key}-weights.json`), 'utf8'))]));
const gated = opts.command === 'draw'
  ? (c) => c.sampler === 'euler' && c.w === 2
  : (c) => c.sampler === 'inpaint' && !c.resample;
const failures = parityGate(golden, nets, gated);
if (failures.length) {
  console.error(`parity gate FAILED, no timing written:\n  ${failures.join('\n  ')}`);
  process.exit(1);
}

const net = nets[opts.pin];
const finishCase = golden.samplers.find((c) => c.sampler === 'inpaint');
const known = opts.command === 'finish' ? (opts.known ? readPgm(opts.known) : f32Of(finishCase.known)) : null;
const mask = samplers.halfMask(finishCase.maskColumns);
const doodle = () => (opts.command === 'draw'
  ? samplers.eulerSample(net, new samplers.SeededNoise(opts.seed), opts.y, opts.k, opts.w)
  : samplers.inpaint(net, new samplers.SeededNoise(opts.seed), known, mask, opts.y, opts.k, { resample: opts.resample, w: opts.w }));

for (let i = 0; i < opts.warmup; i++) doodle();
const times = [];
let picture = null;
for (let i = 0; i < opts.runs; i++) {
  const start = performance.now();
  picture = doodle();
  times.push(performance.now() - start);
}
times.sort((a, b) => a - b);
const quantile = (q) => times[Math.min(times.length - 1, Math.floor(q * times.length))];
const passesPerStep = opts.w === null ? 1 : 2; // samplers.guided asks once only at w = null; any other w, 0 and 1 included, asks twice
const stepsRun = opts.command === 'finish' ? opts.k + (opts.k - 1) * opts.resample : opts.k;
const pixels = samplers.toPixels(picture);
const record = {
  command: opts.command, model: net.model, sampler: opts.command === 'draw' ? 'euler' : 'inpaint (ancestral, eta 1)',
  k: opts.k, w: opts.w, resample: opts.command === 'finish' ? opts.resample : undefined, seed: opts.seed, class: opts.class,
  known: opts.command === 'finish' ? (opts.known ?? '[H] from the goldens') : undefined,
  passes: stepsRun * passesPerStep, multiplyAddsPerPass: dit.multiplyAdds(),
  multiplyAdds: stepsRun * passesPerStep * dit.multiplyAdds(),
  msPerImage: { median: quantile(0.5), p10: quantile(0.1), p90: quantile(0.9), runs: opts.runs, warmup: opts.warmup },
  crc32: crc32(pixels), crcNote: 'reported, not promised: a float path may differ in the last bit across machines',
  parity: 'passed', machine: machine(),
};
if (opts.out) writePgm(opts.out, pixels);
if (opts.record) writeFileSync(opts.record, JSON.stringify(record, null, 1) + '\n');
console.log(JSON.stringify(record));
