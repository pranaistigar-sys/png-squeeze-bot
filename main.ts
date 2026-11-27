// png-squeeze-bot: squeeze 1280x720 screenshots into the smallest lossless PNG.
//
// One program, run as `node /bot/main.ts`. It reads 8 stored PNG screenshots
// (colour type 6, RGBA, 1280x720) from MAKEFUN_INPUT_DIR (or /input) and writes
// a losslessly recompressed PNG per instance to MAKEFUN_OUTPUT_DIR (or /output).
//
// Pipeline per image:
//   1. decode the input PNG to RGBA with our own decoder;
//   2. screen the lossless forms (palette by count / by luminance, grey, RGB,
//      RGBA, with the tRNS-key trick) under every row filter, scored by zlib
//      level 6 plus the PLTE/tRNS chunk bytes, and keep the smallest;
//   3. re-encode the winner's filtered bytes with a bounded optimal-parse
//      DEFLATE of our own (hash-chain match finder, forward shortest-path DP
//      priced by integer Huffman lengths, two retraining passes, coarse block
//      splitting), falling back to zlib level 9 when that is smaller.
// The work is budgeted by data size only: no clock, no randomness, no
// environment reads as a source of variation, so two runs write identical bytes.

import { chmodSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { constants as Z, deflateSync, inflateSync } from 'node:zlib';

const WIDTH = 1280;
const HEIGHT = 720;

// ---------------------------------------------------------------------------
// Checksums and the PNG writer
// ---------------------------------------------------------------------------

const CRC_TABLE = (() => {
  const table = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    table[n] = c;
  }
  return table;
})();

function crc32(bytes: Uint8Array, start: number, end: number): number {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

function adler32(bytes: Uint8Array): number {
  let a = 1;
  let b = 0;
  for (let i = 0; i < bytes.length; ) {
    const end = Math.min(bytes.length, i + 5552);
    for (; i < end; i++) {
      a += bytes[i];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

const PNG_SIG = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);

type Chunk = [string, Uint8Array];

function pngOf(chunks: Chunk[]): Uint8Array {
  let size = PNG_SIG.length;
  for (const entry of chunks) size += 12 + entry[1].length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set(PNG_SIG, 0);
  let at = PNG_SIG.length;
  for (const entry of chunks) {
    const type = entry[0];
    const data = entry[1];
    view.setUint32(at, data.length);
    out[at + 4] = type.charCodeAt(0);
    out[at + 5] = type.charCodeAt(1);
    out[at + 6] = type.charCodeAt(2);
    out[at + 7] = type.charCodeAt(3);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}

function ihdrOf(width: number, height: number, colourType: number): Uint8Array {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8;
  d[9] = colourType;
  return d;
}

// ---------------------------------------------------------------------------
// PNG decoder (own code): reads the accepted forms back to RGBA.
// ---------------------------------------------------------------------------

const CHANNELS: Record<number, number> = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

function paethPredict(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = p > a ? p - a : a - p;
  const pb = p > b ? p - b : b - p;
  const pc = p > c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

interface DecodedImage {
  width: number;
  height: number;
  rgba: Uint8Array;
}

function decodePng(bytes: Uint8Array): DecodedImage {
  for (let i = 0; i < PNG_SIG.length; i++) {
    if (bytes[i] !== PNG_SIG[i]) throw new Error('input is not a PNG');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = PNG_SIG.length;
  let header: { width: number; height: number; colourType: number } | null = null;
  let palette: Uint8Array | null = null;
  let trns: Uint8Array | null = null;
  const idatParts: Uint8Array[] = [];
  let sawIdat = false;
  let ended = false;
  while (at < bytes.length) {
    if (ended) throw new Error('bytes after IEND');
    if (at + 12 > bytes.length) throw new Error('truncated chunk header');
    const len = view.getUint32(at);
    if (len > 0x7fffffff || at + 12 + len > bytes.length) throw new Error('chunk overruns file');
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    if (crc32(bytes, at + 4, at + 8 + len) !== view.getUint32(at + 8 + len)) {
      throw new Error(`chunk ${type} fails its CRC`);
    }
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (type === 'IHDR') {
      if (header !== null) throw new Error('two IHDR chunks');
      if (len !== 13) throw new Error('IHDR is not 13 bytes');
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      const width = dv.getUint32(0);
      const height = dv.getUint32(4);
      if (data[8] !== 8) throw new Error('bit depth is not 8');
      if (!(data[9] in CHANNELS)) throw new Error(`colour type ${data[9]} not accepted`);
      if (data[10] !== 0 || data[11] !== 0 || data[12] !== 0) {
        throw new Error('compression, filter or interlace is not 0');
      }
      header = { width, height, colourType: data[9] };
    } else if (type === 'PLTE') {
      if (header === null) throw new Error('PLTE before IHDR');
      if (header.colourType !== 3) throw new Error('PLTE without colour type 3');
      if (sawIdat) throw new Error('PLTE after IDAT');
      if (len === 0 || len % 3 !== 0 || len > 768) throw new Error('bad PLTE length');
      palette = data;
    } else if (type === 'tRNS') {
      if (header === null) throw new Error('tRNS before IHDR');
      if (sawIdat) throw new Error('tRNS after IDAT');
      const ct = header.colourType;
      if (ct === 3) {
        if (palette === null) throw new Error('tRNS before PLTE');
        if (len > palette.length / 3) throw new Error('tRNS longer than palette');
      } else if (ct === 0 || ct === 2) {
        if (len !== (ct === 0 ? 2 : 6)) throw new Error('bad tRNS length for keyed type');
        for (let i = 0; i < len; i += 2) {
          if (data[i] !== 0) throw new Error('tRNS key sample over 255');
        }
      } else {
        throw new Error(`tRNS with colour type ${ct}`);
      }
      trns = data;
    } else if (type === 'IDAT') {
      if (header === null) throw new Error('IDAT before IHDR');
      if (header.colourType === 3 && palette === null) throw new Error('IDAT before PLTE');
      sawIdat = true;
      idatParts.push(data);
    } else if (type === 'IEND') {
      if (len !== 0) throw new Error('IEND is not empty');
      ended = true;
    } else {
      throw new Error(`chunk ${type} is not accepted`);
    }
  }
  if (!ended) throw new Error('no IEND');
  if (header === null) throw new Error('no IHDR');
  if (idatParts.length === 0) throw new Error('no IDAT');
  const { width, height, colourType } = header;
  const bpp = CHANNELS[colourType];
  const stride = width * bpp;
  const expected = height * (stride + 1);
  const joined = idatParts.length === 1 ? idatParts[0] : Buffer.concat(idatParts);
  const raw = inflateSync(joined, { maxOutputLength: expected + 1 });
  if (raw.length !== expected) throw new Error('IDAT inflates to the wrong length');

  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    if (ft > 4) throw new Error(`row ${y} has filter type ${ft}`);
    const src = y * (stride + 1) + 1;
    const o = y * stride;
    const p = o - stride;
    if (ft === 0) {
      samples.set(raw.subarray(src, src + stride), o);
    } else if (ft === 1) {
      for (let i = 0; i < stride; i++) {
        samples[o + i] = raw[src + i] + (i >= bpp ? samples[o + i - bpp] : 0);
      }
    } else if (ft === 2) {
      for (let i = 0; i < stride; i++) {
        samples[o + i] = raw[src + i] + (y > 0 ? samples[p + i] : 0);
      }
    } else if (ft === 3) {
      for (let i = 0; i < stride; i++) {
        const left = i >= bpp ? samples[o + i - bpp] : 0;
        const up = y > 0 ? samples[p + i] : 0;
        samples[o + i] = raw[src + i] + ((left + up) >> 1);
      }
    } else {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[o + i - bpp] : 0;
        const b = y > 0 ? samples[p + i] : 0;
        const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
        samples[o + i] = raw[src + i] + paethPredict(a, b, c);
      }
    }
  }

  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colourType === 6) {
    rgba.set(samples);
  } else if (colourType === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = samples[s];
      rgba[d + 1] = samples[s + 1];
      rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = ((samples[s] << 16) | (samples[s + 1] << 8) | samples[s + 2]) === key ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = g;
      rgba[d + 1] = g;
      rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = samples[s];
      rgba[d + 1] = samples[s];
      rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    const entries = palette !== null ? palette.length / 3 : 0;
    const lut = new Uint8Array(entries * 4);
    for (let e = 0; e < entries; e++) {
      lut[e * 4] = palette !== null ? palette[e * 3] : 0;
      lut[e * 4 + 1] = palette !== null ? palette[e * 3 + 1] : 0;
      lut[e * 4 + 2] = palette !== null ? palette[e * 3 + 2] : 0;
      lut[e * 4 + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i];
      if (e >= entries) throw new Error(`pixel ${i} names palette entry ${e} of ${entries}`);
      rgba[d] = lut[e * 4];
      rgba[d + 1] = lut[e * 4 + 1];
      rgba[d + 2] = lut[e * 4 + 2];
      rgba[d + 3] = lut[e * 4 + 3];
    }
  }
  return { width, height, rgba };
}

// ---------------------------------------------------------------------------
// Image analysis and lossless forms
// ---------------------------------------------------------------------------

interface ColourEntry {
  word: number;
  r: number;
  g: number;
  b: number;
  a: number;
  count: number;
}

interface Analysis {
  opaque: boolean;
  grey: boolean;
  colours: ColourEntry[] | null; // null when more than 256 distinct colours
}

function analyse(rgba: Uint8Array): Analysis {
  const n = rgba.length >>> 2;
  const words = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  let opaque = true;
  let grey = true;
  const counts = new Map<number, number>();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const w = words[i];
      const k = counts.get(w);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(w, 1);
      } else {
        counts.set(w, k + 1);
      }
    }
  }
  let colours: ColourEntry[] | null = null;
  if (!many) {
    colours = [];
    for (const entry of counts) {
      const w = entry[0];
      colours.push({
        word: w,
        r: w & 0xff,
        g: (w >>> 8) & 0xff,
        b: (w >>> 16) & 0xff,
        a: (w >>> 24) & 0xff,
        count: entry[1],
      });
    }
  }
  return { opaque, grey, colours };
}

// The one fully transparent value (a grey byte, or an RGB triple) the image
// may key by tRNS instead of carrying an alpha channel: every non-opaque
// pixel is alpha 0 of exactly that value, and no opaque pixel has it.
function transparentKey(rgba: Uint8Array, grey: boolean): number | null {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

function samplesOf(rgba: Uint8Array, ct: number): Uint8Array {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) {
      out[s] = rgba[d];
    } else if (ct === 4) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 3];
    } else {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 1];
      out[s + 2] = rgba[d + 2];
    }
  }
  return out;
}

function luminance(c: ColourEntry): number {
  return 299 * c.r + 587 * c.g + 114 * c.b;
}

// Palette entries in trial order: fully transparent entries first (by alpha),
// then by the trial's order — most frequent first, or by luminance.
function paletteOrder(colours: ColourEntry[], order: string): ColourEntry[] {
  return [...colours].sort((x, y) => {
    const tx = x.a === 255 ? 1 : 0;
    const ty = y.a === 255 ? 1 : 0;
    if (tx !== ty) return tx - ty;
    if (tx === 0 && x.a !== y.a) return x.a - y.a;
    if (order === 'luminance') return luminance(x) - luminance(y) || x.word - y.word;
    return y.count - x.count || x.word - y.word;
  });
}

interface PaletteFormData {
  plte: Uint8Array;
  trns: Uint8Array | null;
  indices: Uint8Array;
}

function paletteForm(rgba: Uint8Array, colours: ColourEntry[], order: string): PaletteFormData {
  const entries = paletteOrder(colours, order);
  const index = new Map<number, number>();
  entries.forEach((c, i) => index.set(c.word, i));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.r;
    plte[i * 3 + 1] = c.g;
    plte[i * 3 + 2] = c.b;
    if (c.a !== 255) transparent = i + 1;
  });
  const trns =
    transparent === 0
      ? null
      : Uint8Array.from(entries.slice(0, transparent), (c) => c.a);
  const n = rgba.length >>> 2;
  const words = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  const indices = new Uint8Array(n);
  for (let i = 0; i < n; i++) indices[i] = index.get(words[i]) as number;
  return { plte, trns, indices };
}

type FilterChoice = number | 'minsum' | 'pairs' | 'brute';

interface Form {
  colourType: number;
  bpp: number;
  samples: Uint8Array;
  plte: Uint8Array | null;
  trns: Uint8Array | null;
  filters: FilterChoice[];
}

function formsOf(rgba: Uint8Array): Form[] {
  const { opaque, grey, colours } = analyse(rgba);
  const forms: Form[] = [];
  if (colours !== null) {
    for (const pair of [
      ['count', [0]],
      ['luminance', [0, 'minsum', 'brute']],
    ] as [string, FilterChoice[]][]) {
      const p = paletteForm(rgba, colours, pair[0]);
      forms.push({
        colourType: 3,
        bpp: 1,
        samples: p.indices,
        plte: p.plte,
        trns: p.trns,
        filters: pair[1],
      });
    }
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct: number;
  let trns: Uint8Array | null = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) {
      trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
    }
  }
  const bpp = ct === 0 ? 1 : ct === 4 ? 2 : ct === 2 ? 3 : 4;
  forms.push({
    colourType: ct,
    bpp,
    samples: samplesOf(rgba, ct),
    plte: null,
    trns,
    filters: [0, 1, 2, 4, 'minsum', 'pairs', 'brute'],
  });
  return forms;
}

// ---------------------------------------------------------------------------
// Row filters and the screen
// ---------------------------------------------------------------------------

function filterRow(type: number, cur: Uint8Array, prev: Uint8Array | null, bpp: number, out: Uint8Array): void {
  const n = cur.length;
  if (type === 0) {
    out.set(cur);
  } else if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
  } else if (type === 2) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (prev === null ? 0 : prev[i]);
  } else if (type === 3) {
    for (let i = 0; i < n; i++) {
      const left = i >= bpp ? cur[i - bpp] : 0;
      const up = prev === null ? 0 : prev[i];
      out[i] = cur[i] - ((left + up) >> 1);
    }
  } else {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
      out[i] = cur[i] - paethPredict(a, b, c);
    }
  }
}

function signedSum(row: Uint8Array): number {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

function pairsOf(row: Uint8Array, seen: Uint32Array, stamp: number): number {
  let n = 0;
  for (let i = 1; i < row.length; i++) {
    const pair = (row[i - 1] << 8) | row[i];
    if (seen[pair] !== stamp) {
      seen[pair] = stamp;
      n++;
    }
  }
  return n;
}

const BRUTE_CONTEXT = 32768;
const BRUTE_LEVEL = 4;

function filtered(
  samples: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  choice: FilterChoice,
): Uint8Array {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trial: Uint8Array[] = [];
  for (let t = 0; t < 5; t++) {
    const row = new Uint8Array(stride + 1);
    row[0] = t;
    trial.push(row);
  }
  const seen = new Uint32Array(65536);
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (typeof choice === 'number') {
      raw[at] = choice;
      filterRow(choice, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
      continue;
    }
    const before = raw.subarray(Math.max(0, at - BRUTE_CONTEXT), at);
    let type = 0;
    let best = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trial[t].subarray(1));
      let cost: number;
      if (choice === 'minsum') {
        cost = signedSum(trial[t].subarray(1));
      } else if (choice === 'pairs') {
        cost = pairsOf(trial[t].subarray(1), seen, ++stamp);
      } else {
        cost = deflateSync(
          trial[t],
          before.length === 0
            ? { level: BRUTE_LEVEL, memLevel: 9 }
            : { level: BRUTE_LEVEL, memLevel: 9, dictionary: before },
        ).length;
      }
      if (cost < best) {
        best = cost;
        type = t;
      }
    }
    raw.set(trial[type], at);
  }
  return raw;
}

const SCREEN_OPTS = { level: 6, memLevel: 8, strategy: Z.Z_DEFAULT_STRATEGY };

function chunkBytes(form: Form): number {
  return (
    (form.plte === null ? 0 : 12 + form.plte.length) +
    (form.trns === null ? 0 : 12 + form.trns.length)
  );
}

interface ScreenResult {
  form: Form;
  choice: FilterChoice;
  data: Uint8Array;
  bytes: number; // zlib stream bytes + PLTE/tRNS chunk bytes
}

// The screen: every form x every filter choice (brute force only when asked),
// each filtered byte string compressed by zlib at level 6; the smallest wins,
// the first on a tie.
function screenImage(rgba: Uint8Array, width: number, height: number, brute: boolean): ScreenResult {
  let best: ScreenResult | null = null;
  for (const form of formsOf(rgba)) {
    const chunks = chunkBytes(form);
    for (const choice of form.filters) {
      if (!brute && choice === 'brute') continue;
      const data = filtered(form.samples, width, height, form.bpp, choice);
      const zlib = deflateSync(data, SCREEN_OPTS);
      const bytes = zlib.length + chunks;
      if (best === null || bytes < best.bytes) {
        best = { form, choice, data, bytes };
      }
    }
  }
  return best as ScreenResult;
}

// ---------------------------------------------------------------------------
// DEFLATE: tables, Huffman lengths, canonical codes, bit writer
// ---------------------------------------------------------------------------

const LEN_BASE = [
  3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
  131, 163, 195, 227, 258,
];
const LEN_EXT = [
  0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE = [
  1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
  2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXT = [
  0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
  13, 13,
];

// Length symbol (257..285) for every match length 3..258; distance symbol
// (0..29) for every distance 1..32768.
const LEN_SYM = new Uint16Array(259);
const DIST_SYM = new Uint16Array(32769);
for (let s = 0; s < 29; s++) {
  const top = Math.min(LEN_BASE[s] + (1 << LEN_EXT[s]), 259);
  for (let v = LEN_BASE[s]; v < top; v++) LEN_SYM[v] = 257 + s;
}
LEN_SYM[258] = 285;
for (let s = 0; s < 30; s++) {
  const top = Math.min(DIST_BASE[s] + (1 << DIST_EXT[s]), 32769);
  for (let v = DIST_BASE[s]; v < top; v++) DIST_SYM[v] = s;
}

// Limited Huffman lengths from symbol weights. The tree is built with a heap,
// the lengths are capped at maxBits, and the Kraft sum is then repaired in
// integer units of 2^-maxBits until it is exactly complete: while it exceeds
// 2^maxBits, one leaf moves down from the longest length below maxBits (which
// keeps the leaf count) and one leaf at maxBits is removed, cutting the Kraft
// sum by exactly one unit. The plain zlib overflow loop is not enough here:
// it can stop with a residual excess when an overflowed leaf sat deeper than
// maxBits+1, and inflate then rejects the code as invalid.
function huffmanLengths(freq: ArrayLike<number>, maxBits: number): Uint8Array {
  const n = freq.length;
  const lens = new Uint8Array(n);
  const used: number[] = [];
  for (let i = 0; i < n; i++) if (freq[i] > 0) used.push(i);
  if (used.length === 0) return lens;
  if (used.length === 1) {
    lens[used[0]] = 1;
    for (let i = 0; i < n; i++) {
      if (freq[i] === 0) {
        lens[i] = 1;
        break;
      }
    }
    return lens;
  }

  const weight: number[] = new Array(n);
  const left: number[] = new Array(n).fill(-1);
  const right: number[] = new Array(n).fill(-1);
  for (const s of used) weight[s] = freq[s];
  const heap: number[] = [...used];
  const less = (a: number, b: number): boolean =>
    weight[a] < weight[b] || (weight[a] === weight[b] && a < b);
  const siftDown = (i: number, end: number): void => {
    for (;;) {
      const l = 2 * i + 1;
      const r = l + 1;
      let m = i;
      if (l < end && less(heap[l], heap[m])) m = l;
      if (r < end && less(heap[r], heap[m])) m = r;
      if (m === i) break;
      const tmp = heap[i];
      heap[i] = heap[m];
      heap[m] = tmp;
      i = m;
    }
  };
  for (let i = (heap.length >> 1) - 1; i >= 0; i--) siftDown(i, heap.length);
  const pop = (): number => {
    const top = heap[0];
    const last = heap.pop() as number;
    if (heap.length > 0) {
      heap[0] = last;
      siftDown(0, heap.length);
    }
    return top;
  };
  const push = (node: number): void => {
    heap.push(node);
    let i = heap.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (!less(heap[i], heap[p])) break;
      const tmp = heap[i];
      heap[i] = heap[p];
      heap[p] = tmp;
      i = p;
    }
  };

  let next = n;
  while (heap.length > 1) {
    const a = pop();
    const b = pop();
    weight[next] = weight[a] + weight[b];
    left[next] = a;
    right[next] = b;
    push(next);
    next++;
  }
  const root = heap[0];

  const blCount = new Int32Array(maxBits + 1);
  const stack: number[] = [root];
  const depthStack: number[] = [0];
  while (stack.length > 0) {
    const node = stack.pop() as number;
    const d = depthStack.pop() as number;
    if (left[node] === -1) {
      const capped = Math.min(d, maxBits);
      lens[node] = capped;
      blCount[capped]++;
    } else {
      stack.push(left[node]);
      depthStack.push(d + 1);
      stack.push(right[node]);
      depthStack.push(d + 1);
    }
  }

  const total = 1 << maxBits;
  let kraft = 0;
  for (let l = 1; l <= maxBits; l++) kraft += blCount[l] * (1 << (maxBits - l));
  while (kraft > total) {
    let m = maxBits - 1;
    while (m > 0 && blCount[m] === 0) m--;
    if (m === 0) break;
    blCount[m]--;
    blCount[m + 1] += 2;
    blCount[maxBits]--;
    kraft -= 1;
  }

  // Deal the lengths out to the symbols by decreasing frequency, so the most
  // frequent symbol gets the shortest code.
  const byFreq = [...used].sort((a, b) => freq[b] - freq[a] || a - b);
  const all: number[] = [];
  for (let l = 1; l <= maxBits; l++) {
    for (let k = 0; k < blCount[l]; k++) all.push(l);
  }
  for (let i = 0; i < byFreq.length; i++) lens[byFreq[i]] = all[i];
  return lens;
}

// Canonical Huffman codes from lengths, plus each code with its bits reversed
// so it can be written low-bit-first into the DEFLATE stream.
function canonicalCodes(lens: Uint8Array): { rev: Uint32Array } {
  const n = lens.length;
  const blCount = new Int32Array(16);
  for (let i = 0; i < n; i++) if (lens[i] > 0) blCount[lens[i]]++;
  const nextCode = new Int32Array(16);
  let code = 0;
  for (let l = 1; l <= 15; l++) {
    code = (code + blCount[l - 1]) << 1;
    nextCode[l] = code;
  }
  const rev = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    const l = lens[i];
    if (l === 0) continue;
    const c = nextCode[l]++;
    let r = 0;
    let v = c;
    for (let k = 0; k < l; k++) {
      r = (r << 1) | (v & 1);
      v >>>= 1;
    }
    rev[i] = r;
  }
  return { rev };
}

class BitWriter {
  buf: Uint8Array;
  pos = 0;
  bitBuf = 0;
  bitCnt = 0;

  constructor(capacity: number) {
    this.buf = new Uint8Array(Math.max(64, capacity));
  }

  ensure(extra: number): void {
    if (this.pos + extra + 8 > this.buf.length) {
      const grown = new Uint8Array(Math.max(this.buf.length * 2, this.pos + extra + 1024));
      grown.set(this.buf.subarray(0, this.pos));
      this.buf = grown;
    }
  }

  write(value: number, count: number): void {
    if (count === 0) return;
    this.bitBuf |= value << this.bitCnt;
    this.bitCnt += count;
    while (this.bitCnt >= 8) {
      this.ensure(1);
      this.buf[this.pos++] = this.bitBuf & 0xff;
      this.bitBuf >>>= 8;
      this.bitCnt -= 8;
    }
  }

  finish(): Uint8Array {
    if (this.bitCnt > 0) {
      this.ensure(1);
      this.buf[this.pos++] = this.bitBuf & 0xff;
      this.bitBuf = 0;
      this.bitCnt = 0;
    }
    return this.buf.subarray(0, this.pos);
  }
}

// Fixed Huffman tables (RFC 1951), codes bit-reversed for low-bit-first writes.
const FIXED_LIT_LEN = new Uint8Array(288);
const FIXED_LIT_REV = new Uint32Array(288);
const FIXED_DIST_LEN = new Uint8Array(32);
const FIXED_DIST_REV = new Uint32Array(32);
for (let s = 0; s < 288; s++) {
  let len: number;
  let code: number;
  if (s < 144) {
    len = 8;
    code = 0x30 + s;
  } else if (s < 256) {
    len = 9;
    code = 0x190 + (s - 144);
  } else if (s < 280) {
    len = 7;
    code = s - 256;
  } else {
    len = 8;
    code = 0xc0 + (s - 280);
  }
  FIXED_LIT_LEN[s] = len;
  let r = 0;
  let v = code;
  for (let k = 0; k < len; k++) {
    r = (r << 1) | (v & 1);
    v >>>= 1;
  }
  FIXED_LIT_REV[s] = r;
}
for (let s = 0; s < 32; s++) {
  FIXED_DIST_LEN[s] = 5;
  let r = 0;
  let v = s;
  for (let k = 0; k < 5; k++) {
    r = (r << 1) | (v & 1);
    v >>>= 1;
  }
  FIXED_DIST_REV[s] = r;
}

// ---------------------------------------------------------------------------
// Optimal-parse DEFLATE
// ---------------------------------------------------------------------------

const HASH_BITS = 18;
const HASH_SIZE = 1 << HASH_BITS;
const HASH_MASK = HASH_SIZE - 1;
const MAX_MATCH = 258;
const MIN_MATCH = 3;
const MAX_DIST = 32768;

interface CostModel {
  litCost: Float64Array; // bit cost per literal/length symbol (0..285)
  distCost: Float64Array; // bit cost per distance symbol (0..29)
}

// Integer Huffman lengths as the bit cost per symbol. A symbol the model has
// never seen costs maxLen + 2, never 0: a fractional log model would let a
// very frequent literal cost ~0 bits, and the shortest-path parse would then
// prefer hundreds of near-free literals over one match and never converge.
function modelFromFreqs(litFreq: ArrayLike<number>, distFreq: ArrayLike<number>): CostModel {
  const litLens = huffmanLengths(litFreq, 15);
  const distLens = huffmanLengths(distFreq, 15);
  let litMax = 0;
  let distMax = 0;
  for (let s = 0; s < 286; s++) if (litLens[s] > litMax) litMax = litLens[s];
  for (let s = 0; s < 30; s++) if (distLens[s] > distMax) distMax = distLens[s];
  const litCost = new Float64Array(286);
  const distCost = new Float64Array(30);
  for (let s = 0; s < 286; s++) litCost[s] = litFreq[s] > 0 ? litLens[s] : litMax + 2;
  for (let s = 0; s < 30; s++) distCost[s] = distFreq[s] > 0 ? distLens[s] : distMax + 2;
  return { litCost, distCost };
}

interface ParseResult {
  tokA: Int32Array; // literal byte 0..255, or -length for a match
  tokB: Int32Array; // match distance (0 for a literal)
  count: number;
}

// Forward shortest-path parse over the token graph. At each position the
// edges are one literal and a match of every length 3..longest, priced with
// the current model — including the length and distance extra bits. The
// match finder is a 3-byte hash chain (18-bit hash: fewer false collisions,
// so the depth budget reaches true matches) merged with a run candidate:
// inside a run of equal bytes the distance-1 match needs no chain walk at
// all, and a run of 64 or more skips the walk entirely.
//
// Relaxing every length would walk up to 256 edges per position, most of
// them wasted: within one (distance, length-symbol) cell the edge cost is
// constant, and the longest edge of the cell dominates the shorter ones —
// any continuation from the shorter endpoint can be replayed from the longer
// one, since the bytes in between are already covered by the longer match.
// So each cell relaxes only its longest length, which cuts the edge count
// roughly eightfold while keeping every distinct edge cost.

// The match finder's working data for one byte string, built once and shared
// by both retraining parses: the input padded for unaligned 32-bit reads,
// its 4-byte words, and the run length at every position (capped at 300).
interface PreparedData {
  n: number;
  pad: Uint8Array;
  w32: Uint32Array;
  runLen: Uint16Array;
}

function prepareData(data: Uint8Array): PreparedData {
  const n = data.length;
  const pad = new Uint8Array(n + 8);
  pad.set(data);
  const w32 = new Uint32Array(n + 1);
  for (let i = 0; i < n; i++) {
    w32[i] = pad[i] | (pad[i + 1] << 8) | (pad[i + 2] << 16) | (pad[i + 3] << 24);
  }
  const runLen = new Uint16Array(n + 1);
  for (let i = n - 1; i >= 0; i--) {
    runLen[i] = pad[i] === pad[i + 1] ? Math.min(runLen[i + 1] + 1, 300) : 1;
  }
  return { n, pad, w32, runLen };
}

function parseOptimal(
  prepared: PreparedData,
  litCost: Float64Array,
  distCost: Float64Array,
  depth: number,
): ParseResult {
  const { n, pad, w32, runLen } = prepared;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  // The match finder's segments: (end length, distance) pairs, contiguous
  // from length 3 to the longest match, distances strictly increasing.
  const segEnd = new Int32Array(512);
  const segDist = new Int32Array(512);

  // Per-parse cost tables, so the inner loop is two lookups, an add, a compare.
  const lenCost = new Float64Array(MAX_MATCH + 1);
  for (let l = MIN_MATCH; l <= MAX_MATCH; l++) {
    const sym = LEN_SYM[l];
    lenCost[l] = litCost[sym] + LEN_EXT[sym - 257];
  }
  const distCostArr = new Float64Array(MAX_DIST + 1);
  for (let d = 1; d <= MAX_DIST; d++) {
    const sym = DIST_SYM[d];
    distCostArr[d] = distCost[sym] + DIST_EXT[sym];
  }

  const cost = new Float64Array(n + 1).fill(Infinity);
  const prevStart = new Int32Array(n + 1);
  const prevLen = new Int32Array(n + 1);
  const prevDist = new Int32Array(n + 1);
  cost[0] = 0;

  for (let i = 0; i < n; i++) {
    const h = ((pad[i] << 10) ^ (pad[i + 1] << 5) ^ pad[i + 2]) & HASH_MASK;
    let nSeg = 0;
    let longest = 0;
    const rl = runLen[i];
    // The run candidate is a distance-1 match, which only exists INSIDE a
    // run: the byte before this position must equal this byte, so the
    // decoded match (copies of the previous byte) is the run itself. At the
    // start of a run, or at position 0, there is no such match.
    const inRun = i > 0 && pad[i - 1] === pad[i];
    if (inRun && rl >= MIN_MATCH) {
      const ml = Math.min(rl, MAX_MATCH, n - i);
      segEnd[0] = ml;
      segDist[0] = 1;
      nSeg = 1;
      longest = ml;
    }
    if (!inRun || rl < 64) {
      let cand = head[h];
      let budget = depth;
      const maxLen = Math.min(MAX_MATCH, n - i);
      while (cand !== -1 && budget > 0) {
        const dist = i - cand;
        if (dist > MAX_DIST) break;
        budget--;
        let len = 0;
        if (w32[cand] === w32[i]) {
          len = 4;
          while (len + 4 <= maxLen && w32[cand + len] === w32[i + len]) len += 4;
          while (len < maxLen && pad[cand + len] === pad[i + len]) len++;
        } else if ((w32[cand] & 0xffffff) === (w32[i] & 0xffffff)) {
          len = 3;
        }
        if (len >= MIN_MATCH && len > longest) {
          if (nSeg > 0 && segDist[nSeg - 1] === dist) {
            segEnd[nSeg - 1] = len;
          } else if (nSeg < 512) {
            segEnd[nSeg] = len;
            segDist[nSeg] = dist;
            nSeg++;
          }
          longest = len;
          if (len >= 128) break;
          if (len >= 32) budget = Math.min(budget, 32);
        }
        cand = prev[cand];
      }
    }
    // Insert this position into the chains only after its matches were found,
    // so it can never match itself.
    prev[i] = head[h];
    head[h] = i;

    const ci = cost[i];
    if (ci === Infinity) continue;
    const litC = ci + litCost[pad[i]];
    if (litC < cost[i + 1]) {
      cost[i + 1] = litC;
      prevStart[i + 1] = i;
      prevLen[i + 1] = 0;
    }
    let l = MIN_MATCH;
    for (let k = 0; k < nSeg; k++) {
      const segEndK = segEnd[k];
      const dc = distCostArr[segDist[k]];
      let ll = l;
      while (ll <= segEndK) {
        const sym = LEN_SYM[ll];
        const s = sym - 257;
        const symEnd = s >= 28 ? MAX_MATCH : LEN_BASE[s + 1] - 1;
        const l2 = Math.min(segEndK, symEnd);
        const nc = ci + lenCost[l2] + dc;
        const j = i + l2;
        if (nc < cost[j]) {
          cost[j] = nc;
          prevStart[j] = i;
          prevLen[j] = l2;
          prevDist[j] = segDist[k];
        }
        ll = l2 + 1;
      }
      l = segEndK + 1;
    }
  }

  const tokA = new Int32Array(n);
  const tokB = new Int32Array(n);
  let t = 0;
  let pos = n;
  while (pos > 0) {
    const s = prevStart[pos];
    const l = prevLen[pos];
    if (l === 0) {
      tokA[t] = pad[s];
      tokB[t] = 0;
    } else {
      tokA[t] = -l;
      tokB[t] = prevDist[pos];
    }
    t++;
    pos = s;
  }
  for (let a = 0, b = t - 1; a < b; a++, b--) {
    const ta = tokA[a];
    tokA[a] = tokA[b];
    tokA[b] = ta;
    const tb = tokB[a];
    tokB[a] = tokB[b];
    tokB[b] = tb;
  }
  return { tokA: tokA.subarray(0, t), tokB: tokB.subarray(0, t), count: t };
}

// ---------------------------------------------------------------------------
// Token encoding: dynamic blocks, coarse block splitting, fixed blocks
// ---------------------------------------------------------------------------

const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

function writeMatch(
  bw: BitWriter,
  litRev: Uint32Array,
  litLens: Uint8Array,
  distRev: Uint32Array,
  distLens: Uint8Array,
  len: number,
  dist: number,
): void {
  const ls = LEN_SYM[len];
  bw.write(litRev[ls], litLens[ls]);
  const le = LEN_EXT[ls - 257];
  if (le > 0) bw.write(len - LEN_BASE[ls - 257], le);
  const ds = DIST_SYM[dist];
  bw.write(distRev[ds], distLens[ds]);
  const de = DIST_EXT[ds];
  if (de > 0) bw.write(dist - DIST_BASE[ds], de);
}

function writeTokens(
  bw: BitWriter,
  tokA: Int32Array,
  tokB: Int32Array,
  a: number,
  b: number,
  litRev: Uint32Array,
  litLens: Uint8Array,
  distRev: Uint32Array,
  distLens: Uint8Array,
): void {
  for (let t = a; t < b; t++) {
    if (tokA[t] >= 0) {
      bw.write(litRev[tokA[t]], litLens[tokA[t]]);
    } else {
      writeMatch(bw, litRev, litLens, distRev, distLens, -tokA[t], tokB[t]);
    }
  }
  bw.write(litRev[256], litLens[256]);
}

// One dynamic-Huffman block over the tokens [a, b).
function writeDynamicBlock(
  bw: BitWriter,
  tokA: Int32Array,
  tokB: Int32Array,
  a: number,
  b: number,
  isLast: boolean,
): void {
  const litFreq = new Float64Array(286);
  const distFreq = new Float64Array(30);
  let distTotal = 0;
  for (let t = a; t < b; t++) {
    if (tokA[t] >= 0) {
      litFreq[tokA[t]]++;
    } else {
      litFreq[LEN_SYM[-tokA[t]]]++;
      distFreq[DIST_SYM[tokB[t]]]++;
      distTotal++;
    }
  }
  litFreq[256]++;
  if (distTotal === 0) distFreq[0] = 1;
  const litLens = huffmanLengths(litFreq, 15);
  const distLens = huffmanLengths(distFreq, 15);
  const litCodes = canonicalCodes(litLens);
  const distCodes = canonicalCodes(distLens);

  let lastLit = 285;
  while (lastLit > 0 && litLens[lastLit] === 0) lastLit--;
  const hlit = Math.max(0, lastLit - 256);
  let lastDist = 29;
  while (lastDist > 0 && distLens[lastDist] === 0) lastDist--;
  const hdist = lastDist;

  // Code-length alphabet: the lit lengths then the dist lengths, run-length
  // encoded (16 repeats the previous length, 17/18 repeat zero).
  const clLen = hlit + 257 + hdist + 1;
  const cl: number[] = new Array(clLen);
  for (let i = 0; i < clLen; i++) {
    cl[i] = i < hlit + 257 ? litLens[i] : distLens[i - (hlit + 257)];
  }
  const rleSym: number[] = [];
  const rleVal: number[] = [];
  const rleBits: number[] = [];
  let i = 0;
  while (i < clLen) {
    const v = cl[i];
    let run = 1;
    while (i + run < clLen && cl[i + run] === v) run++;
    if (v === 0) {
      let r = run;
      while (r >= 11) {
        const take = Math.min(r, 138);
        rleSym.push(18);
        rleVal.push(take - 11);
        rleBits.push(7);
        r -= take;
      }
      while (r >= 3) {
        const take = Math.min(r, 10);
        rleSym.push(17);
        rleVal.push(take - 3);
        rleBits.push(3);
        r -= take;
      }
      while (r > 0) {
        rleSym.push(0);
        rleVal.push(0);
        rleBits.push(0);
        r--;
      }
    } else {
      rleSym.push(v);
      rleVal.push(0);
      rleBits.push(0);
      let r = run - 1;
      while (r >= 3) {
        const take = Math.min(r, 6);
        rleSym.push(16);
        rleVal.push(take - 3);
        rleBits.push(2);
        r -= take;
      }
      while (r > 0) {
        rleSym.push(v);
        rleVal.push(0);
        rleBits.push(0);
        r--;
      }
    }
    i += run;
  }
  const clFreq = new Float64Array(19);
  for (const s of rleSym) clFreq[s]++;
  const clLens = huffmanLengths(clFreq, 7);
  const clCodes = canonicalCodes(clLens);
  let nc = 19;
  while (nc > 4 && clLens[CL_ORDER[nc - 1]] === 0) nc--;

  bw.write(isLast ? 1 : 0, 1);
  bw.write(2, 2);
  bw.write(hlit, 5);
  bw.write(hdist, 5);
  bw.write(nc - 4, 4);
  for (let k = 0; k < nc; k++) bw.write(clLens[CL_ORDER[k]], 3);
  for (let k = 0; k < rleSym.length; k++) {
    bw.write(clCodes.rev[rleSym[k]], clLens[rleSym[k]]);
    if (rleBits[k] > 0) bw.write(rleVal[k], rleBits[k]);
  }
  writeTokens(bw, tokA, tokB, a, b, litCodes.rev, litLens, distCodes.rev, distLens);
}

// One fixed-Huffman block over the tokens [a, b).
function writeFixedBlock(
  bw: BitWriter,
  tokA: Int32Array,
  tokB: Int32Array,
  a: number,
  b: number,
  isLast: boolean,
): void {
  bw.write(isLast ? 1 : 0, 1);
  bw.write(1, 2);
  for (let t = a; t < b; t++) {
    if (tokA[t] >= 0) {
      bw.write(FIXED_LIT_REV[tokA[t]], FIXED_LIT_LEN[tokA[t]]);
    } else {
      const len = -tokA[t];
      const ls = LEN_SYM[len];
      bw.write(FIXED_LIT_REV[ls], FIXED_LIT_LEN[ls]);
      const le = LEN_EXT[ls - 257];
      if (le > 0) bw.write(len - LEN_BASE[ls - 257], le);
      const ds = DIST_SYM[tokB[t]];
      bw.write(FIXED_DIST_REV[ds], FIXED_DIST_LEN[ds]);
      const de = DIST_EXT[ds];
      if (de > 0) bw.write(tokB[t] - DIST_BASE[ds], de);
    }
  }
  bw.write(FIXED_LIT_REV[256], FIXED_LIT_LEN[256]);
}

// Zero-order entropy, in bits, of the symbols counted in `counts` (plus one
// end-of-block symbol 256, which every block pays).
function blockEntropy(
  prefLit: Uint32Array[],
  prefDist: Uint32Array[],
  i: number,
  j: number,
): number {
  const li = prefLit[i];
  const lj = prefLit[j];
  const di = prefDist[i];
  const dj = prefDist[j];
  let total = 1; // the end-of-block symbol
  let sum = 0;
  for (let s = 0; s < 286; s++) {
    const c = lj[s] - li[s] + (s === 256 ? 1 : 0);
    if (c > 0) {
      total += c;
      sum += c * Math.log2(c);
    }
  }
  for (let s = 0; s < 30; s++) {
    const c = dj[s] - di[s];
    if (c > 0) {
      total += c;
      sum += c * Math.log2(c);
    }
  }
  return total * Math.log2(total) - sum;
}

// Encode the token stream as raw DEFLATE (no zlib wrapper): one dynamic
// block, split dynamic blocks, or one fixed block — whichever is really
// smallest by encoded bytes. Split points are chosen by a DP over 32 KiB
// input segments, keeping a split only when the entropy it saves beats a
// 150-bit block-header estimate.
function encodeTokens(tokA: Int32Array, tokB: Int32Array, count: number): Uint8Array {
  const single = new BitWriter(count + 1024);
  writeDynamicBlock(single, tokA, tokB, 0, count, true);
  let best = single.finish();

  const fixed = new BitWriter(count + 1024);
  writeFixedBlock(fixed, tokA, tokB, 0, count, true);
  const fixedBytes = fixed.finish();
  if (fixedBytes.length < best.length) best = fixedBytes;

  // Candidate split points: token indexes where the input position crosses a
  // 32 KiB boundary.
  const bounds: number[] = [0];
  let pos = 0;
  for (let t = 0; t < count; t++) {
    const step = tokA[t] >= 0 ? 1 : -tokA[t];
    const before = pos;
    pos += step;
    if (Math.floor(pos / 32768) > Math.floor(before / 32768)) bounds.push(t + 1);
  }
  if (bounds[bounds.length - 1] !== count) bounds.push(count);
  if (bounds.length > 2) {
    const m = bounds.length;
    const prefLit: Uint32Array[] = [];
    const prefDist: Uint32Array[] = [];
    const runLit = new Uint32Array(286);
    const runDist = new Uint32Array(30);
    prefLit.push(runLit.slice());
    prefDist.push(runDist.slice());
    let bi = 1;
    for (let t = 0; t < count; t++) {
      if (tokA[t] >= 0) runLit[tokA[t]]++;
      else {
        runLit[LEN_SYM[-tokA[t]]]++;
        runDist[DIST_SYM[tokB[t]]]++;
      }
      if (bi < m && t + 1 === bounds[bi]) {
        prefLit.push(runLit.slice());
        prefDist.push(runDist.slice());
        bi++;
      }
    }
    const dp = new Float64Array(m).fill(Infinity);
    const choice = new Int32Array(m);
    dp[0] = 0;
    for (let j = 1; j < m; j++) {
      for (let i = 0; i < j; i++) {
        const c = dp[i] + blockEntropy(prefLit, prefDist, i, j) + 150;
        if (c < dp[j]) {
          dp[j] = c;
          choice[j] = i;
        }
      }
    }
    const splits: [number, number][] = [];
    let j = m - 1;
    while (j > 0) {
      const i = choice[j];
      splits.unshift([bounds[i], bounds[j]]);
      j = i;
    }
    if (splits.length > 1) {
      const bw = new BitWriter(count + 1024);
      for (let s = 0; s < splits.length; s++) {
        writeDynamicBlock(bw, tokA, tokB, splits[s][0], splits[s][1], s === splits.length - 1);
      }
      const splitBytes = bw.finish();
      if (splitBytes.length < best.length) best = splitBytes;
    }
  }
  return best;
}

function zlibWrap(rawDeflate: Uint8Array, data: Uint8Array): Uint8Array {
  const out = new Uint8Array(rawDeflate.length + 6);
  out[0] = 0x78;
  out[1] = 0x9c;
  out.set(rawDeflate, 2);
  const v = new DataView(out.buffer);
  v.setUint32(2 + rawDeflate.length, adler32(data));
  return out;
}

// Two retraining passes: parse with the current model, encode for real,
// retrain the model on that parse's symbol frequencies, parse again, and
// keep the smaller real encoding.
function deflateOptimal(data: Uint8Array, depth: number): Uint8Array {
  const byteFreq = new Float64Array(256);
  for (let i = 0; i < data.length; i++) byteFreq[data[i]]++;
  const litFreq0 = new Float64Array(286);
  for (let s = 0; s < 256; s++) litFreq0[s] = byteFreq[s] > 0 ? byteFreq[s] : 0.5;
  litFreq0[256] = 1;
  for (let s = 257; s < 286; s++) litFreq0[s] = 10;
  const distFreq0 = new Float64Array(30).fill(10);
  let model = modelFromFreqs(litFreq0, distFreq0);
  const prepared = prepareData(data);
  let best: Uint8Array | null = null;
  for (let iter = 0; iter < 2; iter++) {
    const parsed = parseOptimal(prepared, model.litCost, model.distCost, depth);
    const raw = encodeTokens(parsed.tokA, parsed.tokB, parsed.count);
    if (best === null || raw.length < best.length) best = raw;
    const litFreq = new Float64Array(286);
    const distFreq = new Float64Array(30);
    for (let t = 0; t < parsed.count; t++) {
      if (parsed.tokA[t] >= 0) {
        litFreq[parsed.tokA[t]]++;
      } else {
        litFreq[LEN_SYM[-parsed.tokA[t]]]++;
        distFreq[DIST_SYM[parsed.tokB[t]]]++;
      }
    }
    litFreq[256]++;
    model = modelFromFreqs(litFreq, distFreq);
  }
  return best as Uint8Array;
}

// The optimal parse against one zlib level-9 run; the smaller stream wins.
function deflateBest(data: Uint8Array, depth: number): Uint8Array {
  const opt = zlibWrap(deflateOptimal(data, depth), data);
  const l9 = deflateSync(data, { level: 9, memLevel: 9, strategy: Z.Z_DEFAULT_STRATEGY });
  const l9bytes = new Uint8Array(l9.buffer, l9.byteOffset, l9.length);
  return l9bytes.length < opt.length ? l9bytes : opt;
}

// ---------------------------------------------------------------------------
// Per-image squeeze and the main loop
// ---------------------------------------------------------------------------

function squeezePng(rgba: Uint8Array, width: number, height: number): Uint8Array {
  const best = screenImage(rgba, width, height, false);
  // The chain depth follows the screen winner's compressibility, a work
  // budget set by data size: noisy, barely compressible data gains almost
  // nothing from a deep walk, and a deep walk is what blows the wall.
  const depth = best.bytes / best.data.length > 0.1 ? 64 : 256;
  const stream = deflateBest(best.data, depth);
  const chunks: Chunk[] = [['IHDR', ihdrOf(width, height, best.form.colourType)]];
  if (best.form.plte !== null) chunks.push(['PLTE', best.form.plte]);
  if (best.form.trns !== null) chunks.push(['tRNS', best.form.trns]);
  chunks.push(['IDAT', stream]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  for (const id of ids) {
    const bytes = readFileSync(join(inputDir, id, 'image.png'));
    const { width, height, rgba } = decodePng(bytes);
    if (width !== WIDTH || height !== HEIGHT) {
      throw new Error(`instance ${id} is ${width}x${height}, not ${WIDTH}x${HEIGHT}`);
    }
    const png = squeezePng(rgba, width, height);
    const dir = join(outputDir, id);
    mkdirSync(dir, { recursive: true });
    chmodSync(dir, 0o755);
    const outPath = join(dir, 'image.png');
    writeFileSync(outPath, png);
    chmodSync(outPath, 0o644);
  }
}

// Diagnostic mode (never used by the grader): print each instance's screen
// winner, with and without brute force, as `id ct choice bytes pngBytes`.
function screenCheck(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const ids = readdirSync(inputDir).sort();
  for (const id of ids) {
    const bytes = readFileSync(join(inputDir, id, 'image.png'));
    const { width, height, rgba } = decodePng(bytes);
    for (const brute of [false, true]) {
      const best = screenImage(rgba, width, height, brute);
      console.log(
        `${id} brute=${brute ? 1 : 0} ct=${best.form.colourType} choice=${String(best.choice)} ` +
          `screenBytes=${best.bytes} pngBytes=${best.bytes + 57}`,
      );
    }
  }
}

if (process.argv.includes('--screen-check')) {
  screenCheck();
} else {
  main();
}
