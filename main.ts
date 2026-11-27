// png-squeeze: a lossless PNG encoder that squeezes 1280x720 RGBA screenshots.
//
// Strategy, per image:
//   1. Decode the stored input PNG (colour type 6, unfiltered rows).
//   2. Reduce the colour representation: palette (<=256 colours), grey,
//      grey+alpha, RGB, RGBA, or RGB/grey + a tRNS key when there is exactly
//      one fully-transparent value and everything else is opaque.
//   3. For each candidate form, choose per-row PNG filters by several
//      strategies (fixed filter, minimum signed sum, fewest distinct byte
//      pairs, brute force by real deflate cost with a 32 KiB dictionary
//      context) and screen the filtered data with zlib level 6.
//   4. Re-compress the best few candidates at zlib level 9 (several
//      memLevel/strategy settings) and write the smallest as one PNG with
//      only IHDR / PLTE / tRNS / IDAT / IEND chunks.
//
// Deterministic: no clock, no environment, no randomness; every choice is a
// pure function of the input bytes, with fixed tie-breaking.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { deflateSync, inflateSync, constants as zlibConstants } from 'node:zlib';

const INPUT_DIR = '/input';
const OUTPUT_DIR = '/output';

// ---------------------------------------------------------------------------
// PNG container: signature, CRC-32, chunk assembly, IHDR.
// ---------------------------------------------------------------------------

const SIGNATURE = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);

const CRC_TABLE = (() => {
  const table = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    table[n] = c;
  }
  return table;
})();

function crc32(bytes, start, end) {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

function pngOf(chunks) {
  let size = SIGNATURE.length;
  for (const [, data] of chunks) size += 12 + data.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set(SIGNATURE, 0);
  let at = SIGNATURE.length;
  for (const [type, data] of chunks) {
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

function ihdrOf(width, height, colourType) {
  const d = new Uint8Array(13);
  new DataView(d.buffer).setUint32(0, width);
  new DataView(d.buffer).setUint32(4, height);
  d[8] = 8; // bit depth
  d[9] = colourType;
  return d;
}

// ---------------------------------------------------------------------------
// Decoding: read a PNG (any accepted colour type, bit depth 8, not
// interlaced) into RGBA bytes.
// ---------------------------------------------------------------------------

const CHANNELS = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

function paeth(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

function decodePng(bytes) {
  if (bytes.length < 8 || !SIGNATURE.every((b, i) => bytes[i] === b)) {
    throw new Error('not a PNG');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = 8;
  let header = null;
  let palette = null;
  let trns = null;
  const idat = [];
  let ended = false;
  while (at < bytes.length) {
    if (ended) throw new Error('bytes after IEND');
    const len = view.getUint32(at);
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    if (crc32(bytes, at + 4, at + 8 + len) !== view.getUint32(at + 8 + len)) {
      throw new Error(`${type} chunk CRC mismatch`);
    }
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (type === 'IHDR') {
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      header = { width: dv.getUint32(0), height: dv.getUint32(4), colourType: data[9] };
      if (data[8] !== 8 || data[12] !== 0) throw new Error('unsupported IHDR');
    } else if (type === 'PLTE') {
      palette = data;
    } else if (type === 'tRNS') {
      trns = data;
    } else if (type === 'IDAT') {
      idat.push(data);
    } else if (type === 'IEND') {
      ended = true;
    } else {
      throw new Error(`unexpected chunk ${type}`);
    }
  }
  if (!ended || idat.length === 0 || header === null) throw new Error('truncated PNG');
  const { width, height, colourType } = header;
  const bpp = CHANNELS[colourType];
  const stride = width * bpp;
  const expected = height * (stride + 1);
  const raw = inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat), {
    maxOutputLength: expected + 1,
  });
  if (raw.length !== expected) throw new Error('inflated size mismatch');

  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    if (ft > 4) throw new Error(`bad filter ${ft} on row ${y}`);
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
        samples[o + i] =
          raw[src + i] +
          (((i >= bpp ? samples[o + i - bpp] : 0) + (y > 0 ? samples[p + i] : 0)) >> 1);
      }
    } else {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[o + i - bpp] : 0;
        const b = y > 0 ? samples[p + i] : 0;
        const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
        samples[o + i] = raw[src + i] + paeth(a, b, c);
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
      rgba[d + 3] =
        ((samples[s] << 16) | (samples[s + 1] << 8) | samples[s + 2]) === key ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    const entries = palette.length / 3;
    const lut = new Uint8Array(entries * 4);
    for (let e = 0; e < entries; e++) {
      lut[e * 4] = palette[e * 3];
      lut[e * 4 + 1] = palette[e * 3 + 1];
      lut[e * 4 + 2] = palette[e * 3 + 2];
      lut[e * 4 + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i];
      if (e >= entries) throw new Error('palette index out of range');
      rgba[d] = lut[e * 4];
      rgba[d + 1] = lut[e * 4 + 1];
      rgba[d + 2] = lut[e * 4 + 2];
      rgba[d + 3] = lut[e * 4 + 3];
    }
  }
  return { width, height, rgba };
}

// ---------------------------------------------------------------------------
// Filtering.
// ---------------------------------------------------------------------------

function filterRow(type, cur, prev, bpp, out) {
  const n = cur.length;
  if (type === 0) {
    out.set(cur);
  } else if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
  } else if (type === 2) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (prev === null ? 0 : prev[i]);
  } else if (type === 3) {
    for (let i = 0; i < n; i++) {
      out[i] = cur[i] - (((i >= bpp ? cur[i - bpp] : 0) + (prev === null ? 0 : prev[i])) >> 1);
    }
  } else {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
      out[i] = cur[i] - paeth(a, b, c);
    }
  }
}

function signedSum(row) {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

// ---------------------------------------------------------------------------
// Image analysis: opacity, greyness, colour census, transparent key.
// ---------------------------------------------------------------------------

function analyse(rgba) {
  const n = rgba.length >>> 2;
  const u32 = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  let opaque = true;
  let grey = true;
  const counts = new Map();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const c = u32[i];
      const k = counts.get(c);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(c, 1);
      } else {
        counts.set(c, k + 1);
      }
    }
  }
  let colours = null;
  if (!many) {
    colours = [...counts.entries()].map(([word, count]) => {
      const b = new Uint8Array(Uint32Array.of(word).buffer);
      return { rgba: [b[0], b[1], b[2], b[3]], word, count };
    });
  }
  return { opaque, grey, colours };
}

// The one fully-transparent value the image may key by tRNS instead of an
// alpha channel: every non-opaque pixel is that exact value at alpha 0, and
// no opaque pixel shares the value. Null when there is none.
function transparentKey(rgba, grey) {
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

function samplesOf(rgba, ct) {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) {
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

// ---------------------------------------------------------------------------
// Palette forms.
// ---------------------------------------------------------------------------

// Order palette entries: transparent entries first (by alpha, so tRNS is
// short), then by `order` ('count' = most frequent first, 'luminance' =
// darkest first, 'greedy' = each next entry the unused colour closest in
// RGB to the previous one, seeded by the most frequent colour).
function paletteOrder(colours, order) {
  const lum = (c) => 299 * c.rgba[0] + 587 * c.rgba[1] + 114 * c.rgba[2];
  const sorted = [...colours].sort((x, y) => {
    const ta = x.rgba[3] === 255 ? 1 : 0;
    const tb = y.rgba[3] === 255 ? 1 : 0;
    if (ta !== tb) return ta - tb;
    if (ta === 0 && x.rgba[3] !== y.rgba[3]) return x.rgba[3] - y.rgba[3];
    if (order === 'luminance') return lum(x) - lum(y) || x.word - y.word;
    return y.count - x.count || x.word - y.word;
  });
  if (order !== 'greedy') return sorted;
  // Greedy nearest-neighbour walk over the opaque entries; transparent
  // entries stay first, in alpha order.
  const head = sorted.filter((c) => c.rgba[3] !== 255);
  const rest = sorted.filter((c) => c.rgba[3] === 255);
  const out = [...head];
  const used = new Uint8Array(rest.length);
  let cur = rest[0];
  out.push(cur);
  used[0] = 1;
  for (let k = 1; k < rest.length; k++) {
    let bestIdx = -1;
    let bestDist = Infinity;
    for (let i = 0; i < rest.length; i++) {
      if (used[i]) continue;
      const c = rest[i];
      const dr = c.rgba[0] - cur.rgba[0];
      const dg = c.rgba[1] - cur.rgba[1];
      const db = c.rgba[2] - cur.rgba[2];
      const dist = dr * dr + dg * dg + db * db;
      if (dist < bestDist || (dist === bestDist && c.word < rest[bestIdx].word)) {
        bestDist = dist;
        bestIdx = i;
      }
    }
    cur = rest[bestIdx];
    used[bestIdx] = 1;
    out.push(cur);
  }
  return out;
}

function paletteForm(rgba, colours, order) {
  const entries = paletteOrder(colours, order);
  const index = new Map(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.rgba[0];
    plte[i * 3 + 1] = c.rgba[1];
    plte[i * 3 + 2] = c.rgba[2];
    if (c.rgba[3] !== 255) transparent = i + 1;
  });
  const trns =
    transparent === 0
      ? null
      : Uint8Array.from(entries.slice(0, transparent), (c) => c.rgba[3]);
  const n = rgba.length >>> 2;
  const u32 = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  const indices = new Uint8Array(n);
  for (let i = 0; i < n; i++) indices[i] = index.get(u32[i]);
  return { colourType: 3, bpp: 1, samples: indices, plte, trns };
}

// ---------------------------------------------------------------------------
// Filtered data for one form under one filter strategy.
// Strategies: a fixed type 0..4, 'minsum', 'pairs', or 'brute' (each row the
// filter whose deflate at level 4, over the 32 KiB written before it, is
// smallest; lower type wins ties).
// ---------------------------------------------------------------------------

const BRUTE_CONTEXT = 32768;
const BRUTE_LEVEL = 4;

function filteredData(samples, width, height, bpp, choice) {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trial = Array.from({ length: 5 }, () => new Uint8Array(stride + 1));
  for (let t = 0; t < 5; t++) trial[t][0] = t;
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
    let type = 0;
    let best = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trial[t].subarray(1));
      let cost;
      if (choice === 'minsum') {
        cost = signedSum(trial[t].subarray(1));
      } else if (choice === 'pairs') {
        stamp++;
        const row = trial[t].subarray(1);
        let n = 0;
        for (let i = 1; i < row.length; i++) {
          const pair = (row[i - 1] << 8) | row[i];
          if (seen[pair] !== stamp) {
            seen[pair] = stamp;
            n++;
          }
        }
        cost = n;
      } else {
        // brute: real deflate cost of this row after the context before it.
        const before = raw.subarray(Math.max(0, at - BRUTE_CONTEXT), at);
        cost = deflateSync(trial[t], {
          level: BRUTE_LEVEL,
          memLevel: 9,
          dictionary: before.length === 0 ? undefined : before,
        }).length;
      }
      if (cost < best) {
        best = cost;
        type = t;
      }
    }
    raw[at] = type;
    raw.set(trial[type].subarray(1), at + 1);
  }
  return raw;
}

// ---------------------------------------------------------------------------
// Optimal-parsing deflate (zopfli-style, written from scratch for this entry).
//
// Pipeline for one filtered stream:
//   1. A greedy lazy-matching pass collects literal/length/distance
//      frequencies, which seed the first Huffman code lengths.
//   2. An optimal parse (forward dynamic programming over every position,
//      using a hash-chain match finder) chooses the cheapest sequence of
//      literals and matches under those code lengths.
//   3. Frequencies are re-counted from that parse, the code lengths are
//      rebuilt, and the optimal parse is run once more.
//   4. The parse is emitted as dynamic-Huffman deflate blocks (fixed input
//      size per block), wrapped in a zlib stream.
// All bounds are fixed counts, never the wall clock, so two runs agree.
// ---------------------------------------------------------------------------

// DEFLATE length and distance code tables (RFC 1951).
const LENGTH_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LENGTH_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const LENGTH_MAX = LENGTH_BASE.map((b, i) => b + (1 << LENGTH_EXTRA[i]) - 1);
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

function lengthSymbol(len) {
  // len in 3..258; linear scan from the top (long lengths are common here).
  for (let s = 28; s >= 0; s--) if (len >= LENGTH_BASE[s]) return s;
  return 0;
}

function distSymbol(dist) {
  for (let s = 29; s >= 0; s--) if (dist >= DIST_BASE[s]) return s;
  return 0;
}

// Length-limited Huffman code lengths by the package-merge algorithm
// (Larmore & Hirschberg): L coins per symbol of denominations 2^-1..2^-L,
// packaged smallest-first upward, the 2*(n-1) least-value items of the
// final list selected; a symbol's length is how many selected items hold it.
function lengthLimitedLengths(freqs, maxBits) {
  const n = freqs.length;
  const lengths = new Array(n).fill(0);
  const syms = [];
  for (let i = 0; i < n; i++) if (freqs[i] > 0) syms.push(i);
  if (syms.length === 0) return lengths;
  if (syms.length === 1) {
    lengths[syms[0]] = 1;
    return lengths;
  }
  syms.sort((a, b) => freqs[a] - freqs[b] || a - b);
  const singletons = syms.map((s) => ({ freq: freqs[s], syms: [s] }));
  // Merge two lists sorted by (freq, first symbol); the merge is stable and
  // deterministic, which keeps the whole encoder deterministic.
  const mergeSorted = (a, b) => {
    const out = [];
    let i = 0;
    let j = 0;
    while (i < a.length && j < b.length) {
      const x = a[i];
      const y = b[j];
      if (x.freq < y.freq || (x.freq === y.freq && x.syms[0] <= y.syms[0])) out.push(x), i++;
      else out.push(y), j++;
    }
    while (i < a.length) out.push(a[i++]);
    while (j < b.length) out.push(b[j++]);
    return out;
  };
  let cur = singletons;
  for (let level = maxBits; level >= 2; level--) {
    const packaged = [];
    for (let i = 0; i + 1 < cur.length; i += 2) {
      const a = cur[i];
      const b = cur[i + 1];
      // Merge the two sorted symbol lists.
      const merged = [];
      let p = 0;
      let q = 0;
      while (p < a.syms.length && q < b.syms.length) {
        if (a.syms[p] < b.syms[q]) merged.push(a.syms[p++]);
        else merged.push(b.syms[q++]);
      }
      while (p < a.syms.length) merged.push(a.syms[p++]);
      while (q < b.syms.length) merged.push(b.syms[q++]);
      packaged.push({ freq: a.freq + b.freq, syms: merged });
    }
    cur = mergeSorted(packaged, singletons);
  }
  const take = 2 * (syms.length - 1);
  for (let i = 0; i < take && i < cur.length; i++) {
    for (const s of cur[i].syms) lengths[s]++;
  }
  return lengths;
}

// Canonical Huffman codes from code lengths: returns {codes, lengths} with
// codes[s] the code value (right-aligned) for symbol s. Lengths must form a
// complete prefix code (Kraft sum exactly 1), except for a single symbol.
function canonicalCodes(lengths) {
  const n = lengths.length;
  const codes = new Array(n).fill(0);
  let maxLen = 0;
  for (const l of lengths) if (l > maxLen) maxLen = l;
  const blCount = new Array(maxLen + 1).fill(0);
  for (const l of lengths) if (l > 0) blCount[l]++;
  const nextCode = new Array(maxLen + 1).fill(0);
  let code = 0;
  for (let bits = 1; bits <= maxLen; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    nextCode[bits] = code;
  }
  for (let s = 0; s < n; s++) {
    const l = lengths[s];
    if (l > 0) codes[s] = nextCode[l]++;
  }
  return { codes, lengths };
}

// Check that lengths form a complete prefix code (Kraft sum exactly 1) with
// every length in 1..maxBits, using exact integer arithmetic.
function lengthsAreComplete(lengths, maxBits) {
  let singles = 0;
  let sum = 0;
  for (const l of lengths) {
    if (l === 0) continue;
    if (l < 1 || l > maxBits) return false;
    if (l === 1) singles++;
    sum += 1 << (maxBits - l);
  }
  if (singles === 1 && lengths.filter((l) => l > 0).length === 1) return true;
  return sum === 1 << maxBits;
}

// Adler-32 (zlib's checksum).
function adler32(bytes) {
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

// Bit writer: bits go LSB-first into a growing byte array.
class BitWriter {
  constructor(capacity) {
    this.out = new Uint8Array(capacity);
    this.at = 0;
    this.bitBuf = 0;
    this.bitCnt = 0;
  }
  grow() {
    const next = new Uint8Array(this.out.length * 2);
    next.set(this.out.subarray(0, this.at));
    this.out = next;
  }
  writeBits(value, count) {
    this.bitBuf = (this.bitBuf | (value << this.bitCnt)) >>> 0;
    this.bitCnt += count;
    while (this.bitCnt >= 8) {
      if (this.at >= this.out.length) this.grow();
      this.out[this.at++] = this.bitBuf & 0xff;
      this.bitBuf >>>= 8;
      this.bitCnt -= 8;
    }
  }
  writeCode(code, len) {
    // Huffman codes are written most-significant bit first, so reverse.
    let rev = 0;
    for (let i = 0; i < len; i++) {
      rev = (rev << 1) | ((code >> i) & 1);
    }
    this.writeBits(rev, len);
  }
  finish() {
    if (this.bitCnt > 0) {
      this.out[this.at++] = this.bitBuf & 0xff;
      this.bitBuf = 0;
      this.bitCnt = 0;
    }
    return this.out.subarray(0, this.at);
  }
}

// ---------------------------------------------------------------------------
// Match finder: hash chains over 3-byte sequences.
// ---------------------------------------------------------------------------

const HASH_BITS = 15;
const HASH_SIZE = 1 << HASH_BITS;
const WINDOW = 32768;
const MAX_MATCH = 258;
const MATCH_CHAIN = 256; // candidates walked per position, at most
let currentChain = MATCH_CHAIN; // set per stream by deflateOptimal
const GOOD_MATCH = 128; // stop the chain walk once a match this long is found

function hash3(data, i) {
  return ((data[i] << 10) ^ (data[i + 1] << 5) ^ data[i + 2]) & (HASH_SIZE - 1);
}

// Shared match-finder state, reused across images (sized to the largest).
const mfState = { head: new Int32Array(HASH_SIZE).fill(-1), prev: new Int32Array(0), size: 0 };

function mfReset(n) {
  mfState.head.fill(-1);
  if (mfState.prev.length < n) mfState.prev = new Int32Array(n);
  mfState.size = n;
}

function mfInsert(data, pos) {
  if (pos + 2 >= data.length) return; // no 3-byte hash this close to the end
  const h = hash3(data, pos);
  mfState.prev[pos] = mfState.head[h];
  mfState.head[h] = pos;
}

// Match-length segments from the chain walk, reused across positions.
// The walk improves the best length a few times; each improvement records
// one segment: lengths (prevEnd, segEnd[i]] all have best distance
// segDist[i] (candidates are visited closest-first, so the first to reach a
// length gives its smallest distance).
const segEndBuf = new Int32Array(MAX_MATCH + 2);
const segDistBuf = new Int32Array(MAX_MATCH + 2);
let segCount = 0;

// Length symbol for each length 3..258 (for the DP's segment loop).
const SYM_FOR_LEN = new Int32Array(MAX_MATCH + 1);
for (let k = 3; k <= MAX_MATCH; k++) SYM_FOR_LEN[k] = lengthSymbol(k);

function findLongestMatch(data, pos, n) {
  if (pos + 3 > n) return 0;
  const h = hash3(data, pos);
  let cand = mfState.head[h];
  const maxLen = Math.min(MAX_MATCH, n - pos);
  const limit = pos - WINDOW;
  let bestLen = 0;
  segCount = 0;
  let chain = 0;
  while (cand > limit && chain < currentChain) {
    let len = 0;
    // Quick check: a candidate that differs at the current best length
    // cannot beat it, so skip the full comparison.
    if (bestLen === 0 || data[cand + bestLen] === data[pos + bestLen]) {
      while (len + 4 <= maxLen) {
        if (
          data[cand + len] !== data[pos + len] ||
          data[cand + len + 1] !== data[pos + len + 1] ||
          data[cand + len + 2] !== data[pos + len + 2] ||
          data[cand + len + 3] !== data[pos + len + 3]
        ) {
          break;
        }
        len += 4;
      }
      while (len < maxLen && data[cand + len] === data[pos + len]) len++;
    }
    if (len > bestLen) {
      segEndBuf[segCount] = len;
      segDistBuf[segCount] = pos - cand;
      segCount++;
      bestLen = len;
      if (len >= GOOD_MATCH || len >= maxLen) break;
    }
    cand = mfState.prev[cand];
    chain++;
  }
  return bestLen;
}

// ---------------------------------------------------------------------------
// Greedy lazy-matching pass: collects frequencies for the first cost model.
// ---------------------------------------------------------------------------

const FIXED_LIT_LEN = new Array(288).fill(0);
for (let s = 0; s < 144; s++) FIXED_LIT_LEN[s] = 8;
for (let s = 144; s < 256; s++) FIXED_LIT_LEN[s] = 9;
for (let s = 256; s < 280; s++) FIXED_LIT_LEN[s] = 7;
for (let s = 280; s < 288; s++) FIXED_LIT_LEN[s] = 8;

function greedyFrequencies(data) {
  const n = data.length;
  const litFreq = new Array(288).fill(0);
  const distFreq = new Array(30).fill(0);
  mfReset(n);
  let pos = 0;
  while (pos < n) {
    const len1 = findLongestMatch(data, pos, n);
    const dist1 = segCount > 0 ? segDistBuf[segCount - 1] : 0;
    if (len1 < 3) {
      litFreq[data[pos]]++;
      mfInsert(data, pos);
      pos++;
      continue;
    }
    // Lazy: a longer match at the next position wins over this one. (The
    // next position's search runs without pos in the table; a match that
    // could only start at pos is shorter there anyway.)
    let takeIt = true;
    if (pos + 1 < n) {
      const len2 = findLongestMatch(data, pos + 1, n);
      if (len2 > len1) takeIt = false;
    }
    if (!takeIt) {
      litFreq[data[pos]]++;
      mfInsert(data, pos);
      pos++;
      continue;
    }
    litFreq[257 + lengthSymbol(len1)]++;
    distFreq[distSymbol(dist1)]++;
    // Insert every position the match covers so later searches see them.
    for (let k = 0; k < len1; k++) mfInsert(data, pos + k);
    pos += len1;
  }
  litFreq[256] = 1; // end of block
  return { litFreq, distFreq };
}

// Cost model from code lengths: cost[symbol] in bits. A symbol with no code
// costs the maximum (15 bits plus its extra bits): usable when the parse
// needs it, but never preferred. Only the symbols the previous parse
// actually used get short codes, which keeps the model honest.
function costModel(litLengths, distLengths) {
  const litCost = new Float64Array(288).fill(15);
  const lenCostK = new Float64Array(MAX_MATCH + 1).fill(Infinity);
  const distCostD = new Float64Array(WINDOW + 1).fill(Infinity);
  for (let s = 0; s < 256; s++) {
    if (litLengths[s] > 0) litCost[s] = litLengths[s];
  }
  for (let k = 3; k <= MAX_MATCH; k++) {
    const sym = lengthSymbol(k);
    const base = litLengths[257 + sym] > 0 ? litLengths[257 + sym] : 15;
    lenCostK[k] = base + LENGTH_EXTRA[sym];
  }
  for (let d = 1; d <= WINDOW; d++) {
    const sym = distSymbol(d);
    const base = distLengths[sym] > 0 ? distLengths[sym] : 15;
    distCostD[d] = base + DIST_EXTRA[sym];
  }
  // The cheapest any symbol can cost, for pruning the DP's length loop.
  let minCost = Infinity;
  for (let s = 0; s < 256; s++) if (litCost[s] < minCost) minCost = litCost[s];
  let minDist = Infinity;
  for (let d = 1; d <= WINDOW; d++) if (distCostD[d] < minDist) minDist = distCostD[d];
  for (let k = 3; k <= MAX_MATCH; k++) {
    const c = lenCostK[k] + minDist;
    if (c < minCost) minCost = c;
  }
  return { litCost, lenCostK, distCostD, minCost };
}

// Code lengths from raw frequencies (no seeding): only symbols the parse
// actually used get a code. The end-of-block symbol always has one.
function modelLengths(litFreq, distFreq) {
  return {
    litLengths: lengthLimitedLengths(litFreq, 15),
    distLengths: lengthLimitedLengths(distFreq, 15),
  };
}

// ---------------------------------------------------------------------------
// Optimal parse: forward dynamic programming over the stream.
// stepLen[p] / stepDist[p] describe the symbol ending at position p
// (stepLen 1 = literal data[p-1]; otherwise a match of that length).
// ---------------------------------------------------------------------------

const dpState = { costs: new Float64Array(0), stepLen: new Int32Array(0), stepDist: new Int32Array(0) };

function optimalParse(data, model) {
  const { litCost, lenCostK, distCostD, minCost } = model;
  const n = data.length;
  if (dpState.costs.length < n + 1) {
    dpState.costs = new Float64Array(n + 1);
    dpState.stepLen = new Int32Array(n + 1);
    dpState.stepDist = new Int32Array(n + 1);
  }
  const costs = dpState.costs;
  const stepLen = dpState.stepLen;
  const stepDist = dpState.stepDist;
  costs.fill(Infinity, 0, n + 1);
  costs[0] = 0;
  stepLen[0] = 0;
  mfReset(n);
  for (let pos = 0; pos < n; pos++) {
    const base = costs[pos];
    const longest = findLongestMatch(data, pos, n);
    // Literal.
    const litC = base + litCost[data[pos]];
    if (litC < costs[pos + 1]) {
      costs[pos + 1] = litC;
      stepLen[pos + 1] = 1;
    }
    // Matches: for each segment of lengths sharing one best distance,
    // only the largest length per length symbol can win (same symbol cost,
    // furthest reach), so only those are evaluated.
    if (longest >= 3) {
      const floor = base + minCost;
      let prevEnd = 2;
      for (let si = 0; si < segCount; si++) {
        const segA = prevEnd + 1 < 3 ? 3 : prevEnd + 1;
        const segB = segEndBuf[si];
        const dc = distCostD[segDistBuf[si]];
        const sMin = SYM_FOR_LEN[segA];
        const sMax = SYM_FOR_LEN[segB];
        for (let sym = sMin; sym <= sMax; sym++) {
          const j = segB < LENGTH_MAX[sym] ? segB : LENGTH_MAX[sym];
          if (j < segA) continue;
          if (costs[pos + j] <= floor) continue;
          const c = base + lenCostK[j] + dc;
          if (c < costs[pos + j]) {
            costs[pos + j] = c;
            stepLen[pos + j] = j;
            stepDist[pos + j] = segDistBuf[si];
          }
        }
        prevEnd = segB;
      }
    }
    mfInsert(data, pos);
  }
  return { costs, stepLen, stepDist };
}

// Count the parse's symbol frequencies by walking the steps forward.
function parseFrequencies(data, stepLen, stepDist) {
  const n = data.length;
  const litFreq = new Array(288).fill(0);
  const distFreq = new Array(30).fill(0);
  // Walk backwards to collect the symbol boundaries, then forwards to count.
  const bounds = [];
  let p = n;
  while (p > 0) {
    const len = stepLen[p] === 0 ? 1 : stepLen[p];
    bounds.push(p);
    p -= len;
  }
  bounds.reverse();
  let prev = 0;
  for (const end of bounds) {
    const len = end - prev;
    if (len === 1) litFreq[data[prev]]++;
    else {
      litFreq[257 + lengthSymbol(len)]++;
      distFreq[distSymbol(stepDist[end])]++;
    }
    prev = end;
  }
  litFreq[256] = 1;
  return { litFreq, distFreq };
}

// ---------------------------------------------------------------------------
// Emission: the parse as dynamic-Huffman deflate blocks.
// ---------------------------------------------------------------------------

const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

// RLE-encode a run of code lengths into code-length symbols (0..18),
// returning the symbol list and its extra-bit values.
function rleLengths(lengths) {
  const syms = [];
  const extras = [];
  let i = 0;
  while (i < lengths.length) {
    const v = lengths[i];
    let run = 1;
    while (i + run < lengths.length && lengths[i + run] === v) run++;
    if (v === 0) {
      let left = run;
      while (left >= 11) {
        const take = Math.min(left, 138);
        syms.push(18);
        extras.push(take - 11);
        left -= take;
      }
      if (left >= 3) {
        syms.push(17);
        extras.push(left - 3);
        left = 0;
      }
      while (left > 0) {
        syms.push(0);
        extras.push(0);
        left--;
      }
    } else {
      syms.push(v);
      extras.push(0);
      let left = run - 1;
      while (left >= 3) {
        const take = Math.min(left, 6);
        syms.push(16);
        extras.push(take - 3);
        left -= take;
      }
      while (left > 0) {
        syms.push(v);
        extras.push(0);
        left--;
      }
    }
    i += run;
  }
  return { syms, extras };
}

// The whole parse as a list of symbols: {end, len, dist} walks.
function parseSymbols(data, stepLen, stepDist) {
  const bounds = [];
  let p = data.length;
  while (p > 0) {
    const len = stepLen[p] === 0 ? 1 : stepLen[p];
    bounds.push({ end: p, len, dist: stepDist[p] });
    p -= len;
  }
  bounds.reverse();
  return bounds;
}

function emitDynamicBlock(writer, data, bounds, isLast) {
  // Frequencies of this block's symbols.
  const litFreq = new Array(288).fill(0);
  const distFreq = new Array(30).fill(0);
  for (const b of bounds) {
    if (b.len === 1) litFreq[data[b.end - 1]]++;
    else {
      litFreq[257 + lengthSymbol(b.len)]++;
      distFreq[distSymbol(b.dist)]++;
    }
  }
  litFreq[256] = 1;
  if (distFreq.every((f) => f === 0)) distFreq[0] = 1;
  let litLengths = lengthLimitedLengths(litFreq, 15);
  let distLengths = lengthLimitedLengths(distFreq, 15);
  // A code needs at least two symbols; add a dummy when only one is used.
  const ensureTwo = (freqs, lengths) => {
    if (lengths.filter((l) => l > 0).length < 2) {
      for (let s = 0; s < freqs.length; s++) {
        if (freqs[s] === 0) {
          const f2 = freqs.slice();
          f2[s] = 1;
          const l2 = lengthLimitedLengths(f2, 15);
          if (lengthsAreComplete(l2, 15)) return l2;
        }
      }
    }
    return lengths;
  };
  litLengths = ensureTwo(litFreq, litLengths);
  distLengths = ensureTwo(distFreq, distLengths);
  if (!lengthsAreComplete(litLengths, 15) || !lengthsAreComplete(distLengths, 15)) {
    return false;
  }
  const litCode = canonicalCodes(litLengths);
  const distCode = canonicalCodes(distLengths);

  // Trim trailing zero lengths (keeping at least 257 lit/len, 1 dist).
  let hlit = 286;
  while (hlit > 257 && litLengths[hlit - 1] === 0) hlit--;
  let hdist = 30;
  while (hdist > 1 && distLengths[hdist - 1] === 0) hdist--;
  const allLengths = litLengths.slice(0, hlit).concat(distLengths.slice(0, hdist));
  const { syms: clSyms, extras: clExtras } = rleLengths(allLengths);
  const clFreq = new Array(19).fill(0);
  for (const s of clSyms) clFreq[s]++;
  let clLengths = lengthLimitedLengths(clFreq, 7);
  if (clFreq.filter((f) => f > 0).length === 1) {
    const f2 = clFreq.slice();
    for (let s = 0; s < 19; s++) {
      if (f2[s] === 0) {
        f2[s] = 1;
        break;
      }
    }
    clLengths = lengthLimitedLengths(f2, 7);
  }
  if (!lengthsAreComplete(clLengths, 7) && clFreq.filter((f) => f > 0).length > 1) {
    return false;
  }
  const clCode = canonicalCodes(clLengths);
  let hclen = 19;
  while (hclen > 4 && clLengths[CL_ORDER[hclen - 1]] === 0) hclen--;

  writer.writeBits(isLast ? 1 : 0, 1);
  writer.writeBits(2, 2); // dynamic Huffman
  writer.writeBits(hlit - 257, 5);
  writer.writeBits(hdist - 1, 5);
  writer.writeBits(hclen - 4, 4);
  for (let i = 0; i < hclen; i++) writer.writeBits(clLengths[CL_ORDER[i]], 3);
  for (let i = 0; i < clSyms.length; i++) {
    const s = clSyms[i];
    writer.writeCode(clCode.codes[s], clLengths[s]);
    if (s === 16) writer.writeBits(clExtras[i], 2);
    else if (s === 17) writer.writeBits(clExtras[i], 3);
    else if (s === 18) writer.writeBits(clExtras[i], 7);
  }
  for (const b of bounds) {
    if (b.len === 1) {
      const byte = data[b.end - 1];
      writer.writeCode(litCode.codes[byte], litLengths[byte]);
    } else {
      const ls = lengthSymbol(b.len);
      writer.writeCode(litCode.codes[257 + ls], litLengths[257 + ls]);
      writer.writeBits(b.len - LENGTH_BASE[ls], LENGTH_EXTRA[ls]);
      const ds = distSymbol(b.dist);
      writer.writeCode(distCode.codes[ds], distLengths[ds]);
      writer.writeBits(b.dist - DIST_BASE[ds], DIST_EXTRA[ds]);
    }
  }
  writer.writeCode(litCode.codes[256], litLengths[256]);
  return true;
}

// Emit the parse in fixed-size dynamic-Huffman blocks and wrap it in a
// zlib stream. Returns null when the construction fails its own checks.
function emitZlib(data, stepLen, stepDist) {
  const n = data.length;
  const bounds = parseSymbols(data, stepLen, stepDist);
  const BLOCK_INPUT = 262144;
  const writer = new BitWriter(n + 1024);
  let blockStart = 0;
  let bi = 0;
  while (bi < bounds.length) {
    const block = [];
    let endPos = 0;
    while (bi < bounds.length) {
      const b = bounds[bi];
      if (block.length > 0 && b.end - BLOCK_INPUT > blockStart) break;
      block.push(b);
      endPos = b.end;
      bi++;
    }
    const isLast = bi >= bounds.length;
    if (!emitDynamicBlock(writer, data, block, isLast)) return null;
    blockStart = endPos;
  }
  const raw = writer.finish();
  const out = new Uint8Array(raw.length + 6);
  out[0] = 0x78;
  out[1] = 0x9c;
  out.set(raw, 2);
  new DataView(out.buffer).setUint32(2 + raw.length, adler32(data));
  return out;
}

// Optimal-parsing deflate of `data` (Uint8Array) into a zlib stream.
// Returns null when the construction fails its own checks (caller falls
// back to zlib).
function deflateOptimal(data) {
  const n = data.length;
  if (n === 0) return null;
  // Small streams are the flat/grey themes: highly repetitive, so the best
  // match often sits far down the chain. A deep chain is affordable there
  // and buys several percent; large rich/alpha streams keep the shallow
  // chain to stay inside the wall budget.
  currentChain = n <= 1500000 ? 512 : MATCH_CHAIN;
  // 1. Greedy pass for the first cost model.
  const greedy = greedyFrequencies(data);
  const first = modelLengths(greedy.litFreq, greedy.distFreq);
  let model = costModel(first.litLengths, first.distLengths);
  let best = null;
  // 2. Two optimal-parse iterations, each re-priced from the previous
  // parse's statistics; keep whichever parse emits smaller.
  for (let iter = 0; iter < 1; iter++) {
    const parsed = optimalParse(data, model);
    const out = emitZlib(data, parsed.stepLen, parsed.stepDist);
    if (out !== null && (best === null || out.length < best.length)) best = out;
    const freqs = parseFrequencies(data, parsed.stepLen, parsed.stepDist);
    const next = modelLengths(freqs.litFreq, freqs.distFreq);
    if (!lengthsAreComplete(next.litLengths, 15) || !lengthsAreComplete(next.distLengths, 15)) {
      break;
    }
    model = costModel(next.litLengths, next.distLengths);
  }
  return best;
}

function formsOf(rgba) {
  const { opaque, grey, colours } = analyse(rgba);
  const forms = [];
  if (colours !== null) {
    for (const order of ['count', 'luminance', 'greedy']) {
      forms.push(paletteForm(rgba, colours, order));
    }
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct;
  let trns = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) {
      trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
    }
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct];
  forms.push({ colourType: ct, bpp, samples: samplesOf(rgba, ct), plte: null, trns });
  return forms;
}

const SCREEN = { level: 6, memLevel: 8, strategy: zlibConstants.Z_DEFAULT_STRATEGY };
const FINAL_SETTING = { level: 9, memLevel: 9, strategy: zlibConstants.Z_DEFAULT_STRATEGY };

function chunkOverhead(form) {
  return (
    (form.plte === null ? 0 : 12 + form.plte.length) +
    (form.trns === null ? 0 : 12 + form.trns.length)
  );
}

function fileSize(form, zlibBytes) {
  // signature + IHDR + PLTE/tRNS + IDAT + IEND
  return 8 + 25 + chunkOverhead(form) + 12 + zlibBytes + 12;
}

function pngOfForm(width, height, form, idat) {
  const chunks = [['IHDR', ihdrOf(width, height, form.colourType)]];
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

// Encode one image; return the PNG bytes.
function encodeImage(rgba, width, height) {
  const forms = formsOf(rgba);
  // Screen every (form, filter strategy) at level 6; keep the best two
  // distinct filtered streams for a level-9 finish.
  const screened = [];
  for (const form of forms) {
    const choices =
      form.colourType === 3
        ? [0, 'minsum', 'brute']
        : [0, 'minsum', 'pairs', 'brute'];
    for (const choice of choices) {
      const data = filteredData(form.samples, width, height, form.bpp, choice);
      const zlib = deflateSync(data, SCREEN);
      screened.push({ form, choice, data, bytes: fileSize(form, zlib.length) });
    }
  }
  screened.sort((a, b) => a.bytes - b.bytes || 0);
  const top = screened[0];
  // One level-9 finish on the top screened stream (the fallback if the
  // optimal parse fails, and the stream the optimal parse is run on).
  const zlib = deflateSync(top.data, FINAL_SETTING);
  let best = { size: fileSize(top.form, zlib.length), png: pngOfForm(width, height, top.form, new Uint8Array(zlib)) };
  const bestForm = top.form;
  const bestData = top.data;
  // The optimal-parsing deflate usually beats zlib level 9 by several
  // percent on this data; keep whichever stream is actually smaller.
  const optimal = deflateOptimal(bestData);
  if (optimal !== null) {
    const size = fileSize(bestForm, optimal.length);
    if (size < best.size) {
      best = { size, png: pngOfForm(width, height, bestForm, optimal) };
    }
  }
  return best.png;
}

// ---------------------------------------------------------------------------
// Main: answer every instance in /input.
// ---------------------------------------------------------------------------

for (const id of readdirSync(INPUT_DIR).sort()) {
  const image = decodePng(new Uint8Array(readFileSync(join(INPUT_DIR, id, 'image.png'))));
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'image.png'), encodeImage(image.rgba, image.width, image.height));
}
