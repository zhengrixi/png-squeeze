// squeeze-png: a from-scratch lossless PNG re-encoder for the make.fun
// png-squeeze bounty. Each instance is a 1280x720 RGBA screenshot handed
// over as a stored (uncompressed) PNG; the job is to hand it back as a
// much smaller PNG that decodes to the identical pixels, the colour of a
// fully transparent pixel included.
//
// Pipeline per image:
//   1. Inflate the stored input and undo its (zero) filtering.
//   2. Survey the pixels and pick the leanest lossless colour layout:
//      palette when at most 256 distinct colours occur, grey, grey+alpha,
//      RGB or RGBA, with a tRNS key replacing the alpha channel when one
//      fully transparent value is the only non-opaque content.
//   3. For every layout, build filtered streams under several per-row
//      filter heuristics and screen them with a stock zlib pass.
//   4. Recompress the winning stream with a home-grown optimal-parse
//      DEFLATE (hash-chain match finder, forward shortest-path parse,
//      package-merge Huffman codes, dynamic blocks), keeping a zlib
//      level-9 encoding of the same stream as a safety net, and ship
//      whichever of the two is smaller.
//
// Every decision is a pure function of the input bytes: fixed iteration
// bounds everywhere, no clock, no environment, no randomness. Two runs
// over the same set therefore agree byte for byte.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { deflateSync, inflateSync, constants as zconst } from 'node:zlib';

const IN_ROOT = '/input';
const OUT_ROOT = '/output';

// ---------------------------------------------------------------------
// PNG container helpers: CRC-32, chunk assembly, the IHDR chunk.
// ---------------------------------------------------------------------

const PNG_MAGIC = [137, 80, 78, 71, 13, 10, 26, 10];

const crcTable = new Uint32Array(256);
for (let n = 0; n < 256; n++) {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  crcTable[n] = c >>> 0;
}

function crcOf(bytes, lo, hi) {
  let c = 0xffffffff;
  for (let i = lo; i < hi; i++) c = crcTable[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function chunkBuffer(type, data) {
  const out = Buffer.alloc(12 + data.length);
  out.writeUInt32BE(data.length, 0);
  out.write(type, 4, 'ascii');
  out.set(data, 8);
  out.writeUInt32BE(crcOf(out, 4, 8 + data.length), 8 + data.length);
  return out;
}

function pngBytes(chunks) {
  const parts = [Buffer.from(PNG_MAGIC)];
  for (const [type, data] of chunks) parts.push(chunkBuffer(type, data));
  return Buffer.concat(parts);
}

function headerChunk(width, height, colourType) {
  const d = new Uint8Array(13);
  const dv = new DataView(d.buffer);
  dv.setUint32(0, width);
  dv.setUint32(4, height);
  d[8] = 8; // bit depth 8
  d[9] = colourType;
  // d[10] compression, d[11] filter method, d[12] interlace: all zero.
  return d;
}

// ---------------------------------------------------------------------
// Reading the input. The contest guarantees a stored colour-type-6 PNG
// (8-bit RGBA, no interlace); the unfilters below still handle every
// filter type so nothing depends on the rows arriving unfiltered.
// ---------------------------------------------------------------------

function paethPredict(a, b, c) {
  const p = a + b - c;
  const da = Math.abs(p - a);
  const db = Math.abs(p - b);
  const dc = Math.abs(p - c);
  if (da <= db && da <= dc) return a;
  return db <= dc ? b : c;
}

function unfilter(raw, width, height, bpp) {
  const stride = width * bpp;
  const out = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const kind = raw[y * (stride + 1)];
    const s0 = y * (stride + 1) + 1;
    const d0 = y * stride;
    const u0 = d0 - stride;
    if (kind === 0) {
      out.set(raw.subarray(s0, s0 + stride), d0);
      continue;
    }
    for (let x = 0; x < stride; x++) {
      const left = x >= bpp ? out[d0 + x - bpp] : 0;
      const up = y > 0 ? out[u0 + x] : 0;
      const upLeft = y > 0 && x >= bpp ? out[u0 + x - bpp] : 0;
      let guess = 0;
      if (kind === 1) guess = left;
      else if (kind === 2) guess = up;
      else if (kind === 3) guess = (left + up) >> 1;
      else guess = paethPredict(left, up, upLeft);
      out[d0 + x] = raw[s0 + x] + guess; // Uint8Array stores wrap mod 256
    }
  }
  return out;
}

function readScreenshot(bytes) {
  for (let i = 0; i < 8; i++) {
    if (bytes[i] !== PNG_MAGIC[i]) throw new Error('input is not a PNG');
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let off = 8;
  let width = 0;
  let height = 0;
  const idatParts = [];
  for (;;) {
    const len = dv.getUint32(off);
    const type = String.fromCharCode(bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]);
    const body = bytes.subarray(off + 8, off + 8 + len);
    if (type === 'IHDR') {
      width = dv.getUint32(off + 8);
      height = dv.getUint32(off + 12);
      if (body[8] !== 8 || body[9] !== 6 || body[12] !== 0) {
        throw new Error('input is not an 8-bit non-interlaced RGBA PNG');
      }
    } else if (type === 'IDAT') {
      idatParts.push(Buffer.from(body));
    } else if (type === 'IEND') {
      break;
    }
    off += 12 + len;
  }
  const stride = width * 4;
  const raw = inflateSync(Buffer.concat(idatParts), {
    maxOutputLength: height * (stride + 1) + 1,
  });
  if (raw.length !== height * (stride + 1)) throw new Error('inflated size mismatch');
  return { width, height, rgba: unfilter(raw, width, height, 4) };
}

// ---------------------------------------------------------------------
// Pixel survey and colour layouts. A layout is one concrete lossless
// form of the image: { ct, bpp, samples, plte, trns } where samples are
// the per-pixel bytes in row order for colour type ct.
// ---------------------------------------------------------------------

const CHANNELS = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

function survey(rgba) {
  const px = rgba.length >>> 2;
  const words = new Uint32Array(rgba.buffer, rgba.byteOffset, px);
  let opaque = true;
  let grey = true;
  let overflow = false;
  const tally = new Map();
  for (let i = 0; i < px; i++) {
    const o = i * 4;
    if (rgba[o + 3] !== 255) opaque = false;
    if (rgba[o] !== rgba[o + 1] || rgba[o + 1] !== rgba[o + 2]) grey = false;
    if (!overflow) {
      const w = words[i];
      const seen = tally.get(w);
      if (seen !== undefined) tally.set(w, seen + 1);
      else if (tally.size >= 256) overflow = true;
      else tally.set(w, 1);
    }
  }
  let palette = null;
  if (!overflow) {
    palette = [];
    for (const [word, count] of tally) {
      palette.push({
        word,
        count,
        r: word & 0xff,
        g: (word >>> 8) & 0xff,
        b: (word >>> 16) & 0xff,
        a: (word >>> 24) & 0xff,
      });
    }
  }
  return { opaque, grey, palette };
}

// The single value a tRNS chunk can key on: every non-opaque pixel is
// fully transparent and carries this one colour (or grey level), and no
// opaque pixel carries it. Returns the packed RGB value (or the grey
// level when grey is set), or -1 when there is no such value.
function singleTransparentValue(rgba, grey) {
  let key = -1;
  for (let o = 0; o < rgba.length; o += 4) {
    const a = rgba[o + 3];
    if (a === 255) continue;
    if (a !== 0) return -1;
    const v = grey ? rgba[o] : (rgba[o] << 16) | (rgba[o + 1] << 8) | rgba[o + 2];
    if (key < 0) key = v;
    else if (v !== key) return -1;
  }
  if (key < 0) return -1;
  for (let o = 0; o < rgba.length; o += 4) {
    if (rgba[o + 3] !== 255) continue;
    const v = grey ? rgba[o] : (rgba[o] << 16) | (rgba[o + 1] << 8) | rgba[o + 2];
    if (v === key) return -1;
  }
  return key;
}

// Per-pixel bytes for the direct (non-palette) colour types.
function planeBytes(rgba, ct) {
  if (ct === 6) return rgba;
  const px = rgba.length >>> 2;
  const ch = CHANNELS[ct];
  const out = new Uint8Array(px * ch);
  for (let i = 0, s = 0, d = 0; i < px; i++, s += 4, d += ch) {
    out[d] = rgba[s];
    if (ct === 4) out[d + 1] = rgba[s + 3];
    else if (ct === 2) {
      out[d + 1] = rgba[s + 1];
      out[d + 2] = rgba[s + 2];
    }
  }
  return out;
}

// Palette entry order. Non-opaque entries always lead, sorted by alpha,
// so the tRNS chunk stays a short prefix; the opaque tail follows the
// requested mode: 'popularity' (most used first), 'shade' (darkest
// first), or 'walk' (a nearest-neighbour stroll through RGB space
// seeded by the most used colour, which keeps consecutive indices
// close in colour and the filtered index rows smooth).
function orderPalette(entries, mode) {
  const lum = (e) => 299 * e.r + 587 * e.g + 114 * e.b;
  const base = [...entries].sort((p, q) => {
    const pa = p.a === 255 ? 1 : 0;
    const qa = q.a === 255 ? 1 : 0;
    if (pa !== qa) return pa - qa;
    if (pa === 0 && p.a !== q.a) return p.a - q.a;
    if (mode === 'shade') return lum(p) - lum(q) || p.word - q.word;
    return q.count - p.count || p.word - q.word;
  });
  if (mode !== 'walk') return base;
  const head = base.filter((e) => e.a !== 255);
  const tail = base.filter((e) => e.a === 255);
  if (tail.length === 0) return base;
  const picked = new Uint8Array(tail.length);
  const out = [...head, tail[0]];
  picked[0] = 1;
  let cur = tail[0];
  for (let k = 1; k < tail.length; k++) {
    let bi = -1;
    let bd = Infinity;
    for (let i = 0; i < tail.length; i++) {
      if (picked[i]) continue;
      const e = tail[i];
      const dr = e.r - cur.r;
      const dg = e.g - cur.g;
      const db = e.b - cur.b;
      const d = dr * dr + dg * dg + db * db;
      if (d < bd || (d === bd && e.word < tail[bi].word)) {
        bd = d;
        bi = i;
      }
    }
    cur = tail[bi];
    picked[bi] = 1;
    out.push(cur);
  }
  return out;
}

function paletteLayout(rgba, entries, mode) {
  const ordered = orderPalette(entries, mode);
  const slot = new Map();
  ordered.forEach((e, i) => slot.set(e.word, i));
  const plte = new Uint8Array(ordered.length * 3);
  let trnsLen = 0;
  ordered.forEach((e, i) => {
    plte[i * 3] = e.r;
    plte[i * 3 + 1] = e.g;
    plte[i * 3 + 2] = e.b;
    if (e.a !== 255) trnsLen = i + 1;
  });
  const trns =
    trnsLen === 0 ? null : Uint8Array.from(ordered.slice(0, trnsLen), (e) => e.a);
  const px = rgba.length >>> 2;
  const words = new Uint32Array(rgba.buffer, rgba.byteOffset, px);
  const idx = new Uint8Array(px);
  for (let i = 0; i < px; i++) idx[i] = slot.get(words[i]);
  return { ct: 3, bpp: 1, samples: idx, plte, trns };
}

// Every layout worth trying for this image. Palette layouts come in the
// three orderings whenever the colour census fits; a grey image also
// gets its direct grey layout, which needs no PLTE chunk at all.
function layoutsFor(rgba) {
  const { opaque, grey, palette } = survey(rgba);
  const out = [];
  if (palette !== null) {
    for (const mode of ['popularity', 'shade', 'walk']) {
      out.push(paletteLayout(rgba, palette, mode));
    }
    if (!grey) return out;
  }
  const key = opaque ? -1 : singleTransparentValue(rgba, grey);
  let ct;
  let trns = null;
  if (grey) {
    ct = opaque || key >= 0 ? 0 : 4;
    if (key >= 0) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key >= 0 ? 2 : 6;
    if (key >= 0) {
      trns = Uint8Array.of(0, (key >> 16) & 0xff, 0, (key >> 8) & 0xff, 0, key & 0xff);
    }
  }
  out.push({ ct, bpp: CHANNELS[ct], samples: planeBytes(rgba, ct), plte: null, trns });
  return out;
}

// ---------------------------------------------------------------------
// Row filtering. A filtered stream is height rows of (filter byte +
// stride filtered bytes). Strategies choose each row's filter:
//   'flat'   every row unfiltered;
//   'signed' the row whose filtered bytes have the least total
//            magnitude read as signed bytes;
//   'pairs'  the row with the fewest distinct adjacent byte pairs
//            (a cheap stand-in for LZ friendliness);
//   'trial'  the row whose true deflate size, against the 32 KiB of
//            stream already written as dictionary, is smallest.
// ---------------------------------------------------------------------

function filterTrial(kind, row, up, bpp, dest) {
  const n = row.length;
  if (kind === 0) {
    dest.set(row);
    return;
  }
  if (kind === 1) {
    for (let i = 0; i < n; i++) dest[i] = row[i] - (i >= bpp ? row[i - bpp] : 0);
    return;
  }
  if (kind === 2) {
    for (let i = 0; i < n; i++) dest[i] = row[i] - (up === null ? 0 : up[i]);
    return;
  }
  if (kind === 3) {
    for (let i = 0; i < n; i++) {
      dest[i] = row[i] - (((i >= bpp ? row[i - bpp] : 0) + (up === null ? 0 : up[i])) >> 1);
    }
    return;
  }
  for (let i = 0; i < n; i++) {
    const a = i >= bpp ? row[i - bpp] : 0;
    const b = up === null ? 0 : up[i];
    const c = up !== null && i >= bpp ? up[i - bpp] : 0;
    dest[i] = row[i] - paethPredict(a, b, c);
  }
}

function signedAbsTotal(row) {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

const TRIAL_WINDOW = 32768;

function filteredStream(samples, width, height, bpp, strategy) {
  const stride = width * bpp;
  const stream = new Uint8Array(height * (stride + 1));
  const scratch = [];
  for (let t = 0; t < 5; t++) {
    const r = new Uint8Array(stride + 1);
    r[0] = t;
    scratch.push(r);
  }
  const pairSeen = new Uint32Array(65536);
  let pairStamp = 0;
  for (let y = 0; y < height; y++) {
    const row = samples.subarray(y * stride, (y + 1) * stride);
    const up = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (strategy === 'flat') {
      stream[at] = 0;
      stream.set(row, at + 1);
      continue;
    }
    let pick = 0;
    let pickCost = Infinity;
    for (let t = 0; t < 5; t++) {
      const cand = scratch[t];
      const body = cand.subarray(1);
      filterTrial(t, row, up, bpp, body);
      let cost;
      if (strategy === 'signed') {
        cost = signedAbsTotal(body);
      } else if (strategy === 'pairs') {
        pairStamp++;
        let distinct = 0;
        for (let i = 1; i < body.length; i++) {
          const p = (body[i - 1] << 8) | body[i];
          if (pairSeen[p] !== pairStamp) {
            pairSeen[p] = pairStamp;
            distinct++;
          }
        }
        cost = distinct;
      } else {
        const from = Math.max(0, at - TRIAL_WINDOW);
        const dict = stream.subarray(from, at);
        cost = deflateSync(cand, {
          level: 4,
          memLevel: 9,
          dictionary: dict.length === 0 ? undefined : dict,
        }).length;
      }
      if (cost < pickCost) {
        pickCost = cost;
        pick = t;
      }
    }
    stream[at] = pick;
    stream.set(scratch[pick].subarray(1), at + 1);
  }
  return stream;
}

// ---------------------------------------------------------------------
// DEFLATE (RFC 1951) support: symbol tables, length-limited Huffman
// codes by package-merge, canonical code assignment, Adler-32, and a
// least-significant-bit-first sink for the compressed bytes.
// ---------------------------------------------------------------------

const LEN_START = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_XBITS = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const LEN_STOP = LEN_START.map((v, i) => v + (1 << LEN_XBITS[i]) - 1);
const DST_START = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DST_XBITS = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

function lenSymbolOf(len) {
  for (let s = 28; s >= 0; s--) if (len >= LEN_START[s]) return s;
  return 0;
}

function dstSymbolOf(d) {
  for (let s = 29; s >= 0; s--) if (d >= DST_START[s]) return s;
  return 0;
}

const SYMBOL_OF_LENGTH = new Int32Array(259);
for (let l = 3; l <= 258; l++) SYMBOL_OF_LENGTH[l] = lenSymbolOf(l);

// Length-limited Huffman code lengths by the package-merge algorithm
// (Larmore & Hirschberg). Picture each used symbol as a coin of face
// value freq[s]; packaging pairs of the weight-sorted list and merging
// the packages back with the singletons, limit-1 times, leaves a list
// whose first 2n-2 entries hold each symbol exactly code-length times.
function packageMergeLengths(freq, limit) {
  const lengths = new Int32Array(freq.length);
  const used = [];
  for (let s = 0; s < freq.length; s++) if (freq[s] > 0) used.push(s);
  if (used.length === 0) return lengths;
  if (used.length === 1) {
    lengths[used[0]] = 1;
    return lengths;
  }
  used.sort((a, b) => freq[a] - freq[b] || a - b);
  const leaves = used.map((s) => ({ w: freq[s], members: [s] }));
  const mergeItems = (xs, ys) => {
    const out = [];
    let i = 0;
    let j = 0;
    while (i < xs.length && j < ys.length) {
      if (xs[i].w <= ys[j].w) out.push(xs[i++]);
      else out.push(ys[j++]);
    }
    return out.concat(xs.slice(i), ys.slice(j));
  };
  let level = leaves;
  for (let round = 1; round < limit; round++) {
    const packed = [];
    for (let i = 0; i + 1 < level.length; i += 2) {
      const a = level[i];
      const b = level[i + 1];
      packed.push({ w: a.w + b.w, members: a.members.concat(b.members) });
    }
    level = mergeItems(packed, leaves);
  }
  const take = Math.min(2 * (used.length - 1), level.length);
  for (let i = 0; i < take; i++) {
    for (const s of level[i].members) lengths[s]++;
  }
  return lengths;
}

// Kraft completeness, in exact integers: the lengths form a complete
// prefix code iff sum of 2^(limit - len) over used symbols is 2^limit.
function kraftIsComplete(lengths, limit) {
  let sum = 0;
  for (const l of lengths) {
    if (l === 0) continue;
    if (l < 1 || l > limit) return false;
    sum += 1 << (limit - l);
  }
  return sum === 1 << limit;
}

// Package-merge lengths that provably form a complete code, or null.
// An alphabet with fewer than two used symbols cannot be complete, so
// lend a count of 1 to the first unused symbols and rebuild; DEFLATE
// happily carries a code for a symbol that never occurs.
function codeLengthsReady(freq, limit) {
  let lengths = packageMergeLengths(freq, limit);
  let usedCount = 0;
  for (const l of lengths) if (l > 0) usedCount++;
  if (usedCount < 2) {
    const f = Array.from(freq);
    for (let s = 0; s < f.length && usedCount < 2; s++) {
      if (f[s] === 0) {
        f[s] = 1;
        usedCount++;
      }
    }
    lengths = packageMergeLengths(f, limit);
  }
  return kraftIsComplete(lengths, limit) ? lengths : null;
}

// Canonical Huffman codes (RFC 1951 section 3.2.2) for given lengths.
function canonicalCodes(lengths) {
  const codes = new Int32Array(lengths.length);
  let maxL = 0;
  for (const l of lengths) if (l > maxL) maxL = l;
  const perLen = new Int32Array(maxL + 2);
  for (const l of lengths) if (l > 0) perLen[l]++;
  const cursor = new Int32Array(maxL + 2);
  let next = 0;
  for (let l = 1; l <= maxL; l++) {
    next = (next + perLen[l - 1]) << 1;
    cursor[l] = next;
  }
  for (let s = 0; s < lengths.length; s++) {
    if (lengths[s] > 0) codes[s] = cursor[lengths[s]]++;
  }
  return codes;
}

function adlerOf(bytes) {
  let a = 1;
  let b = 0;
  for (let i = 0; i < bytes.length; i++) {
    a += bytes[i];
    b += a;
    if ((i & 8191) === 8191) {
      a %= 65521;
      b %= 65521;
    }
  }
  a %= 65521;
  b %= 65521;
  return (b * 65536 + a) >>> 0;
}

// Bits accumulate LSB-first in a small integer (never wider than 24
// bits: at most 7 pending plus a 16-bit write) and drain into a staging
// buffer that is flushed, whole, into the parts list.
class BitSink {
  constructor() {
    this.parts = [];
    this.buf = new Uint8Array(1 << 16);
    this.used = 0;
    this.acc = 0;
    this.accLen = 0;
  }
  flushBuf() {
    this.parts.push(this.buf);
    this.buf = new Uint8Array(1 << 16);
    this.used = 0;
  }
  bits(value, count) {
    this.acc |= value << this.accLen;
    this.accLen += count;
    while (this.accLen >= 8) {
      if (this.used === this.buf.length) this.flushBuf();
      this.buf[this.used++] = this.acc & 0xff;
      this.acc >>>= 8;
      this.accLen -= 8;
    }
  }
  huff(code, len) {
    // Huffman codes travel most-significant bit first; reverse them
    // into the sink's LSB-first order.
    let rev = 0;
    for (let i = 0; i < len; i++) rev = (rev << 1) | ((code >>> i) & 1);
    this.bits(rev, len);
  }
  finish() {
    if (this.accLen > 0) {
      if (this.used === this.buf.length) this.flushBuf();
      this.buf[this.used++] = this.acc & 0xff;
      this.acc = 0;
      this.accLen = 0;
    }
    this.parts.push(this.buf.subarray(0, this.used));
    return Buffer.concat(this.parts);
  }
}

// ---------------------------------------------------------------------
// The optimal-parse DEFLATE. One filtered stream goes through:
//   1. a greedy lazy-matching pass that samples symbol frequencies;
//   2. a price model: package-merge code lengths for those frequencies
//      turned into per-symbol bit prices (an unused symbol prices at
//      the 15-bit ceiling, so the parse can still reach it);
//   3. a forward shortest-path parse over every position, driven by a
//      hash-chain match finder that reports, per position, a ladder of
//      (length, distance) segments: lengths in one segment share the
//      closest distance that reaches them, and within a segment only
//      the longest length of each length symbol can ever win, which is
//      all the parse evaluates;
//   4. emission as dynamic-Huffman blocks of at most 256 KiB of input,
//      under a zlib header and Adler-32 trailer.
// ---------------------------------------------------------------------

const HASH_SLOTS = 1 << 15;
const REACH = 32768; // the DEFLATE window
const LONGEST = 258; // the longest match DEFLATE can name
const NICE_MATCH = 128; // a match this long ends the chain walk
let chainBudget = 256; // chain candidates per position; set per stream

function tripleHash(data, i) {
  const v = (data[i] << 16) | (data[i + 1] << 8) | data[i + 2];
  return ((v * 0x9e3779b1) >>> 17) & (HASH_SLOTS - 1);
}

const chainHead = new Int32Array(HASH_SLOTS);
let chainPrev = new Int32Array(0);

function chainReset(n) {
  chainHead.fill(-1);
  if (chainPrev.length < n) chainPrev = new Int32Array(n);
}

function chainAdd(data, pos) {
  if (pos + 2 >= data.length) return; // no triple to hash this late
  const h = tripleHash(data, pos);
  chainPrev[pos] = chainHead[h];
  chainHead[h] = pos;
}

// The segment ladder of the most recent matchAt call: segEnds[k] is a
// match length the walk achieved, segDists[k] the smallest distance
// achieving it; the ladder is strictly increasing in both.
const segEnds = new Int32Array(LONGEST + 2);
const segDists = new Int32Array(LONGEST + 2);
let segTotal = 0;

function matchAt(data, pos, n) {
  segTotal = 0;
  if (pos + 3 > n) return 0;
  const cap = Math.min(LONGEST, n - pos);
  const earliest = pos - REACH;
  let cand = chainHead[tripleHash(data, pos)];
  let best = 0;
  let walked = 0;
  while (cand >= 0 && cand > earliest && walked < chainBudget) {
    walked++;
    // A rival that already differs at offset `best` cannot beat the
    // incumbent; only measure the ones that survive that probe.
    if (best === 0 || data[cand + best] === data[pos + best]) {
      let l = 0;
      while (
        l + 8 <= cap &&
        data[cand + l] === data[pos + l] &&
        data[cand + l + 1] === data[pos + l + 1] &&
        data[cand + l + 2] === data[pos + l + 2] &&
        data[cand + l + 3] === data[pos + l + 3] &&
        data[cand + l + 4] === data[pos + l + 4] &&
        data[cand + l + 5] === data[pos + l + 5] &&
        data[cand + l + 6] === data[pos + l + 6] &&
        data[cand + l + 7] === data[pos + l + 7]
      ) {
        l += 8;
      }
      while (l < cap && data[cand + l] === data[pos + l]) l++;
      if (l > best) {
        segEnds[segTotal] = l;
        segDists[segTotal] = pos - cand;
        segTotal++;
        best = l;
        if (best >= NICE_MATCH || best >= cap) break;
      }
    }
    cand = chainPrev[cand];
  }
  return best;
}

// Greedy pass with one step of lazy evaluation: a position whose next
// byte opens a longer match is written as a literal instead. Counts
// literal/length and distance symbols for the price model.
function sampleFrequencies(data) {
  const n = data.length;
  const litFreq = new Int32Array(288);
  const dstFreq = new Int32Array(30);
  chainReset(n);
  let pos = 0;
  while (pos < n) {
    const len = matchAt(data, pos, n);
    if (len < 3) {
      litFreq[data[pos]]++;
      chainAdd(data, pos);
      pos++;
      continue;
    }
    const dist = segDists[segTotal - 1];
    let useMatch = true;
    if (pos + 1 < n && len < LONGEST) {
      if (matchAt(data, pos + 1, n) > len) useMatch = false;
    }
    if (!useMatch) {
      litFreq[data[pos]]++;
      chainAdd(data, pos);
      pos++;
      continue;
    }
    litFreq[257 + lenSymbolOf(len)]++;
    dstFreq[dstSymbolOf(dist)]++;
    for (let k = 0; k < len; k++) chainAdd(data, pos + k);
    pos += len;
  }
  litFreq[256] = 1; // end of block
  return { litFreq, dstFreq };
}

// Bit prices for every choice the parse can make, from code lengths.
function priceModel(litLen, dstLen) {
  const bytePrice = new Float64Array(256).fill(15);
  for (let s = 0; s < 256; s++) if (litLen[s] > 0) bytePrice[s] = litLen[s];
  const lenPrice = new Float64Array(LONGEST + 1).fill(Infinity);
  for (let l = 3; l <= LONGEST; l++) {
    const s = SYMBOL_OF_LENGTH[l];
    lenPrice[l] = (litLen[257 + s] > 0 ? litLen[257 + s] : 15) + LEN_XBITS[s];
  }
  const dstPrice = new Float64Array(REACH + 1).fill(Infinity);
  for (let s = 0; s < 30; s++) {
    const lo = DST_START[s];
    const hi = s < 29 ? DST_START[s + 1] - 1 : REACH;
    const p = (dstLen[s] > 0 ? dstLen[s] : 15) + DST_XBITS[s];
    for (let d = lo; d <= hi; d++) dstPrice[d] = p;
  }
  // The cheapest continuation any position can have; a match candidate
  // whose target already costs no more than base + cheapest is dead.
  let cheapest = Infinity;
  for (let s = 0; s < 256; s++) if (bytePrice[s] < cheapest) cheapest = bytePrice[s];
  let cheapestDist = Infinity;
  for (let d = 1; d <= REACH; d++) if (dstPrice[d] < cheapestDist) cheapestDist = dstPrice[d];
  for (let l = 3; l <= LONGEST; l++) {
    const c = lenPrice[l] + cheapestDist;
    if (c < cheapest) cheapest = c;
  }
  return { bytePrice, lenPrice, dstPrice, cheapest };
}

// Forward shortest-path parse. dpLen[p] / dpDist[p] describe the token
// that ends at p: length 1 is the literal data[p - 1], anything longer
// is a match of that length at that distance.
let dpCost = new Float64Array(0);
let dpLen = new Int32Array(0);
let dpDist = new Int32Array(0);

function cheapestParse(data, prices) {
  const n = data.length;
  if (dpCost.length < n + 1) {
    dpCost = new Float64Array(n + 1);
    dpLen = new Int32Array(n + 1);
    dpDist = new Int32Array(n + 1);
  }
  const cost = dpCost;
  cost.fill(Infinity, 0, n + 1);
  cost[0] = 0;
  chainReset(n);
  for (let pos = 0; pos < n; pos++) {
    const base = cost[pos];
    const litC = base + prices.bytePrice[data[pos]];
    if (litC < cost[pos + 1]) {
      cost[pos + 1] = litC;
      dpLen[pos + 1] = 1;
      dpDist[pos + 1] = 0;
    }
    const longest = matchAt(data, pos, n);
    if (longest >= 3) {
      const floor = base + prices.cheapest;
      let segLo = 3;
      for (let k = 0; k < segTotal; k++) {
        const segHi = segEnds[k];
        const dc = prices.dstPrice[segDists[k]];
        const sFrom = SYMBOL_OF_LENGTH[segLo];
        const sTo = SYMBOL_OF_LENGTH[segHi];
        for (let s = sFrom; s <= sTo; s++) {
          const j = Math.min(segHi, LEN_STOP[s]);
          if (j < segLo) continue;
          if (cost[pos + j] <= floor) continue;
          const c = base + prices.lenPrice[j] + dc;
          if (c < cost[pos + j]) {
            cost[pos + j] = c;
            dpLen[pos + j] = j;
            dpDist[pos + j] = segDists[k];
          }
        }
        segLo = segHi + 1;
      }
    }
    chainAdd(data, pos);
  }
}

function tokensOf(data, plenArr, pdistArr) {
  const toks = [];
  let p = data.length;
  while (p > 0) {
    const l = plenArr[p] === 0 ? 1 : plenArr[p];
    toks.push({ end: p, len: l, dist: pdistArr[p] });
    p -= l;
  }
  toks.reverse();
  return toks;
}

// Run-length encoding of a code-length sequence for the dynamic header:
// 18 repeats a zero 11..138 times, 17 repeats a zero 3..10 times, 16
// repeats the previous length 3..6 times.
function rleOfLengths(seq) {
  const syms = [];
  const extras = [];
  let i = 0;
  while (i < seq.length) {
    const v = seq[i];
    let run = 1;
    while (i + run < seq.length && seq[i + run] === v) run++;
    if (v === 0) {
      let left = run;
      while (left >= 11) {
        const t = Math.min(left, 138);
        syms.push(18);
        extras.push(t - 11);
        left -= t;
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
        const t = Math.min(left, 6);
        syms.push(16);
        extras.push(t - 3);
        left -= t;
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

const CL_SEQUENCE = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

// One dynamic-Huffman block. Returns false when the block's codes fail
// their own completeness checks; the caller then abandons the parse.
function writeBlock(sink, data, toks, last) {
  const litFreq = new Int32Array(288);
  const dstFreq = new Int32Array(30);
  for (const t of toks) {
    if (t.len === 1) litFreq[data[t.end - 1]]++;
    else {
      litFreq[257 + lenSymbolOf(t.len)]++;
      dstFreq[dstSymbolOf(t.dist)]++;
    }
  }
  litFreq[256] = 1;
  let anyDist = false;
  for (const f of dstFreq) if (f > 0) anyDist = true;
  if (!anyDist) dstFreq[0] = 1;
  const litLen = codeLengthsReady(litFreq, 15);
  const dstLen = codeLengthsReady(dstFreq, 15);
  if (litLen === null || dstLen === null) return false;
  const litCode = canonicalCodes(litLen);
  const dstCode = canonicalCodes(dstLen);
  let hlit = 286;
  while (hlit > 257 && litLen[hlit - 1] === 0) hlit--;
  let hdist = 30;
  while (hdist > 1 && dstLen[hdist - 1] === 0) hdist--;
  const joined = Array.from(litLen.subarray(0, hlit)).concat(Array.from(dstLen.subarray(0, hdist)));
  const { syms, extras } = rleOfLengths(joined);
  const clFreq = new Int32Array(19);
  for (const s of syms) clFreq[s]++;
  const clLen = codeLengthsReady(clFreq, 7);
  if (clLen === null) return false;
  const clCode = canonicalCodes(clLen);
  let hclen = 19;
  while (hclen > 4 && clLen[CL_SEQUENCE[hclen - 1]] === 0) hclen--;
  sink.bits(last ? 1 : 0, 1);
  sink.bits(2, 2); // dynamic Huffman block
  sink.bits(hlit - 257, 5);
  sink.bits(hdist - 1, 5);
  sink.bits(hclen - 4, 4);
  for (let i = 0; i < hclen; i++) sink.bits(clLen[CL_SEQUENCE[i]], 3);
  for (let i = 0; i < syms.length; i++) {
    const s = syms[i];
    sink.huff(clCode[s], clLen[s]);
    if (s === 16) sink.bits(extras[i], 2);
    else if (s === 17) sink.bits(extras[i], 3);
    else if (s === 18) sink.bits(extras[i], 7);
  }
  for (const t of toks) {
    if (t.len === 1) {
      const b = data[t.end - 1];
      sink.huff(litCode[b], litLen[b]);
    } else {
      const ls = lenSymbolOf(t.len);
      sink.huff(litCode[257 + ls], litLen[257 + ls]);
      if (LEN_XBITS[ls] > 0) sink.bits(t.len - LEN_START[ls], LEN_XBITS[ls]);
      const ds = dstSymbolOf(t.dist);
      sink.huff(dstCode[ds], dstLen[ds]);
      if (DST_XBITS[ds] > 0) sink.bits(t.dist - DST_START[ds], DST_XBITS[ds]);
    }
  }
  sink.huff(litCode[256], litLen[256]);
  return true;
}

const BLOCK_SPAN = 262144; // input bytes per dynamic block

function deflateViaParse(data) {
  const n = data.length;
  if (n === 0) return null;
  // Short streams (the flat and grey themes) are highly repetitive, so
  // the winning match often sits deep in the chain; a 512-deep walk is
  // affordable there. Long rich/alpha streams keep a 256-deep walk to
  // stay inside the wall budget.
  chainBudget = n <= 1500000 ? 512 : 256;
  const sampled = sampleFrequencies(data);
  const litLen0 = codeLengthsReady(sampled.litFreq, 15);
  const dstLen0 = codeLengthsReady(sampled.dstFreq, 15);
  if (litLen0 === null || dstLen0 === null) return null;
  cheapestParse(data, priceModel(litLen0, dstLen0));
  const toks = tokensOf(data, dpLen, dpDist);
  const sink = new BitSink();
  let at = 0;
  let anchor = 0;
  while (at < toks.length) {
    const block = [];
    while (at < toks.length) {
      const t = toks[at];
      if (block.length > 0 && t.end - anchor > BLOCK_SPAN) break;
      block.push(t);
      at++;
    }
    anchor = block[block.length - 1].end;
    if (!writeBlock(sink, data, block, at >= toks.length)) return null;
  }
  const body = sink.finish();
  const out = Buffer.alloc(body.length + 6);
  out[0] = 0x78;
  out[1] = 0x9c;
  body.copy(out, 2);
  out.writeUInt32BE(adlerOf(data), 2 + body.length);
  return out;
}

// ---------------------------------------------------------------------
// Screening and final choice. Every (layout, strategy) stream is sized
// with a stock zlib level-6 pass; the best stream is then finished two
// ways — zlib level 9 and the optimal parse — and the smaller file
// ships. The zlib result is also the fallback when the parse declines.
// ---------------------------------------------------------------------

const SCREEN_OPTS = { level: 6, memLevel: 8, strategy: zconst.Z_DEFAULT_STRATEGY };
const FINAL_OPTS = { level: 9, memLevel: 9, strategy: zconst.Z_DEFAULT_STRATEGY };

function layoutOverhead(layout) {
  return (
    (layout.plte === null ? 0 : 12 + layout.plte.length) +
    (layout.trns === null ? 0 : 12 + layout.trns.length)
  );
}

function wholeSize(layout, payloadLen) {
  // signature + IHDR chunk + PLTE/tRNS chunks + IDAT chunk + IEND chunk
  return 8 + 25 + layoutOverhead(layout) + 12 + payloadLen + 12;
}

function pngForLayout(width, height, layout, payload) {
  const chunks = [['IHDR', headerChunk(width, height, layout.ct)]];
  if (layout.plte !== null) chunks.push(['PLTE', layout.plte]);
  if (layout.trns !== null) chunks.push(['tRNS', layout.trns]);
  chunks.push(['IDAT', payload]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngBytes(chunks);
}

function encodeOne(rgba, width, height) {
  const tries = [];
  for (const layout of layoutsFor(rgba)) {
    const strategies =
      layout.ct === 3 ? ['flat', 'signed', 'trial'] : ['flat', 'signed', 'pairs', 'trial'];
    for (const strategy of strategies) {
      const stream = filteredStream(layout.samples, width, height, layout.bpp, strategy);
      const z = deflateSync(stream, SCREEN_OPTS);
      tries.push({ layout, stream, size: wholeSize(layout, z.length), seq: tries.length });
    }
  }
  tries.sort((a, b) => a.size - b.size || a.seq - b.seq);
  const win = tries[0];
  const z9 = deflateSync(win.stream, FINAL_OPTS);
  let bestPng = pngForLayout(width, height, win.layout, z9);
  let bestSize = wholeSize(win.layout, z9.length);
  const own = deflateViaParse(win.stream);
  if (own !== null && wholeSize(win.layout, own.length) < bestSize) {
    bestPng = pngForLayout(width, height, win.layout, own);
    bestSize = wholeSize(win.layout, own.length);
  }
  return bestPng;
}

// ---------------------------------------------------------------------
// Driver: answer every instance directory found in /input.
// ---------------------------------------------------------------------

for (const id of readdirSync(IN_ROOT).sort()) {
  const shot = readScreenshot(new Uint8Array(readFileSync(join(IN_ROOT, id, 'image.png'))));
  mkdirSync(join(OUT_ROOT, id), { recursive: true });
  writeFileSync(join(OUT_ROOT, id, 'image.png'), encodeOne(shot.rgba, shot.width, shot.height));
}
