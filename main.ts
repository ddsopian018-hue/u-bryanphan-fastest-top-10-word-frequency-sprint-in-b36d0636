// Fastest Top-10 Word Frequency Sprint in Node.
//
// One pass over the input Buffer. Words of at most 10 letters are packed
// into a single number: 5 bits per letter (a=1 .. z=26), left-aligned in
// a 50-bit field, so numeric order of packed keys is exactly the
// lexicographic byte order of the words (a word that begins another has
// zero padding where the longer word has a letter, so it sorts first).
// Packed keys are counted in a custom open-addressing table
// (Float64Array keys, Int32Array counts) with exact key comparison, so
// no hash collision can merge two different words and no per-word string
// is allocated. Words longer than 10 letters are counted in a Map keyed
// by the exact string. The best ten of each group are merged at the end;
// the overall top ten is always a subset of the two groups' top tens.

import { readdirSync, readFileSync, writeFileSync } from 'node:fs';

const inDir = process.env.MAKEFUN_INPUT_DIR || '/input';
const outDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';

let inName = '';
for (const name of readdirSync(inDir)) {
  if (name.endsWith('.in')) { inName = name; break; }
}
const buf = readFileSync(inDir + '/' + inName);
const n = buf.length;

// POW32[i] = 32^i, for left-aligning a packed key of length 10 - i.
const POW32 = [
  1, 32, 1024, 32768, 1048576, 33554432, 1073741824, 34359738368,
  1099511627776, 35184372088832, 1125899906842624,
];

// Open-addressing table for packed short-word keys. Sized from the input
// length (distinct words cannot exceed roughly a quarter of the bytes in
// these tests) and doubled whenever the load passes 0.7, so correctness
// never depends on the initial size.
let size = 1024;
while (size < n / 4 && size < 262144) size <<= 1;
let keys = new Float64Array(size);
let counts = new Int32Array(size);
let slots = new Int32Array(size); // table indices of distinct keys, in insert order
let slotN = 0;
let mask = size - 1;
let distinct = 0;

function grow() {
  const oldKeys = keys;
  const oldCounts = counts;
  size <<= 1;
  mask = size - 1;
  keys = new Float64Array(size);
  counts = new Int32Array(size);
  slots = new Int32Array(size);
  slotN = 0;
  for (let s = 0; s < oldKeys.length; s++) {
    const k = oldKeys[s];
    if (k !== 0) {
      let h = Math.imul((k | 0) ^ ((k / 4294967296) | 0), 2654435761) & mask;
      while (keys[h] !== 0) h = (h + 1) & mask;
      keys[h] = k;
      counts[h] = oldCounts[s];
      slots[slotN++] = h;
    }
  }
}

let longMap = null; // Map<string, number> for words over 10 letters
let i = 0;
while (i < n) {
  let c = buf[i];
  while (c < 97 || c > 122) {
    i++;
    if (i >= n) break;
    c = buf[i];
  }
  if (i >= n) break;
  const start = i;
  let key = 0;
  let len = 0;
  while (i < n && len < 10) {
    c = buf[i];
    if (c < 97 || c > 122) break;
    key = key * 32 + (c - 96);
    len++;
    i++;
  }
  if (i < n) {
    c = buf[i];
    if (c >= 97 && c <= 122) {
      // Long word: tight tail loop over the remaining letters, then count
      // the exact string. Comparing whole strings means words sharing a
      // long prefix, or colliding under any hash, stay separate.
      i++;
      while (i < n) {
        c = buf[i];
        if (c < 97 || c > 122) break;
        i++;
      }
      if (longMap === null) longMap = new Map();
      const w = buf.toString('latin1', start, i);
      longMap.set(w, (longMap.get(w) || 0) + 1);
      continue;
    }
  }
  if (len > 0) {
    const k = key * POW32[10 - len];
    let h = Math.imul((k | 0) ^ ((k / 4294967296) | 0), 2654435761) & mask;
    for (;;) {
      const cur = keys[h];
      if (cur === k) { counts[h]++; break; }
      if (cur === 0) {
        keys[h] = k;
        counts[h] = 1;
        slots[slotN++] = h;
        distinct++;
        if (distinct > size * 0.7) grow();
        break;
      }
      h = (h + 1) & mask;
    }
  }
}

// Best ten packed keys: count descending, then key ascending (which is
// lexicographic ascending). Fixed arrays, no allocation per distinct word.
const bestK = new Float64Array(10);
const bestC = new Int32Array(10);
let bestN = 0;
for (let s = 0; s < slotN; s++) {
  const h = slots[s];
  const k = keys[h];
  const c = counts[h];
  if (bestN === 10 && (c < bestC[9] || (c === bestC[9] && k > bestK[9]))) continue;
  let j = bestN < 10 ? bestN : 9;
  while (j > 0 && (bestC[j - 1] < c || (bestC[j - 1] === c && bestK[j - 1] > k))) {
    bestK[j] = bestK[j - 1];
    bestC[j] = bestC[j - 1];
    j--;
  }
  bestK[j] = k;
  bestC[j] = c;
  if (bestN < 10) bestN++;
}

function decodeKey(k) {
  let s = '';
  for (let p = 9; p >= 0; p--) {
    const v = Math.floor(k / POW32[p]) % 32;
    if (v === 0) break;
    s += String.fromCharCode(96 + v);
  }
  return s;
}

// Best ten long words, same ordering with exact string comparison.
const longBest = [];
if (longMap !== null) {
  for (const [w, c] of longMap) {
    if (longBest.length === 10) {
      const last = longBest[9];
      if (c < last[1] || (c === last[1] && w > last[0])) continue;
    }
    let j = longBest.length;
    while (j > 0 && (longBest[j - 1][1] < c || (longBest[j - 1][1] === c && longBest[j - 1][0] > w))) j--;
    longBest.splice(j, 0, [w, c]);
    if (longBest.length > 10) longBest.length = 10;
  }
}

// Merge the two sorted top-tens. Decode each short winner once, up
// front, so a count tie against a long word never re-decodes a key.
const bestW = [];
for (let j = 0; j < bestN; j++) bestW.push(decodeKey(bestK[j]));
let out = '';
let a = 0;
let b = 0;
let written = 0;
while (written < 10 && (a < bestN || b < longBest.length)) {
  let takeShort;
  if (b >= longBest.length) takeShort = true;
  else if (a >= bestN) takeShort = false;
  else if (bestC[a] !== longBest[b][1]) takeShort = bestC[a] > longBest[b][1];
  else takeShort = bestW[a] < longBest[b][0];
  if (takeShort) {
    out += bestW[a] + ' ' + bestC[a] + '\n';
    a++;
  } else {
    out += longBest[b][0] + ' ' + longBest[b][1] + '\n';
    b++;
  }
  written++;
}

writeFileSync(outDir + '/' + inName.slice(0, -3) + '.out', out);
