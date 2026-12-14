import { readFile } from "node:fs/promises";
import { basename, extname } from "node:path";

import type { AudioChunk } from "./types.ts";

export const TARGET_RATE = 16_000;
const FRAME_SECONDS = 0.03;
/** Shortest piece the planner will produce unless it has to share a remainder. */
const DEFAULT_MIN_SECONDS = 20;
/** A silence this long is a sentence or a speaker change: the best place to cut. */
const PREFER_PAUSE_SECONDS = 0.6;
/** A silence this long is a gap between words: still a clean place to cut. */
const ACCEPT_PAUSE_SECONDS = 0.3;
/** With no silence in the window, cut at the quietest stretch of this length… */
const QUIETEST_SPAN_SECONDS = 0.1;
/** …looking no further back from the limit than this. */
const QUIETEST_WINDOW_SECONDS = 5;
const MIN_CHUNK_SECONDS = 0.5;
const MIN_CHUNK_SAMPLES = 4 * TARGET_RATE;

export interface DecodedAudio {
  samples: Float32Array;
  sampleRate: number;
}

function ascii(view: DataView, offset: number, length: number): string {
  let out = "";
  for (let i = 0; i < length; i += 1) {
    out += String.fromCharCode(view.getUint8(offset + i));
  }
  return out;
}

function sampleAt(view: DataView, offset: number, format: number, bits: number): number {
  switch (format) {
    case 1:
      if (bits === 8) return (view.getUint8(offset) - 128) / 128;
      if (bits === 16) return view.getInt16(offset, true) / 32_768;
      if (bits === 24) {
        const value =
          view.getUint8(offset) |
          (view.getUint8(offset + 1) << 8) |
          (view.getUint8(offset + 2) << 16);
        return ((value << 8) >> 8) / 8_388_608;
      }
      if (bits === 32) return view.getInt32(offset, true) / 2_147_483_648;
      break;
    case 3:
      if (bits === 32) return view.getFloat32(offset, true);
      if (bits === 64) return view.getFloat64(offset, true);
      break;
  }
  throw new Error(`unsupported WAV sample format ${format}/${bits}`);
}

/** Decode integer or float PCM from a RIFF/WAVE buffer, mixing to mono. */
export function decodeWav(bytes: Uint8Array): DecodedAudio {
  if (bytes.byteLength < 44) throw new Error("truncated WAV");
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (ascii(view, 0, 4) !== "RIFF" || ascii(view, 8, 4) !== "WAVE") {
    throw new Error("not a RIFF/WAVE file");
  }

  let format = 0;
  let channels = 0;
  let sampleRate = 0;
  let bits = 0;
  let blockAlign = 0;
  let dataOffset = -1;
  let dataSize = 0;

  for (let offset = 12; offset + 8 <= bytes.byteLength; ) {
    const id = ascii(view, offset, 4);
    const size = view.getUint32(offset + 4, true);
    const body = offset + 8;
    if (id === "fmt ") {
      if (size < 16) throw new Error("short WAV fmt chunk");
      format = view.getUint16(body, true);
      channels = view.getUint16(body + 2, true);
      sampleRate = view.getUint32(body + 4, true);
      blockAlign = view.getUint16(body + 12, true);
      bits = view.getUint16(body + 14, true);
      if (format === 0xfffe && size >= 40) {
        format = view.getUint16(body + 24, true);
      }
    } else if (id === "data") {
      dataOffset = body;
      dataSize = Math.min(size, bytes.byteLength - body);
    }
    offset = body + size + (size % 2);
  }

  if (!channels || !sampleRate || !blockAlign || dataOffset < 0) {
    throw new Error("WAV is missing fmt or data");
  }
  const frameBytes = blockAlign;
  const frames = Math.floor(dataSize / frameBytes);
  const mono = new Float32Array(frames);

  for (let frame = 0; frame < frames; frame += 1) {
    const base = dataOffset + frame * frameBytes;
    let sum = 0;
    for (let channel = 0; channel < channels; channel += 1) {
      sum += sampleAt(view, base + channel * (bits / 8), format, bits);
    }
    mono[frame] = sum / channels;
  }
  return { samples: mono, sampleRate };
}

export function resample(
  samples: Float32Array,
  sourceRate: number,
  targetRate = TARGET_RATE,
): Float32Array {
  if (sourceRate === targetRate || samples.length === 0) return samples;
  const length = Math.max(1, Math.round((samples.length * targetRate) / sourceRate));
  const out = new Float32Array(length);
  const ratio = sourceRate / targetRate;
  for (let i = 0; i < length; i += 1) {
    const position = i * ratio;
    const index = Math.floor(position);
    const fraction = position - index;
    const left = samples[index] ?? 0;
    const right = samples[index + 1] ?? left;
    out[i] = left + (right - left) * fraction;
  }
  return out;
}

async function decodeWithFfmpeg(path: string): Promise<DecodedAudio> {
  const process = Bun.spawn(
    [
      "ffmpeg",
      "-v",
      "error",
      "-i",
      path,
      "-f",
      "s16le",
      "-ac",
      "1",
      "-ar",
      String(TARGET_RATE),
      "-",
    ],
    { stdout: "pipe", stderr: "pipe" },
  );
  const [raw, stderr, code] = await Promise.all([
    new Response(process.stdout).arrayBuffer(),
    new Response(process.stderr).text(),
    process.exited,
  ]);
  if (code !== 0) {
    throw new Error(
      `could not decode ${basename(path)}: ${stderr.trim() || `ffmpeg exited ${code}`}`,
    );
  }
  const view = new DataView(raw);
  const samples = new Float32Array(Math.floor(raw.byteLength / 2));
  for (let i = 0; i < samples.length; i += 1) {
    samples[i] = view.getInt16(i * 2, true) / 32_768;
  }
  return { samples, sampleRate: TARGET_RATE };
}

/** Read a WAV, or delegate compressed formats to ffmpeg when available. */
export async function loadAudioFile(path: string): Promise<DecodedAudio> {
  const bytes = new Uint8Array(await readFile(path));
  if (
    bytes.byteLength >= 12 &&
    String.fromCharCode(...bytes.subarray(0, 4)) === "RIFF" &&
    String.fromCharCode(...bytes.subarray(8, 12)) === "WAVE"
  ) {
    const decoded = decodeWav(bytes);
    return {
      samples: resample(decoded.samples, decoded.sampleRate),
      sampleRate: TARGET_RATE,
    };
  }
  if (extname(path).toLowerCase() !== ".wav") {
    return decodeWithFfmpeg(path);
  }
  throw new Error(`not a readable WAV: ${path}`);
}

export function encodeWav(
  samples: Float32Array,
  sampleRate = TARGET_RATE,
  channels = 1,
  bits = 16,
): Uint8Array {
  const blockAlign = (channels * bits) / 8;
  const dataBytes = samples.length * 2;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);
  const writeAscii = (offset: number, value: string) => {
    for (let i = 0; i < value.length; i += 1) {
      view.setUint8(offset + i, value.charCodeAt(i));
    }
  };
  writeAscii(0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeAscii(8, "WAVE");
  writeAscii(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, channels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * blockAlign, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bits, true);
  writeAscii(36, "data");
  view.setUint32(40, dataBytes, true);
  for (let i = 0; i < samples.length; i += 1) {
    const clamped = Math.max(-1, Math.min(1, samples[i] ?? 0));
    view.setInt16(44 + i * 2, Math.round(clamped * 32_767), true);
  }
  return new Uint8Array(buffer);
}

export function cleanText(raw: string): string {
  let text = raw.trim();
  if (text.startsWith("<think>")) {
    const end = text.indexOf("</think>");
    text = end >= 0 ? text.slice(end + "</think>".length) : "";
  }
  return text.trim();
}

function frameRms(samples: Float32Array, frame: number): Float32Array {
  const count = Math.floor(samples.length / frame);
  const rms = new Float32Array(count);
  for (let i = 0; i < count; i += 1) {
    let sum = 0;
    const base = i * frame;
    for (let j = 0; j < frame; j += 1) {
      const value = samples[base + j] ?? 0;
      sum += value * value;
    }
    rms[i] = Math.sqrt(sum / frame + 1e-12);
  }
  return rms;
}

function percentile(sorted: Float32Array, fraction: number): number {
  if (sorted.length === 0) return 0;
  const index = Math.min(
    sorted.length - 1,
    Math.max(0, Math.round((sorted.length - 1) * fraction)),
  );
  return sorted[index] ?? 0;
}

function quietThreshold(rms: Float32Array): number {
  const sorted = rms.slice().sort();
  const noise = percentile(sorted, 0.1);
  const loud = percentile(sorted, 0.9);
  return Math.max(0.003, Math.min(noise * 2.5, loud * 0.5));
}

function framesOf(seconds: number): number {
  return Math.max(1, Math.round(seconds / FRAME_SECONDS));
}

/**
 * Silence runs that intersect frames [lo, hi]. `first` and `last` are clipped
 * to the window; `length` is the run's true length in frames, so a silence
 * that starts inside the window and continues past it still counts as long.
 */
function silenceRuns(
  quiet: Uint8Array,
  lo: number,
  hi: number,
): Array<{ first: number; last: number; length: number }> {
  const runs: Array<{ first: number; last: number; length: number }> = [];
  let i = lo;
  while (i <= hi) {
    if (!quiet[i]) {
      i += 1;
      continue;
    }
    let j = i;
    while (j + 1 < quiet.length && quiet[j + 1]) j += 1;
    runs.push({ first: i, last: Math.min(j, hi), length: j - i + 1 });
    i = j + 1;
  }
  return runs;
}

/**
 * Where to end a piece that starts before frame `lo` and must end by frame
 * `hi`: the middle of the latest silence long enough to be a clean cut (a
 * sentence or speaker change first, a gap between words second), or, when the
 * window holds no silence at all, the quietest tenth of a second before `hi`.
 * Taking the latest qualifying silence keeps pieces as long as possible.
 */
function cutPoint(
  rms: Float32Array,
  quiet: Uint8Array,
  lo: number,
  hi: number,
  preferSeconds: number,
  acceptSeconds: number,
): number {
  const runs = silenceRuns(quiet, lo, hi);
  for (const need of [framesOf(preferSeconds), framesOf(acceptSeconds)]) {
    for (let k = runs.length - 1; k >= 0; k -= 1) {
      const run = runs[k]!;
      if (run.length >= need) {
        return ((run.first + run.last + 1) / 2) * FRAME_SECONDS;
      }
    }
  }
  const span = framesOf(QUIETEST_SPAN_SECONDS);
  const from = Math.max(lo, hi - framesOf(QUIETEST_WINDOW_SECONDS) + 1);
  let best = hi;
  let bestLevel = Infinity;
  // Strict `<` scanning backwards: of equal spots the latest one wins.
  for (let end = hi; end - span + 1 >= from; end -= 1) {
    let sum = 0;
    for (let k = end - span + 1; k <= end; k += 1) sum += rms[k]!;
    if (sum < bestLevel) {
      bestLevel = sum;
      best = end;
    }
  }
  // The middle of that stretch, so quiet audio is left on both sides of the cut.
  return (best - (span - 1) / 2) * FRAME_SECONDS;
}

export interface ChunkPlanOptions {
  /**
   * Never end a piece sooner than this after it starts, unless what is left
   * is shorter than two of these and has to be shared. A piece that is too
   * short gives the model too little context to decode the speech in it.
   */
  minSeconds?: number;
  /** A silence at least this long is the preferred place to cut. */
  preferPauseSeconds?: number;
  /** A silence at least this long is still a clean place to cut. */
  acceptPauseSeconds?: number;
}

/**
 * Split audio into pieces no longer than `maxSeconds`, cut in silence.
 *
 * Each piece is decoded on its own, so a cut in the middle of a sentence only
 * makes the next piece start cold; a cut in the middle of a word costs that
 * word. The planner therefore looks for silence anywhere between `minSeconds`
 * and `maxSeconds` after the piece's start, and only falls back to the
 * quietest spot near the limit when there is none.
 *
 * The tail is never left as a sliver: a cut must leave nothing or at least
 * `minSeconds`, and whatever is left within `maxSeconds` becomes one piece.
 */
export function planChunks(
  samples: Float32Array,
  sampleRate = TARGET_RATE,
  maxSeconds = 35,
  options: ChunkPlanOptions = {},
): AudioChunk[] {
  if (maxSeconds <= MIN_CHUNK_SECONDS) {
    throw new Error(`maxSeconds must exceed ${MIN_CHUNK_SECONDS}`);
  }
  const totalS = samples.length / sampleRate;
  if (totalS <= 0) return [];
  if (totalS <= maxSeconds) return [{ startS: 0, endS: totalS }];

  const minSeconds = Math.max(
    MIN_CHUNK_SECONDS,
    Math.min(options.minSeconds ?? DEFAULT_MIN_SECONDS, maxSeconds * 0.6),
  );
  const prefer = options.preferPauseSeconds ?? PREFER_PAUSE_SECONDS;
  const accept = options.acceptPauseSeconds ?? ACCEPT_PAUSE_SECONDS;

  const frame = Math.floor(sampleRate * FRAME_SECONDS);
  const rms = frameRms(samples, frame);
  const threshold = quietThreshold(rms);
  const quiet = new Uint8Array(rms.length);
  for (let i = 0; i < rms.length; i += 1) {
    quiet[i] = (rms[i] ?? 0) < threshold ? 1 : 0;
  }

  const chunks: AudioChunk[] = [];
  let startS = 0;
  while (startS < totalS) {
    const remaining = totalS - startS;
    if (remaining <= maxSeconds) {
      chunks.push({ startS, endS: totalS });
      break;
    }
    const loS = startS + minSeconds;
    const hiS = Math.min(startS + maxSeconds, startS + remaining - minSeconds);
    let cut: number;
    if (hiS <= loS) {
      // Less than two minimum pieces left: share what is there equally.
      cut = startS + remaining / 2;
    } else {
      const lo = Math.max(0, Math.floor(loS / FRAME_SECONDS));
      const hi = Math.min(rms.length - 1, Math.floor(hiS / FRAME_SECONDS));
      cut = cutPoint(rms, quiet, lo, hi, prefer, accept);
      cut = Math.min(hiS, Math.max(loS, cut));
    }
    chunks.push({ startS, endS: cut });
    startS = cut;
  }
  return chunks;
}

export function sliceSamples(
  samples: Float32Array,
  chunk: AudioChunk,
  sampleRate = TARGET_RATE,
): Float32Array {
  return samples.subarray(
    Math.floor(chunk.startS * sampleRate),
    Math.floor(chunk.endS * sampleRate),
  );
}

/**
 * Halve one span, cutting in a pause near its middle when it has one.
 *
 * Used to retry a span the model could not decode in one go. Both halves are
 * shorter than the span, so retrying always makes progress. The span's own
 * level decides what counts as silence: a short span can be all speech, and a
 * threshold taken from the whole recording would find no pause in it.
 */
export function splitAtPause(
  samples: Float32Array,
  sampleRate: number,
  span: AudioChunk,
  options: { preferPauseSeconds?: number; acceptPauseSeconds?: number } = {},
): [AudioChunk, AudioChunk] {
  const lengthS = span.endS - span.startS;
  const midS = span.startS + lengthS / 2;
  const frame = Math.floor(sampleRate * FRAME_SECONDS);
  const part = sliceSamples(samples, span, sampleRate);
  const rms = frameRms(part, frame);
  if (rms.length < 3) {
    return [
      { startS: span.startS, endS: midS },
      { startS: midS, endS: span.endS },
    ];
  }
  const threshold = quietThreshold(rms);
  const quiet = new Uint8Array(rms.length);
  for (let i = 0; i < rms.length; i += 1) {
    quiet[i] = (rms[i] ?? 0) < threshold ? 1 : 0;
  }
  // Only a pause near the middle: the halves must both stay long.
  const lo = Math.max(1, Math.floor((lengthS * 0.35) / FRAME_SECONDS));
  const hi = Math.min(rms.length - 2, Math.ceil((lengthS * 0.65) / FRAME_SECONDS));
  if (hi < lo) {
    return [
      { startS: span.startS, endS: midS },
      { startS: midS, endS: span.endS },
    ];
  }
  const runs = silenceRuns(quiet, lo, hi);
  const prefer = framesOf(options.preferPauseSeconds ?? PREFER_PAUSE_SECONDS);
  const accept = framesOf(options.acceptPauseSeconds ?? ACCEPT_PAUSE_SECONDS);
  let cutS = midS;
  let bestDistance = Infinity;
  for (const need of [prefer, accept]) {
    for (const run of runs) {
      if (run.length < need) continue;
      const centreS = ((run.first + run.last + 1) / 2) * FRAME_SECONDS;
      const distance = Math.abs(centreS - lengthS / 2);
      if (distance < bestDistance) {
        bestDistance = distance;
        cutS = span.startS + centreS;
      }
    }
    if (bestDistance < Infinity) break;
  }
  return [
    { startS: span.startS, endS: cutS },
    { startS: cutS, endS: span.endS },
  ];
}

export function shouldSplitEmpty(samples: Float32Array): boolean {
  return samples.length > MIN_CHUNK_SAMPLES;
}
