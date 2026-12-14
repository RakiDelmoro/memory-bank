import { describe, expect, test } from "bun:test";

import { decodeWav, encodeWav, planChunks } from "../src/audio.ts";

function tone(seconds: number, value: number, rate = 16_000): Float32Array {
  return new Float32Array(Math.round(seconds * rate)).fill(value);
}

function join(...parts: Float32Array[]): Float32Array {
  const out = new Float32Array(parts.reduce((sum, part) => sum + part.length, 0));
  let offset = 0;
  for (const part of parts) {
    out.set(part, offset);
    offset += part.length;
  }
  return out;
}

function lengths(chunks: Array<{ startS: number; endS: number }>): number[] {
  return chunks.map((chunk) => Math.round(chunk.endS - chunk.startS));
}

describe("audio", () => {
  test("WAV encode and decode round trip", () => {
    const samples = Float32Array.from([0, 0.5, -0.5, 0.25]);
    const decoded = decodeWav(encodeWav(samples));
    expect(decoded.sampleRate).toBe(16_000);
    expect(decoded.samples.length).toBe(samples.length);
    for (let i = 0; i < samples.length; i += 1) {
      expect(decoded.samples[i]!).toBeCloseTo(samples[i]!, 3);
    }
  });

  test("cuts in a sentence pause before the hard limit", () => {
    // Pauses at 31-32 s and 62-63 s; the limit is 35 s and the minimum 20 s.
    // The 34.5 s tail fits in one piece.
    const wav = join(
      tone(31, 0.05),
      tone(1, 0),
      tone(30, 0.05),
      tone(1, 0),
      tone(34.5, 0.05),
    );
    const chunks = planChunks(wav, 16_000, 35);
    // Both cuts land inside a pause, not at the 35 s limit.
    expect(chunks).toHaveLength(3);
    expect(chunks[0]!.startS).toBe(0);
    expect(chunks[1]!.startS).toBeGreaterThan(31);
    expect(chunks[1]!.startS).toBeLessThan(32);
    expect(chunks[2]!.startS).toBeGreaterThan(62);
    expect(chunks[2]!.startS).toBeLessThan(63);
    expect(chunks.at(-1)!.endS).toBeCloseTo(97.5);
  });

  test("takes a short pause when no long one is in the window", () => {
    // A 0.4 s pause at 25-25.4 s (acceptable, not preferred) and a 1 s pause
    // at 12-13 s (preferred but before the 20 s minimum).
    const wav = join(tone(12, 0.05), tone(1, 0), tone(12, 0.05), tone(0.4, 0), tone(30, 0.05));
    const chunks = planChunks(wav, 16_000, 35);
    expect(chunks[0]!.startS).toBe(0);
    expect(chunks[0]!.endS).toBeCloseTo(25.2, 1);
  });

  test("never cuts before the minimum to reach a pause", () => {
    // The only pause is at 8-9 s, well inside the 20 s minimum.
    const wav = join(tone(8, 0.05), tone(1, 0), tone(41, 0.05));
    const chunks = planChunks(wav, 16_000, 35);
    expect(chunks[0]!.endS).toBeGreaterThanOrEqual(20);
    expect(chunks[0]!.endS).toBeLessThanOrEqual(35);
  });

  test("cuts at the quietest spot when speech never pauses", () => {
    // 0.05 everywhere, a touch quieter at 30-30.1 s.
    const wav = join(tone(30, 0.05), tone(0.1, 0.02), tone(19.9, 0.05));
    const chunks = planChunks(wav, 16_000, 35);
    expect(chunks).toHaveLength(2);
    expect(chunks[0]!.endS).toBeGreaterThan(29.5);
    expect(chunks[0]!.endS).toBeLessThan(31);
  });

  test("pieces tile the recording exactly, in order, with no sliver", () => {
    const wav = join(tone(50, 0.05), tone(1, 0), tone(47, 0.05), tone(0.5, 0), tone(22, 0.05));
    const chunks = planChunks(wav, 16_000, 35);
    expect(chunks[0]!.startS).toBe(0);
    expect(chunks.at(-1)!.endS).toBeCloseTo(120.5);
    for (let i = 1; i < chunks.length; i += 1) {
      expect(chunks[i]!.startS).toBe(chunks[i - 1]!.endS);
    }
    // The 22 s tail is kept whole rather than split into a sliver.
    expect(lengths(chunks).every((length) => length >= 20)).toBe(true);
  });

  test("shares a remainder shorter than two minimum pieces", () => {
    // 38 s: one 35 s piece would leave 3 s, so it is split in two.
    const chunks = planChunks(tone(38, 0.05), 16_000, 35);
    expect(lengths(chunks)).toEqual([19, 19]);
  });

  test("a lower minimum reaches a pause the default minimum cannot", () => {
    // One 1 s pause at 8-9 s, then speech to 45 s.
    const wav = join(tone(8, 0.05), tone(1, 0), tone(36, 0.05));
    const loose = planChunks(wav, 16_000, 35, {
      minSeconds: 5,
      preferPauseSeconds: 0.9,
      acceptPauseSeconds: 0.9,
    });
    expect(loose[0]!.endS).toBeCloseTo(8.5, 1);

    // With the 20 s default the pause is out of reach, so the cut moves to the
    // quietest spot near the limit.
    const strict = planChunks(wav, 16_000, 35);
    expect(strict[0]!.endS).toBeGreaterThan(20);
  });

  test("keeps short and empty recordings coherent", () => {
    expect(planChunks(tone(12, 0.05), 16_000, 35)).toEqual([
      { startS: 0, endS: 12 },
    ]);
    expect(planChunks(new Float32Array(0), 16_000, 35)).toEqual([]);
  });

  test("refuses a limit too small to plan with", () => {
    expect(() => planChunks(tone(10, 0.05), 16_000, 0.5)).toThrow(/maxSeconds/);
  });
});
