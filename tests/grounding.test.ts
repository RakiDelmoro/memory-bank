import { describe, expect, test } from "bun:test";

import {
  chunkTranscript,
  localCandidates,
  numbersIn,
  quoteExists,
  statementSupported,
  ungroundedNumbers,
  valueGroundedInQuote,
} from "../src/grounding.ts";

describe("grounding helpers", () => {
  test("chunks long transcripts with full coverage and overlap", () => {
    const transcript = Array.from(
      { length: 40 },
      (_, index) => `Sentence number ${index} discusses the concrete slab.`,
    ).join(" ");
    const chunks = chunkTranscript(transcript, 260, 40);
    expect(chunks.length).toBeGreaterThan(2);
    expect(chunks[0]?.start).toBe(0);
    expect(chunks.at(-1)?.end).toBe(transcript.length);
    for (let index = 1; index < chunks.length; index += 1) {
      expect(chunks[index]!.start).toBeLessThan(chunks[index - 1]!.end);
    }
    expect(chunks.map((chunk) => chunk.text).join(" ")).toContain(
      "Sentence number 39",
    );
  });

  test("quotes must exist verbatim ignoring case and spacing", () => {
    const transcript = "We discussed wind uplift on the west wall.";
    expect(quoteExists("wind uplift on the WEST wall", transcript)).toBe(true);
    expect(quoteExists("wind uplift on the west wall and roof", transcript)).toBe(false);
    expect(quoteExists("xx", transcript)).toBe(false);
  });

  test("keys and entities must be grounded in their quote", () => {
    expect(
      valueGroundedInQuote("75 mm", "the slab has 75mm concrete cover"),
    ).toBe(true);
    expect(
      valueGroundedInQuote("septic tank", "raise the septic tank above water"),
    ).toBe(true);
    expect(valueGroundedInQuote("foundation bolt", "west wall")).toBe(false);
  });

  test("paraphrased statements keep numbers grounded", () => {
    expect(
      statementSupported("Use 8 mm bolts for the plate", "we use 8 mm bolts on it"),
    ).toBe(true);
    expect(
      statementSupported("Use 9 mm bolts for the plate", "we use 8 mm bolts on it"),
    ).toBe(false);
  });

  test("numbers normalize units and commas and detect additions", () => {
    expect(numbersIn("75 mm and 1,000 millimeters")).toEqual(["75mm", "1000mm"]);
    expect(ungroundedNumbers("1,000 mm and 8 mm", "1000 mm")).toEqual(["8mm"]);
    expect(ungroundedNumbers("75mm", "75 millimeters")).toEqual([]);
  });

  test("local candidates include numbers, names, and repeated phrases", () => {
    const text =
      "Angela measured 75 mm on the GI strap. The GI strap holds the concrete slab.";
    const candidates = localCandidates(text);
    expect(candidates.some((term) => /75\s?mm/i.test(term))).toBe(true);
    expect(candidates.some((term) => /Angela/i.test(term))).toBe(true);
    expect(candidates.some((term) => /GI strap/i.test(term))).toBe(true);
  });
});
