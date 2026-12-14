import { chmodSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterAll, afterEach, describe, expect, test } from "bun:test";

import { encodeWav } from "../src/audio.ts";
import {
  AsrTranscriber,
  NonEnglishError,
  trimTail,
} from "../src/asr.ts";

/**
 * The line protocol of `native/asr-host`: a `ready` event, then one row per
 * utterance per job, then a `done` event. A job is the path of a list file
 * holding one "<path> <n_samples>" per line.
 */
const HEADER = '{"event":"ready","load_ms":1.0}';
const DONE = '{"event":"done","mel_ms":0,"encode_ms":0,"decode_ms":0}';

/** What the host reports for a decode that ran to the model's sequence cap. */
const TRUNCATED = "output truncated: decode stopped at the context budget";
/** What it reports for a decode its repetition guard stopped. */
const REPEATING =
  "output repetition: decode stopped when the output began repeating itself";

const scripts: string[] = [];

afterEach(() => {
  for (const path of scripts.splice(0)) {
    rmSync(path, { force: true });
  }
});

/**
 * A stand-in for the resident host. It answers every job from the list file it
 * is given, so a row exists only for an utterance the caller really wrote, and
 * each row names its utterance's file.
 *
 * - `failAbove`: every utterance longer than this many samples reports
 *   `failError`, which is what the model does when a decode runs to its cap.
 * - `error`: every utterance reports this instead, whatever its length.
 * - `language`: the detected language every successful row reports.
 * - `mixed`: report `es` for the second chunk and `en` for the rest.
 */
function fakeHost(
  options: {
    failAbove?: number;
    failError?: string;
    error?: string;
    language?: string;
    mixed?: boolean;
  } = {},
): string {
  const path = `/tmp/repartee-fake-host-${Math.random().toString(16).slice(2)}.sh`;
  writeFileSync(
    path,
    [
      "#!/bin/sh",
      `printf '%s\\n' '${HEADER}'`,
      `fail_above=${options.failAbove ?? 2000000000}`,
      `fail_error='${options.failError ?? TRUNCATED}'`,
      `always_error='${options.error ?? ""}'`,
      `lang='${options.language ?? "en"}'`,
      `mixed=${options.mixed ? 1 : 0}`,
      "while IFS= read -r list; do",
      '  [ -n "$list" ] || continue',
      '  while read -r file count; do',
      '    [ -n "$file" ] || continue',
      "    name=${file##*/}",
      "    name=${name%.f32}",
      '    case "$name" in',
      '      *-0001) if [ "$mixed" -eq 1 ]; then rowlang=es; else rowlang=$lang; fi ;;',
      '      *) rowlang=$lang ;;',
      "    esac",
      '    if [ -n "$always_error" ]; then',
      '      printf \'{"file":"%s","text":"","error":"%s","language":""}\\n\' "$file" "$always_error"',
      '    elif [ "$count" -gt "$fail_above" ]; then',
      '      printf \'{"file":"%s","text":"looped","error":"%s","language":""}\\n\' "$file" "$fail_error"',
      "    else",
      '      printf \'{"file":"%s","text":"%s","error":null,"language":"%s"}\\n\' "$file" "$name" "$rowlang"',
      "    fi",
      '  done < "$list"',
      `  printf '%s\\n' '${DONE}'`,
      "done",
      "exit 0",
      "",
    ].join("\n"),
  );
  chmodSync(path, 0o755);
  scripts.push(path);
  return path;
}

let modelRoot: string | null = null;

/** A file that exists so `available()` and the path checks pass. */
function fakeModel(): string {
  if (!modelRoot) {
    modelRoot = mkdtempSync(join(tmpdir(), "repartee-asr-model-"));
    writeFileSync(join(modelRoot, "model.gguf"), "");
  }
  return join(modelRoot, "model.gguf");
}

const MODEL = fakeModel();
const roots: string[] = [];

afterAll(() => {
  if (modelRoot) rmSync(modelRoot, { recursive: true, force: true });
});

/**
 * `seconds` of constant-level audio. A level above zero is what makes the
 * planner hard-cut at the limit, since silence is cut at a pause instead.
 */
function fixture(seconds: number, level = 0): string {
  const root = mkdtempSync(join(tmpdir(), "repartee-asr-test-"));
  roots.push(root);
  const path = join(root, "fixture.wav");
  writeFileSync(path, encodeWav(new Float32Array(16_000 * seconds).fill(level)));
  return path;
}

afterEach(() => {
  for (const root of roots.splice(0)) {
    rmSync(root, { recursive: true, force: true });
  }
});

describe("asr", () => {
  test("refuses to run without the model file", async () => {
    const asr = new AsrTranscriber({
      binary: "/bin/sh",
      model: "/nonexistent/model.gguf",
    });
    await expect(asr.transcribe("/tmp/whatever.wav")).rejects.toThrow(
      /ASR model not found/,
    );
  });

  test("joins chunk transcripts in order, keeps the plan, and stores no word timings", async () => {
    const asr = new AsrTranscriber({
      binary: fakeHost(),
      model: MODEL,
      chunkSeconds: 1,
      trimSeconds: 0,
    });
    try {
      // 2.5 s of silence at 16 kHz: three chunks at a 1 s limit.
      const transcript = await asr.transcribe(fixture(2.5));
      expect(transcript.text).toBe("0-0000 0-0001 0-0002");
      expect(transcript.words).toEqual([]);
      expect(transcript.language).toBe("en");
      expect(transcript.chunks.length).toBe(3);
      expect(transcript.gaps).toEqual([]);
      expect(transcript.ignored).toEqual([]);
      expect(transcript.model).toBe(MODEL);
    } finally {
      await asr.close();
    }
  });

  test("serves a second recording without reloading the model", async () => {
    const asr = new AsrTranscriber({
      binary: fakeHost(),
      model: MODEL,
      chunkSeconds: 60,
      trimSeconds: 0,
    });
    try {
      const first = await asr.transcribe(fixture(1));
      const second = await asr.transcribe(fixture(1));
      expect(first.text).toBe("0-0000");
      expect(second.text).toBe("0-0000");
    } finally {
      await asr.close();
    }
  });

  test("splits a chunk the model could not finish and keeps both halves", async () => {
    // Speech that never pauses: the 12 s span fails, its two 6 s halves decode.
    const asr = new AsrTranscriber({
      binary: fakeHost({ failAbove: 100_000 }),
      model: MODEL,
      chunkSeconds: 60,
      trimSeconds: 0,
    });
    try {
      const transcript = await asr.transcribe(fixture(12, 0.05));
      expect(transcript.text).toBe("1-0000 1-0001");
      expect(transcript.gaps).toEqual([]);
    } finally {
      await asr.close();
    }
  });

  test("splits again when a half still fails, and keeps the parts in place", async () => {
    const asr = new AsrTranscriber({
      binary: fakeHost({ failAbove: 56_000 }),
      model: MODEL,
      chunkSeconds: 60,
      trimSeconds: 0,
    });
    try {
      // 12 s fails, its 6 s halves fail, the 3 s quarters decode.
      const transcript = await asr.transcribe(fixture(12, 0.05));
      expect(transcript.text).toBe("2-0000 2-0001 2-0002 2-0003");
      expect(transcript.gaps).toEqual([]);
    } finally {
      await asr.close();
    }
  });

  test("splits a chunk the repetition guard stopped the same way", async () => {
    const asr = new AsrTranscriber({
      binary: fakeHost({ failAbove: 100_000, failError: REPEATING }),
      model: MODEL,
      chunkSeconds: 60,
      trimSeconds: 0,
    });
    try {
      const transcript = await asr.transcribe(fixture(12, 0.05));
      expect(transcript.text).toBe("1-0000 1-0001");
      expect(transcript.gaps).toEqual([]);
    } finally {
      await asr.close();
    }
  });

  test("reports every span that failed down to the retry floor as a gap", async () => {
    const asr = new AsrTranscriber({
      binary: fakeHost({ failAbove: 0 }),
      model: MODEL,
      chunkSeconds: 60,
      trimSeconds: 0,
    });
    try {
      // Nothing decodes, so splitting stops at the floor. The recording is
      // returned with its missing spans named rather than failing the job.
      const transcript = await asr.transcribe(fixture(12, 0.05));
      expect(transcript.text).toBe("");
      expect(transcript.gaps).toEqual([
        { startS: 0, endS: 3 },
        { startS: 3, endS: 6 },
        { startS: 6, endS: 9 },
        { startS: 9, endS: 12 },
      ]);
    } finally {
      await asr.close();
    }
  });

  test("never splits a span already at the retry floor", async () => {
    const asr = new AsrTranscriber({
      binary: fakeHost({ failAbove: 0 }),
      model: MODEL,
      chunkSeconds: 60,
      trimSeconds: 0,
    });
    try {
      const transcript = await asr.transcribe(fixture(5, 0.05));
      expect(transcript.gaps).toEqual([{ startS: 0, endS: 5 }]);
    } finally {
      await asr.close();
    }
  });

  test("fails the job on a per-chunk error that splitting cannot fix", async () => {
    const asr = new AsrTranscriber({
      binary: fakeHost({ error: "wav: bad header" }),
      model: MODEL,
      chunkSeconds: 60,
      trimSeconds: 0,
    });
    try {
      await expect(asr.transcribe(fixture(1))).rejects.toThrow(/bad header/);
    } finally {
      await asr.close();
    }
  });

  test("drops a non-English chunk and records it as ignored", async () => {
    const asr = new AsrTranscriber({
      binary: fakeHost({ mixed: true }),
      model: MODEL,
      chunkSeconds: 1,
      trimSeconds: 0,
    });
    try {
      const transcript = await asr.transcribe(fixture(2.5));
      expect(transcript.text).toBe("0-0000 0-0002");
      expect(transcript.ignored).toEqual([transcript.chunks[1]!]);
      expect(transcript.language).toBe("en");
      expect(transcript.gaps).toEqual([]);
    } finally {
      await asr.close();
    }
  });

  test("skips a recording with no English speech", async () => {
    const asr = new AsrTranscriber({
      binary: fakeHost({ language: "es" }),
      model: MODEL,
      chunkSeconds: 1,
      trimSeconds: 0,
    });
    try {
      const error = await asr.transcribe(fixture(2.5)).catch((reason: unknown) => reason);
      expect(error).toBeInstanceOf(NonEnglishError);
      expect((error as Error).message).toMatch(
        /no speech in the required language.*es/,
      );
    } finally {
      await asr.close();
    }
  });

  test("trusts a forced language when the model reports no detection", async () => {
    const asr = new AsrTranscriber({
      binary: fakeHost({ language: "" }),
      model: MODEL,
      language: "en",
      requireLanguage: "en",
      chunkSeconds: 1,
      trimSeconds: 0,
    });
    try {
      const transcript = await asr.transcribe(fixture(2.5));
      expect(transcript.text).toBe("0-0000 0-0001 0-0002");
      expect(transcript.language).toBe("en");
      expect(transcript.ignored).toEqual([]);
    } finally {
      await asr.close();
    }
  });

  test("stores the detected language when the gate is disabled", async () => {
    const asr = new AsrTranscriber({
      binary: fakeHost({ language: "es" }),
      model: MODEL,
      requireLanguage: "",
      chunkSeconds: 1,
      trimSeconds: 0,
    });
    try {
      const transcript = await asr.transcribe(fixture(2.5));
      expect(transcript.text).toBe("0-0000 0-0001 0-0002");
      expect(transcript.language).toBe("es");
      expect(transcript.ignored).toEqual([]);
    } finally {
      await asr.close();
    }
  });
});

describe("trimTail", () => {
  /** One second of audio at the given rate, filled with a recognisable value. */
  function tone(seconds: number, rate = 16_000): Float32Array {
    return new Float32Array(seconds * rate).fill(0.5);
  }

  test("drops the configured tail and keeps the head", () => {
    const trimmed = trimTail(tone(100), 16_000, 57);
    expect(trimmed.length).toBe(43 * 16_000);
    expect(trimmed[0]).toBe(0.5);
  });

  test("empties a recording shorter than the trim", () => {
    // Deliberate: a session only opens after speech, so a file this short
    // holds nothing worth transcribing.
    expect(trimTail(tone(30), 16_000, 57).length).toBe(0);
  });

  test("leaves the recording alone when the trim is zero", () => {
    const samples = tone(100);
    expect(trimTail(samples, 16_000, 0).length).toBe(samples.length);
  });

  test("cuts whole seconds, not samples", () => {
    // A rate that does not divide evenly must still drop a whole number of
    // seconds rather than rounding into the kept audio.
    const trimmed = trimTail(tone(100, 22_050), 22_050, 57);
    expect(trimmed.length).toBe(43 * 22_050);
  });
});
