/**
 * Deterministic grounding helpers for transcript metadata.
 *
 * The LLM extracts meaning; these helpers decide whether an extracted value is
 * actually present in the transcript. Chunking, local candidate mining, quote
 * checks, and number checks are all local and cheap.
 */

export interface TranscriptChunk {
  index: number;
  text: string;
  start: number;
  end: number;
}

const CHUNK_CHARS = 2_600;
const CHUNK_OVERLAP = 320;

const STOPWORDS: Record<string, true> = {
  the: true, and: true, for: true, that: true, this: true, with: true,
  what: true, when: true, where: true, which: true, who: true, how: true,
  did: true, does: true, was: true, were: true, are: true, you: true,
  your: true, our: true, about: true, into: true, over: true, from: true,
  can: true, could: true, would: true, should: true, have: true, has: true,
  had: true, not: true, but: true, all: true, any: true, say: true,
  said: true, tell: true, me: true, there: true, been: true, also: true,
  they: true, them: true, their: true, then: true, than: true, will: true,
  just: true, like: true, know: true, think: true, going: true, really: true,
  actually: true, okay: true, yeah: true, people: true, person: true,
  thing: true, things: true, time: true, day: true, today: true,
};

/**
 * Split a transcript into overlapping, sentence-aligned chunks so every part
 * of a long recording is sent to the model exactly once (plus overlap).
 */
export function chunkTranscript(
  text: string,
  chars = CHUNK_CHARS,
  overlap = CHUNK_OVERLAP,
): TranscriptChunk[] {
  if (!text.trim()) return [];
  if (text.length <= chars) {
    return [{ index: 0, text, start: 0, end: text.length }];
  }
  const chunks: TranscriptChunk[] = [];
  let start = 0;
  let index = 0;
  while (start < text.length) {
    let end = Math.min(text.length, start + chars);
    if (end < text.length) {
      const slice = text.slice(start, end);
      const boundary = Math.max(
        slice.lastIndexOf("\n"),
        slice.lastIndexOf(". "),
        slice.lastIndexOf("! "),
        slice.lastIndexOf("? "),
      );
      if (boundary >= Math.floor(chars * 0.5)) {
        end = start + boundary + 1;
      } else {
        const space = slice.lastIndexOf(" ");
        if (space >= Math.floor(chars * 0.5)) end = start + space;
      }
    }
    if (end <= start) end = Math.min(text.length, start + chars);
    chunks.push({ index, text: text.slice(start, end), start, end });
    if (end >= text.length) break;
    start = Math.max(start + 1, end - overlap);
    index += 1;
  }
  return chunks;
}

function normalizeForMatch(value: string): string {
  return value.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
}

function compactForMatch(value: string): string {
  return value.toLowerCase().replace(/[^a-z0-9]+/g, "");
}

function stemToken(token: string): string {
  return token.length > 3 && token.endsWith("s") ? token.slice(0, -1) : token;
}

function tokensForMatch(value: string): string[] {
  return normalizeForMatch(value)
    .split(" ")
    .filter((token) => token.length >= 2 && !STOPWORDS[token])
    .map(stemToken);
}

/** True when `quote` is a verbatim substring of `source` (whitespace/case ignored). */
export function quoteExists(quote: string, source: string): boolean {
  const wanted = normalizeForMatch(quote);
  if (wanted.length < 4) return false;
  return ` ${normalizeForMatch(source)} `.includes(` ${wanted} `);
}

/** True when a key/entity/topic value is actually present in its quote. */
export function valueGroundedInQuote(value: string, quote: string): boolean {
  const compactValue = compactForMatch(value);
  if (compactValue.length < 2 || normalizeForMatch(quote).length < 4) return false;
  if (compactForMatch(quote).includes(compactValue)) return true;
  const valueTokens = tokensForMatch(value);
  if (!valueTokens.length) return false;
  const quoteTokens = new Set(tokensForMatch(quote));
  const hits = valueTokens.filter((token) => quoteTokens.has(token)).length;
  return hits / valueTokens.length >= 0.6;
}

/**
 * For a paraphrased statement (decision/question/fact), require every number
 * it mentions to exist in the supporting quote and reasonable term overlap.
 */
export function statementSupported(value: string, quote: string): boolean {
  if (!value.trim() || !quote.trim()) return false;
  const quoteNumbers = new Set(numbersIn(quote));
  for (const number of numbersIn(value)) {
    if (!quoteNumbers.has(number)) return false;
  }
  const valueTokens = tokensForMatch(value);
  if (!valueTokens.length) return true;
  const quoteTokens = new Set(tokensForMatch(quote));
  const hits = valueTokens.filter((token) => quoteTokens.has(token)).length;
  return hits / valueTokens.length >= 0.3;
}

const UNIT_ALIASES: Array<[RegExp, string]> = [
  [/millimet(?:er|re)s?/g, "mm"],
  [/centimet(?:er|re)s?/g, "cm"],
  [/kilomet(?:er|re)s?/g, "km"],
  [/met(?:er|re)s?/g, "m"],
  [/kilograms?/g, "kg"],
  [/milligrams?/g, "mg"],
  [/grams?/g, "g"],
  [/pounds?|lbs?/g, "lb"],
  [/feet|foot/g, "ft"],
  [/inches|inch/g, "in"],
  [/percent/g, "%"],
];

export function normalizeNumber(raw: string): string {
  let value = raw.toLowerCase().replace(/,/g, "").replace(/\s+/g, "");
  for (const [pattern, unit] of UNIT_ALIASES) {
    value = value.replace(pattern, unit);
  }
  return value;
}

const NUMBER_RE =
  /(?<![a-z0-9])\d+(?:[.,]\d+)*(?:\s*(?:millimet(?:er|re)s?|centimet(?:er|re)s?|kilomet(?:er|re)s?|met(?:er|re)s?|kilograms?|milligrams?|grams?|pounds?|lbs?|feet|foot|inches|inch|percent|km|mm|cm|m|kg|g|mg|ft|in|%|v|a|w|kw|gb|mb|tb|php|usd|hz|°c))?(?![a-z0-9])/gi;

/** Numeric tokens (with optional units), normalized. */
export function numbersIn(text: string): string[] {
  return [...text.matchAll(NUMBER_RE)].map((match) => normalizeNumber(match[0]));
}

function numberCore(value: string): string {
  return (value.match(/^\d+(?:\.\d+)?/) ?? [""])[0]!;
}

/** Numbers in `text` that do not appear anywhere in `source`. */
export function ungroundedNumbers(text: string, source: string): string[] {
  const sourceNumbers = new Set(numbersIn(source));
  const sourceCores = new Set([...sourceNumbers].map(numberCore));
  const out: string[] = [];
  for (const number of new Set(numbersIn(text))) {
    if (sourceNumbers.has(number)) continue;
    const unitless = !/[a-z%°]/.test(number.replace(/^[0-9.]+/, ""));
    if (unitless && sourceCores.has(numberCore(number))) continue;
    out.push(number);
  }
  return out;
}

/**
 * Local candidate phrases for a chunk: numbers/units, capitalized names,
 * quoted strings, and repeated noun phrases. They guide the LLM toward terms
 * that actually occur in the text.
 */
export function localCandidates(text: string, limit = 40): string[] {
  const scores = new Map<string, { display: string; score: number }>();
  const add = (value: string, weight: number): void => {
    const display = value.trim().replace(/\s+/g, " ");
    if (display.length < 2 || display.length > 60) return;
    const normalized = display.toLowerCase();
    if (STOPWORDS[normalized]) return;
    const prior = scores.get(normalized);
    if (prior) prior.score += weight;
    else scores.set(normalized, { display, score: weight });
  };

  for (const match of text.matchAll(NUMBER_RE)) add(match[0], 3);
  for (const match of text.matchAll(/[“"']([^“"']{2,60})[”"']/g)) add(match[1]!, 2);
  for (const match of text.matchAll(
    /\b[A-Z][A-Za-z0-9-]{1,}(?:\s+[A-Z][A-Za-z0-9-]+){0,2}\b/g,
  )) {
    const value = match[0];
    if (
      value
        .split(/\s+/)
        .some((word) => STOPWORDS[word.toLowerCase()])
    ) {
      continue;
    }
    add(value, value.includes(" ") || /^[A-Z0-9-]{2,}$/.test(value) ? 3 : 1);
  }

  const words =
    text
      .toLowerCase()
      .match(/[a-z][a-z0-9-]+/g)
      ?.filter((word) => !STOPWORDS[word]) ?? [];
  const counts = new Map<string, number>();
  for (let size = 2; size <= 3; size += 1) {
    for (let index = 0; index + size <= words.length; index += 1) {
      const phrase = words.slice(index, index + size).join(" ");
      counts.set(phrase, (counts.get(phrase) ?? 0) + 1);
    }
  }
  for (const [phrase, count] of counts) {
    if (count >= 2) add(phrase, count);
  }

  return [...scores.values()]
    .sort(
      (left, right) =>
        right.score - left.score ||
        left.display.localeCompare(right.display),
    )
    .slice(0, limit)
    .map((item) => item.display);
}
