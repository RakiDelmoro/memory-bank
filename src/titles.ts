/**
 * Conversation titles.
 *
 * A graph node needs a name a person can read. The id is a timestamp and the
 * summary is a paragraph; a title is neither. The same model that writes
 * summaries and keys writes it, from the summary when there is one (the
 * summary covers the whole conversation) and otherwise from the start of the
 * transcript.
 *
 * A title is a label, not a retrieval signal: a model that returns nothing
 * usable leaves the conversation untitled rather than failing the job.
 */

import { InferenceClient, type JsonSchema } from "./inference.ts";
import { logger } from "./log.ts";

const log = logger("titles");

export const TITLE_PROMPT =
  "Write a title for this conversation. At most 8 words. A plain noun phrase " +
  "naming the specific subject: the material, part, product, or decision. " +
  "Use the conversation's own wording. No quotes, no final period, and never " +
  "the words conversation, discussion, meeting, or chat.";

/**
 * The server enforces this while decoding, so the reply is always an object
 * with a `title` string.
 */
export const TITLE_SCHEMA: JsonSchema = {
  name: "conversation_title",
  schema: {
    type: "object",
    properties: { title: { type: "string" } },
    required: ["title"],
  },
};

const MAX_TITLE_WORDS = 8;
const MAX_TITLE_LENGTH = 60;
/** How much of a transcript is read when the conversation has no summary. */
const TRANSCRIPT_CHARS = 6_000;
/**
 * The model reasons before it writes the JSON, and the reasoning length
 * follows the input: a 32-token cap truncated the reply to `{"title": "Min`,
 * and 256 truncated a 2,000-character summary to `{"title": "mineral wool"`.
 * 768 covers the longest summary in the archive. A reply that still runs out
 * leaves the conversation untitled.
 */
const MAX_TOKENS = 768;

/** Titles that name nothing. */
const GENERIC: Record<string, true> = {
  conversation: true, discussion: true, meeting: true, chat: true,
  talk: true, transcript: true, summary: true, untitled: true,
};

/** Clean a model's title, or null when it names nothing. */
export function normalizeTitle(raw: unknown): string | null {
  if (typeof raw !== "string") return null;
  const cleaned = raw
    .replace(/\s+/g, " ")
    .trim()
    .replace(/^[\s"'“”‘’.!?]+|[\s"'“”‘’.!?]+$/g, "");
  const words = cleaned.split(" ").filter(Boolean).slice(0, MAX_TITLE_WORDS);
  if (!words.length) return null;
  let title = words.join(" ");
  if (title.length > MAX_TITLE_LENGTH) {
    const cut = title.slice(0, MAX_TITLE_LENGTH);
    title = cut.slice(0, cut.lastIndexOf(" ")) || cut;
  }
  return GENERIC[title.toLowerCase()] ? null : title;
}

/**
 * A title for one conversation, or null when the model gives nothing usable.
 * Never throws: an untitled conversation is still a complete conversation.
 */
export async function extractTitle(
  entry: { summary: string; transcript: string },
  client: InferenceClient = new InferenceClient(),
): Promise<string | null> {
  const source =
    entry.summary.trim() || entry.transcript.trim().slice(0, TRANSCRIPT_CHARS);
  if (!source) return null;
  try {
    const reply = await client.askJson<{ title: string }>(
      [
        { role: "system", content: TITLE_PROMPT },
        { role: "user", content: source },
      ],
      MAX_TOKENS,
      TITLE_SCHEMA,
    );
    const title = normalizeTitle(reply.title);
    if (title) return title;
    log.warn("title extraction returned nothing usable");
  } catch (error) {
    log.warn("title extraction failed; the conversation stays untitled", error);
  }
  return null;
}
