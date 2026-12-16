import {
  closeSync,
  existsSync,
  fsyncSync,
  mkdirSync,
  openSync,
  readFileSync,
  readdirSync,
  renameSync,
  statSync,
  unlinkSync,
  writeFileSync,
  writeSync,
} from "node:fs";
import { basename, dirname, join } from "node:path";
import { parse as parseYaml, stringify as stringifyYaml } from "yaml";

import { chunkTranscript } from "./grounding.ts";
import { logger } from "./log.ts";
import type {
  Entry,
  EntryRow,
  EntrySectionRow,
  NoteEvidence,
  NoteQuote,
  NoteReflection,
  NoteSection,
  ReflectionKind,
} from "./types.ts";

const log = logger("knowledge-base");
const SCHEMA_VERSION = 4;
const DATE_RE = /^\d{4}-\d{2}-\d{2}$/;

export function dateFor(entry: Entry): string {
  const date = entry.startedAt?.slice(0, 10);
  return date && DATE_RE.test(date) ? date : "unknown";
}

export function pathFor(root: string, entry: Entry): string {
  return join(root, dateFor(entry), `${entry.id}.md`);
}

function entryFiles(root: string): string[] {
  if (!existsSync(root)) return [];
  const files: string[] = [];
  for (const day of readdirSync(root, { withFileTypes: true })) {
    if (!day.isDirectory()) continue;
    for (const file of readdirSync(join(root, day.name), {
      withFileTypes: true,
    })) {
      if (file.isFile() && file.name.endsWith(".md")) {
        files.push(join(root, day.name, file.name));
      }
    }
  }
  return files.sort();
}

export function find(root: string, sessionId: string): string | null {
  const matches = entryFiles(root).filter(
    (path) => basename(path) === `${sessionId}.md`,
  );
  if (matches.length > 1) {
    throw new Error(`duplicate conversation id: ${sessionId}`);
  }
  return matches[0] ?? null;
}

export function exists(root: string, sessionId: string): boolean {
  return find(root, sessionId) !== null;
}

function sectionLabel(section: NoteSection): string {
  const topics = section.topics.slice(0, 2).join(" · ");
  if (topics) return topics;
  const keys = section.keys.slice(0, 2).join(" · ");
  if (keys) return keys;
  const summary = section.summary.split(/[.!?]/)[0]?.trim() ?? "";
  return summary.slice(0, 60) || section.id;
}

function sectionTranscripts(
  entry: Entry,
): NoteSection[] {
  if (entry.sections?.length) {
    return entry.sections.map((section, index) => ({
      ...section,
      id: section.id || `S${String(index + 1).padStart(2, "0")}`,
      decisions: section.decisions ?? [],
      questions: section.questions ?? [],
      reflections: section.reflections ?? [],
      aliases: section.aliases ?? [],
    }));
  }

  // Legacy callers/tests may construct an Entry from only the global fields.
  // Split its transcript into disjoint windows and attach the global card so
  // the rendered note still has a valid complete section list.
  const transcript = entry.transcript.trim();
  const slices = transcript.length
    ? chunkTranscript(transcript, 2_600, 0)
    : [{ index: 0, text: "", start: 0, end: 0 }];
  const decisions: NoteEvidence[] = entry.decisions.map((text, index) => ({
    id: `D${String(index + 1).padStart(2, "0")}`,
    text,
    quote: "",
    startChar: null,
    endChar: null,
  }));
  const questions: NoteEvidence[] = entry.questions.map((text, index) => ({
    id: `Q${String(index + 1).padStart(2, "0")}`,
    text,
    quote: "",
    startChar: null,
    endChar: null,
  }));
  return slices.map((slice, index) => ({
    id: `S${String(index + 1).padStart(2, "0")}`,
    startChar: slice.start,
    endChar: slice.end,
    summary: entry.gist || entry.summary.split("\n")[0]?.trim() || entry.title || "",
    topics: entry.topics,
    entities: entry.entities,
    decisions: index === 0 ? decisions : [],
    questions: index === 0 ? questions : [],
    reflections: [],
    keys: entry.keys,
    aliases: [],
    transcript: slice.text,
  }));
}

function sectionThemes(entry: Entry): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  const add = (value: string): void => {
    const text = value.replace(/\s+/g, " ").trim();
    if (!text) return;
    const key = text.toLowerCase();
    if (seen.has(key)) return;
    seen.add(key);
    out.push(text);
  };
  if (entry.themes?.length) {
    for (const theme of entry.themes) add(theme);
    return out;
  }
  if (entry.title) add(entry.title);
  return out;
}

function renderList(values: string[]): string {
  return values.length ? values.join(", ") : "(none)";
}

function fenceFor(transcript: string): string {
  const runs = transcript.match(/`+/g) ?? [];
  const longest = runs.reduce((max, run) => Math.max(max, run.length), 0);
  return "`".repeat(Math.max(3, longest + 1));
}

function formatQuotedRange(quote: string, startChar: number | null, endChar: number | null): string {
  const range =
    startChar !== null && endChar !== null
      ? ` (chars ${startChar}–${endChar})`
      : "";
  return `${JSON.stringify(quote)}${range}`;
}

function renderReflections(section: NoteSection): string {
  const reflections = section.reflections ?? [];
  if (!reflections.length) return "(none)";
  return reflections
    .map((reflection) => {
      const evidence = reflection.evidence.length
        ? reflection.evidence.length === 1
          ? formatQuotedRange(
              reflection.evidence[0]!.quote,
              reflection.evidence[0]!.startChar,
              reflection.evidence[0]!.endChar,
            )
          : `\n${reflection.evidence
              .map(
                (item) =>
                  `    - ${formatQuotedRange(item.quote, item.startChar, item.endChar)}`,
              )
              .join("\n")}`
        : "(none)";
      const evidenceLine =
        reflection.evidence.length > 1
          ? `  - **Evidence:**${evidence}`
          : `  - **Evidence:** ${evidence}`;
      return (
        `- **${reflection.id} · ${reflection.kind}**\n` +
        `  - **Question:** ${reflection.question}\n` +
        `  - **Answer:** ${reflection.answer}\n` +
        evidenceLine
      );
    })
    .join("\n\n");
}

function render(entry: Entry): string {
  const sections = sectionTranscripts(entry);
  const themes = sectionThemes(entry);
  const reflectionCount = sections.reduce(
    (count, section) => count + (section.reflections?.length ?? 0),
    0,
  );
  const meta = {
    schema: SCHEMA_VERSION,
    id: entry.id,
    device: entry.device,
    started_at: entry.startedAt,
    ended_at: entry.endedAt,
    duration_s: entry.durationS,
    language: entry.language,
    model: entry.model,
    audio: entry.audio,
    audio_bytes: entry.audioBytes,
    status: entry.status,
    created_at: entry.createdAt,
    gist: entry.gist,
    themes,
    section_count: sections.length,
    reflection_count: reflectionCount,
  };
  const frontmatter = stringifyYaml(meta, { lineWidth: 0 });

  const map = sections.length
    ? sections
        .map(
          (section) =>
            `- **${section.id} · ${sectionLabel(section)}**\n` +
            `  - keys: ${renderList(section.keys)}\n` +
            `  - summary: ${section.summary || "(none)"}`,
        )
        .join("\n")
    : "- (no sections)";

  const keyIndexMap = new Map<
    string,
    { display: string; refs: string[] }
  >();
  for (const section of sections) {
    for (const term of [...section.keys, ...section.aliases]) {
      const key = term.toLowerCase();
      let item = keyIndexMap.get(key);
      if (!item) {
        item = { display: term, refs: [] };
        keyIndexMap.set(key, item);
      }
      if (!item.refs.includes(section.id)) item.refs.push(section.id);
    }
  }
  const keyIndex = [...keyIndexMap.values()]
    .sort((left, right) => left.display.localeCompare(right.display))
    .map((item) => `- ${item.display} → ${item.refs.join(", ")}`)
    .join("\n") || "- (none)";

  const decisions = sections
    .flatMap((section) =>
      section.decisions.map(
        (item) => `- ${item.id} · ${item.text} → ${section.id}`,
      ),
    )
    .join("\n") || "- (none)";
  const questions = sections
    .flatMap((section) =>
      section.questions.map(
        (item) => `- ${item.id} · ${item.text} → ${section.id}`,
      ),
    )
    .join("\n") || "- (none)";

  const sectionText = sections
    .map((section) => {
      const decisionLines = section.decisions.length
        ? section.decisions
            .map((item) => {
              const range =
                item.startChar !== null && item.endChar !== null
                  ? ` (chars ${item.startChar}–${item.endChar})`
                  : "";
              return `- **${item.id}:** ${item.text}\n  - Quote: ${JSON.stringify(item.quote)}${range}`;
            })
            .join("\n")
        : "(none)";
      const questionLines = section.questions.length
        ? section.questions
            .map((item) => {
              const range =
                item.startChar !== null && item.endChar !== null
                  ? ` (chars ${item.startChar}–${item.endChar})`
                  : "";
              return `- **${item.id}:** ${item.text}\n  - Quote: ${JSON.stringify(item.quote)}${range}`;
            })
            .join("\n")
        : "(none)";
      const fence = fenceFor(section.transcript);
      return (
        `## ${section.id} · ${sectionLabel(section)}\n\n` +
        `- **Span:** chars ${section.startChar}–${section.endChar}\n` +
        `- **Summary:** ${section.summary || "(none)"}\n` +
        `- **Keys:** ${renderList(section.keys)}\n` +
        `- **Aliases:** ${renderList(section.aliases)}\n` +
        `- **Topics:** ${renderList(section.topics)}\n` +
        `- **Entities:** ${renderList(section.entities)}\n\n` +
        `### Decisions\n\n${decisionLines}\n\n` +
        `### Questions\n\n${questionLines}\n\n` +
        `### Reflections\n\n${renderReflections(section)}\n\n` +
        `### Transcript\n\n${fence}text\n${section.transcript}\n${fence}`
      );
    })
    .join("\n\n");

  const body =
    `# Summary\n\n${entry.summary.trim()}\n\n` +
    `# Conversation Map\n\n${map}\n\n` +
    `# Key Index\n\n${keyIndex}\n\n` +
    `# Decision Register\n\n${decisions}\n\n` +
    `# Open Questions\n\n${questions}\n\n` +
    `# Sections\n\n${sectionText}\n`;
  return `---\n${frontmatter}---\n\n${body}`;
}

/** Write one conversation atomically. Existing files are kept unless forced. */
export function write(
  root: string,
  entry: Entry,
  force = false,
): string {
  const path = pathFor(root, entry);
  if (existsSync(path) && !force) return path;

  mkdirSync(join(root, dateFor(entry)), { recursive: true });
  const tmp = join(
    join(root, dateFor(entry)),
    `.${entry.id}.${process.pid}.${Date.now()}.tmp`,
  );
  try {
    const fd = openSync(tmp, "w");
    try {
      writeSync(fd, render(entry));
      fsyncSync(fd);
    } finally {
      closeSync(fd);
    }
    renameSync(tmp, path);
  } catch (error) {
    try {
      unlinkSync(tmp);
    } catch {
      // Best effort cleanup.
    }
    throw error;
  }
  return path;
}

function parseLegacySections(body: string): [string, string] {
  const text = body.replace(/^\n+/, "");
  const summaryMarker = "# Summary\n";
  const transcriptMarker = "# Transcript\n";
  if (!text.startsWith(summaryMarker)) {
    throw new Error("missing # Summary section");
  }
  const rest = text.slice(summaryMarker.length);
  const split = rest.indexOf(transcriptMarker);
  if (split < 0) throw new Error("missing # Transcript section");
  return [
    rest.slice(0, split).trim(),
    rest.slice(split + transcriptMarker.length).trim(),
  ];
}

function splitList(value: string): string[] {
  if (!value.trim() || value.trim() === "(none)") return [];
  return value
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean);
}

function readField(block: string, label: string): string {
  const escaped = label.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const match = block.match(
    new RegExp(`^- \\*\\*${escaped}:\\*\\*\\s*(.*)$`, "m"),
  );
  return match?.[1]?.trim() ?? "";
}

function parseEvidenceBlock(
  block: string,
  heading: "Decisions" | "Questions",
): NoteEvidence[] {
  const sectionMatch = block.match(
    new RegExp(`### ${heading}\\s*\\n([\\s\\S]*?)(?=\\n### |$)`),
  );
  if (!sectionMatch) return [];
  const lines = sectionMatch[1]!.split(/\r?\n/);
  const out: NoteEvidence[] = [];
  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index]!;
    const main = line.match(/^- \*\*([DQ]\d+):\*\*\s*(.*)$/);
    if (!main) continue;
    let quote = "";
    let startChar: number | null = null;
    let endChar: number | null = null;
    const next = lines[index + 1];
    if (next?.trimStart().startsWith("- Quote:")) {
      let value = next.trimStart().slice("- Quote:".length).trim();
      const range = value.match(/ \(chars (\d+)[–-](\d+)\)$/);
      if (range) {
        startChar = Number(range[1]);
        endChar = Number(range[2]);
        value = value.slice(0, range.index).trim();
      }
      try {
        const decoded = JSON.parse(value);
        quote = typeof decoded === "string" ? decoded : value;
      } catch {
        quote = value.replace(/^"|"$/g, "");
      }
      index += 1;
    }
    out.push({
      id: main[1]!,
      text: main[2]!.trim(),
      quote,
      startChar,
      endChar,
    });
  }
  return out;
}

function parseQuoteLine(value: string): NoteQuote | null {
  let text = value.trim();
  const range = text.match(/^(.*?)\s+\(chars (\d+)[–-](\d+)\)$/);
  let startChar: number | null = null;
  let endChar: number | null = null;
  if (range) {
    startChar = Number(range[2]);
    endChar = Number(range[3]);
    text = range[1]!.trim();
  }
  let quote = text;
  try {
    const decoded = JSON.parse(text);
    if (typeof decoded === "string") quote = decoded;
  } catch {
    quote = text.replace(/^"|"$/g, "");
  }
  return quote ? { quote, startChar, endChar } : null;
}

function parseReflectionBlock(block: string): NoteReflection[] {
  const sectionMatch = block.match(
    /### Reflections\s*\n([\s\S]*?)(?=\n### |$)/,
  );
  if (!sectionMatch) return [];
  const lines = sectionMatch[1]!.split(/\r?\n/);
  const out: NoteReflection[] = [];
  let current: NoteReflection | null = null;
  let readingEvidence = false;
  const keep = (): void => {
    if (
      current &&
      current.question.trim() &&
      current.answer.trim() &&
      current.evidence.length
    ) {
      out.push(current);
    }
    current = null;
    readingEvidence = false;
  };
  for (const line of lines) {
    const header = line.match(
      /^- \*\*(R[^*]+?)\s+·\s+(direct|consolidated|entity)\*\*\s*$/,
    );
    if (header) {
      keep();
      current = {
        id: header[1]!.trim(),
        kind: header[2] as ReflectionKind,
        question: "",
        answer: "",
        evidence: [],
      };
      continue;
    }
    if (!current) continue;
    const question = line.match(/^\s*- \*\*Question:\*\*\s*(.*)$/);
    if (question) {
      current.question = question[1]!.trim();
      readingEvidence = false;
      continue;
    }
    const answer = line.match(/^\s*- \*\*Answer:\*\*\s*(.*)$/);
    if (answer) {
      current.answer = answer[1]!.trim();
      readingEvidence = false;
      continue;
    }
    const evidence = line.match(/^\s*- \*\*Evidence:\*\*\s*(.*)$/);
    if (evidence) {
      readingEvidence = true;
      const inline = evidence[1]!.trim();
      if (inline && inline !== "(none)") {
        const item = parseQuoteLine(inline);
        if (item) current.evidence.push(item);
      }
      continue;
    }
    if (readingEvidence) {
      const item = line.match(/^\s{2,}- (.+)$/);
      if (item) {
        const quote = parseQuoteLine(item[1]!);
        if (quote) current.evidence.push(quote);
      }
    }
  }
  keep();
  return out;
}

function parseSectionTranscript(block: string): string {
  const marker = block.match(/\n### Transcript\s*\n/);
  if (!marker || marker.index === undefined) return "";
  const rest = block.slice(marker.index + marker[0].length);
  const fence = rest.match(/^(`{3,})text\r?\n([\s\S]*?)\r?\n\1(?:\r?\n)?\s*$/);
  if (!fence) return rest.trim();
  return fence[2] ?? "";
}

function parseConversationBook(body: string): {
  summary: string;
  sections: NoteSection[];
} {
  const summaryStart = body.indexOf("# Summary");
  let summary = "";
  if (summaryStart >= 0) {
    const rest = body.slice(summaryStart + "# Summary".length);
    const nextHeading = rest.search(/\n# /);
    summary = (nextHeading >= 0 ? rest.slice(0, nextHeading) : rest).trim();
  }
  const sectionsStart = body.indexOf("# Sections");
  if (sectionsStart < 0) return { summary, sections: [] };
  const sectionBody = body.slice(sectionsStart + "# Sections".length);
  const headers = [...sectionBody.matchAll(/^## (S\d+)\s+·\s*(.*)$/gm)];
  const sections: NoteSection[] = [];
  for (let index = 0; index < headers.length; index += 1) {
    const header = headers[index]!;
    const start = (header.index ?? 0) + header[0].length;
    const end =
      index + 1 < headers.length
        ? (headers[index + 1]!.index ?? sectionBody.length)
        : sectionBody.length;
    const block = sectionBody.slice(start, end);
    const span = block.match(/^- \*\*Span:\*\* chars (\d+)[–-](\d+)/m);
    const summaryText = readField(block, "Summary");
    sections.push({
      id: header[1]!,
      startChar: Number(span?.[1] ?? 0),
      endChar: Number(span?.[2] ?? 0),
      summary: summaryText === "(none)" ? "" : summaryText,
      topics: splitList(readField(block, "Topics")),
      entities: splitList(readField(block, "Entities")),
      decisions: parseEvidenceBlock(block, "Decisions"),
      questions: parseEvidenceBlock(block, "Questions"),
      reflections: parseReflectionBlock(block),
      keys: splitList(readField(block, "Keys")),
      aliases: splitList(readField(block, "Aliases")),
      transcript: parseSectionTranscript(block),
    });
  }
  return { summary, sections };
}

function stringOrNull(value: unknown): string | null {
  if (value === null || value === undefined) return null;
  if (value instanceof Date) return value.toISOString();
  return String(value);
}

function numberOrNull(value: unknown): number | null {
  if (value === null || value === undefined || value === "") return null;
  const number = Number(value);
  return Number.isFinite(number) ? number : null;
}

function stringList(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  const out: string[] = [];
  for (const item of value) {
    if (typeof item !== "string") continue;
    const trimmed = item.trim();
    if (trimmed && !out.includes(trimmed)) out.push(trimmed);
  }
  return out;
}

function dedupeValues(values: string[]): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  for (const value of values) {
    const text = value.trim();
    if (!text) continue;
    const key = text.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(text);
  }
  return out;
}

export function read(path: string): Entry {
  const text = readFileSync(path, "utf8");
  if (!text.startsWith("---\n")) {
    throw new Error(`${path}: missing frontmatter`);
  }
  const end = text.indexOf("\n---\n", 4);
  if (end < 0) throw new Error(`${path}: unclosed frontmatter`);
  const frontmatter = text.slice(4, end);
  const body = text.slice(end + 5);
  const parsed = parseYaml(frontmatter);
  if (
    typeof parsed !== "object" ||
    parsed === null ||
    Array.isArray(parsed)
  ) {
    throw new Error(`${path}: frontmatter is not a mapping`);
  }
  const meta = Object.fromEntries(Object.entries(parsed));
  const schema = numberOrNull(meta.schema) ?? 1;
  const base = {
    id: String(meta.id),
    device: String(meta.device ?? "unknown"),
    startedAt: stringOrNull(meta.started_at),
    endedAt: stringOrNull(meta.ended_at),
    durationS: numberOrNull(meta.duration_s),
    language: stringOrNull(meta.language),
    model: stringOrNull(meta.model),
    audio: stringOrNull(meta.audio),
    audioBytes: numberOrNull(meta.audio_bytes),
    status: String(meta.status ?? "transcribed"),
    createdAt: String(meta.created_at ?? ""),
  };

  if (schema < 3) {
    const [summary, transcript] = parseLegacySections(body);
    const title = stringOrNull(meta.title);
    return {
      ...base,
      summary,
      transcript,
      // Entries written before titles existed have no `title` key.
      title,
      gist: stringOrNull(meta.gist) ?? "",
      topics: stringList(meta.topics),
      entities: stringList(meta.entities),
      decisions: stringList(meta.decisions),
      questions: stringList(meta.questions),
      keys: stringList(meta.keys),
      schema,
      themes: title ? [title] : [],
      sections: [],
    };
  }

  const book = parseConversationBook(body);
  const sections = book.sections;
  const themes = stringList(meta.themes);
  const title = themes[0] ?? stringOrNull(meta.title) ?? null;
  const transcript = sections.map((section) => section.transcript).join("");
  const topics = dedupeValues(sections.flatMap((section) => section.topics));
  const entities = dedupeValues(sections.flatMap((section) => section.entities));
  const decisions = dedupeValues(
    sections.flatMap((section) => section.decisions.map((item) => item.text)),
  );
  const questions = dedupeValues(
    sections.flatMap((section) => section.questions.map((item) => item.text)),
  );
  const keys = dedupeValues(sections.flatMap((section) => section.keys));
  return {
    ...base,
    summary: book.summary,
    transcript,
    title,
    gist: stringOrNull(meta.gist) ?? "",
    topics: topics.length ? topics : stringList(meta.topics),
    entities: entities.length ? entities : stringList(meta.entities),
    decisions: decisions.length ? decisions : stringList(meta.decisions),
    questions: questions.length ? questions : stringList(meta.questions),
    keys: keys.length ? keys : stringList(meta.keys),
    schema,
    themes,
    sections,
  };
}

export function walk(root: string): Array<{ path: string; entry: Entry }> {
  const rows: Array<{ path: string; entry: Entry }> = [];
  for (const path of entryFiles(root)) {
    try {
      rows.push({ path, entry: read(path) });
    } catch (error) {
      log.error(`ignoring malformed knowledge-base file ${path}`, error);
    }
  }
  return rows;
}

export function entryRow(
  entry: Entry,
  path: string,
  includeText = false,
): EntryRow {
  const row: EntryRow = {
    id: entry.id,
    device: entry.device,
    started_at: entry.startedAt,
    ended_at: entry.endedAt,
    duration_s: entry.durationS,
    language: entry.language,
    model: entry.model,
    audio: entry.audio,
    audio_bytes: entry.audioBytes,
    status: entry.status,
    created_at: entry.createdAt,
    path,
    summary: entry.summary,
    title: entry.title,
    gist: entry.gist,
    topics: entry.topics,
    entities: entry.entities,
    decisions: entry.decisions,
    questions: entry.questions,
    keys: entry.keys,
    themes: entry.themes ?? [],
  };
  if (includeText) {
    row.transcript = entry.transcript;
    row.sections = (entry.sections ?? []).map(
      ({ transcript: _transcript, ...section }): EntrySectionRow => section,
    );
  }
  return row;
}

export function recent(root: string, limit = 20): EntryRow[] {
  return walk(root)
    .filter(({ entry }) => entry.startedAt !== null)
    .map(({ path, entry }) => entryRow(entry, path))
    .sort((a, b) => {
      const left = `${a.started_at ?? ""}\0${a.id}`;
      const right = `${b.started_at ?? ""}\0${b.id}`;
      return left < right ? 1 : left > right ? -1 : 0;
    })
    .slice(0, limit);
}

export function get(root: string, sessionId: string): EntryRow | null {
  const path = find(root, sessionId);
  if (!path) return null;
  return entryRow(read(path), path, true);
}

export function count(root: string): number {
  return walk(root).length;
}

export function audioBytes(path: string): number | null {
  try {
    return statSync(path).size;
  } catch {
    return null;
  }
}

export function writeRaw(path: string, text: string): void {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, text, "utf8");
}
