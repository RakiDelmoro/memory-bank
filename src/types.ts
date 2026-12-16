export interface AudioChunk {
  startS: number;
  endS: number;
}

/** One word with the time the ASR model measured for it, in seconds. */
export interface WordTiming {
  startS: number;
  endS: number;
  text: string;
}

export interface Transcript {
  text: string;
  /**
   * BCP-47 code of the speech in this transcript. Older transcripts stored a
   * display label ("English"); new ones store the code the model detected.
   */
  language: string;
  durationS: number;
  chunks: AudioChunk[];
  /**
   * Absolute word timings. Empty for models without timestamps (Qwen3-ASR);
   * older Cohere transcripts carry them.
   */
  words: WordTiming[];
  /**
   * Spans the model could not transcribe even at the smallest retry size, so
   * `text` and `words` are missing them. Absent in transcripts stored before
   * the retry existed; those are complete.
   */
  gaps?: AudioChunk[];
  /**
   * Spans that were decoded but not in the required language. Their text is
   * deliberately absent from the archive. Absent in transcripts stored before
   * the English gate existed.
   */
  ignored?: AudioChunk[];
  model: string;
  elapsedS: number;
}

export interface NoteEvidence {
  id: string;
  text: string;
  quote: string;
  startChar: number | null;
  endChar: number | null;
}

export interface NoteQuote {
  quote: string;
  startChar: number | null;
  endChar: number | null;
}

export type ReflectionKind = "direct" | "consolidated" | "entity";

/** A grounded, self-contained question/answer pair used as a retrieval cue. */
export interface NoteReflection {
  id: string;
  kind: ReflectionKind;
  question: string;
  answer: string;
  evidence: NoteQuote[];
}

export interface NoteSection {
  id: string;
  startChar: number;
  endChar: number;
  summary: string;
  topics: string[];
  entities: string[];
  decisions: NoteEvidence[];
  questions: NoteEvidence[];
  reflections?: NoteReflection[];
  keys: string[];
  aliases: string[];
  transcript: string;
}

export interface Entry {
  id: string;
  device: string;
  startedAt: string | null;
  endedAt: string | null;
  durationS: number | null;
  language: string | null;
  model: string | null;
  audio: string | null;
  audioBytes: number | null;
  status: string;
  createdAt: string;
  summary: string;
  transcript: string;
  /** A few words naming the conversation, for the graph. Null until written. */
  title: string | null;
  /** One sentence that answers "what is this conversation?" */
  gist: string;
  /** Human-readable topics selected from the whole recording. */
  topics: string[];
  /** Concrete parts, materials, places, products, numbers, or names. */
  entities: string[];
  /** Decisions made in the conversation. */
  decisions: string[];
  /** Unresolved questions from the conversation. */
  questions: string[];
  /**
   * Search keys extracted from the transcript. They are the tree's lexical
   * anchors: a summary can drop a name, a key list should not.
   */
  keys: string[];
  /** Schema version of the source Markdown note. */
  schema?: number;
  /** Multi-topic display labels; title is the first theme. */
  themes?: string[];
  /** Complete Conversation Book sections (schema v3). */
  sections?: NoteSection[];
}

export interface EntrySectionRow {
  id: string;
  startChar: number;
  endChar: number;
  summary: string;
  topics: string[];
  entities: string[];
  decisions: NoteEvidence[];
  questions: NoteEvidence[];
  reflections?: NoteReflection[];
  keys: string[];
  aliases: string[];
}

export interface EntryRow {
  id: string;
  device: string;
  started_at: string | null;
  ended_at: string | null;
  duration_s: number | null;
  language: string | null;
  model: string | null;
  audio: string | null;
  audio_bytes: number | null;
  status: string;
  created_at: string;
  path: string;
  summary: string;
  title: string | null;
  gist: string;
  topics: string[];
  entities: string[];
  decisions: string[];
  questions: string[];
  transcript?: string;
  keys: string[];
  themes: string[];
  /** Section metadata for Conversation Book notes; transcript is sliced client-side. */
  sections?: EntrySectionRow[];
}

/** What `/api/ask` answers with. */
export interface AskResult {
  answer: string;
  /** Conversation ids the navigator read, best first. */
  sessions: string[];
  /** How the navigator reached each read conversation: the tree path, and its reason at every step. */
  routes: Array<{ id: string; path: string[]; reasons: string[] }>;
  /** Every node the navigator considered, so a miss is debuggable. */
  considered: string[];
  /** Leaves it opened and rejected, with its reason. */
  rejected: Array<{ id: string; reason: string }>;
  backtracks: number;
  /** True when no conversation answered the question. */
  exhausted: boolean;
  /** Whether the memories directly answer, only relate, or do not support the question. */
  verdict?: "direct" | "related" | "unrelated";
  /** The query interpretation used during retrieval. */
  interpretation?: string;
}

/** A conversation, or a search key and the conversations that mention it. */
export type NeuralNodeKind = "conversation" | "key";

export interface NeuralNode {
  /** `c:<session id>` for a conversation, `k:<normalised key>` for a key. */
  id: string;
  kind: NeuralNodeKind;
  label: string;
  /**
   * The conversations this node belongs to: a conversation's own id, or the
   * ids of every conversation that mentions a key. Plain session ids, no
   * `c:` prefix.
   */
  refs: string[];
  /** Name of the conversation's topic cluster; null when it is in none. */
  cluster: string | null;
  /** Conversations only: when the recording started, for the tooltip. */
  started_at: string | null;
  /** Conversations only: recording length in seconds. */
  duration_s: number | null;
  /** Normalised 0..1 position, assigned once on the server. */
  x: number;
  y: number;
}

export interface NeuralLink {
  source: string;
  target: string;
}

export interface TopicCluster {
  label: string;
  count: number;
}

export interface NeuralData {
  nodes: NeuralNode[];
  links: NeuralLink[];
  clusters: TopicCluster[];
}
