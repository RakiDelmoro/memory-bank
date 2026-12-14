/** Split a byte stream into lines. Used by child-process log readers. */
export async function readLines(
  stream: ReadableStream<Uint8Array>,
  onLine: (line: string) => void,
): Promise<void> {
  const reader = stream.getReader();
  const decoder = new TextDecoder();
  let text = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      text += decoder.decode(value, { stream: true });
      let newline = text.indexOf("\n");
      while (newline >= 0) {
        const line = text.slice(0, newline);
        text = text.slice(newline + 1);
        if (line.trim()) onLine(line);
        newline = text.indexOf("\n");
      }
    }
  } catch {
    // The stream closes when the process exits.
  }
  if (text.trim()) onLine(text);
}
