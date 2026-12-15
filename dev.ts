import { config, ensureDirs } from "./src/config.ts";
import { readLines } from "./src/lines.ts";
import { ensureSerialNode } from "./src/receiver.ts";

const RESTART_MS = 2_000;

interface ServiceSpec {
  name: string;
  cmd: string[];
  env?: Record<string, string>;
  health?: string;
}

function workerService(): ServiceSpec {
  return {
    name: "worker",
    cmd: [process.execPath, "run", "src/cli.ts", "worker"],
    health: `http://${config.modelHost}:${config.modelPort}/health`,
  };
}

function appServices(): ServiceSpec[] {
  const specs: ServiceSpec[] = [];
  if (process.env.REPARTEE_DEV_CAPTURE !== "0") {
    specs.push({
      name: "receiver",
      cmd: [process.execPath, "run", "src/cli.ts", "receiver"],
    });
  }
  specs.push({
    name: "web",
    cmd: [process.execPath, "run", "src/cli.ts", "serve"],
  });
  return specs;
}

interface Child {
  spec: ServiceSpec;
  process: Bun.Subprocess;
  stopping: boolean;
}

const children = new Set<Child>();
let stopping = false;
let stopSerialWatch: (() => void) | null = null;

function startReceiverWhenReady(receiver: ServiceSpec): void {
  if (ensureSerialNode()) {
    start(receiver);
    return;
  }
  console.log(
    `[dev] waiting for ${config.serialDevice}; attach the board with usbipd ` +
      "(or run `bun run dev:no-capture` to start without the receiver)",
  );
  const timer = setInterval(() => {
    if (!ensureSerialNode()) return;
    clearInterval(timer);
    stopSerialWatch = null;
    start(receiver);
  }, 1_000);
  stopSerialWatch = () => clearInterval(timer);
}

function start(spec: ServiceSpec): void {
  const child: Child = {
    spec,
    stopping: false,
    process: Bun.spawn({
      cmd: spec.cmd,
      cwd: process.cwd(),
      env: { ...process.env, ...spec.env },
      stdout: "pipe",
      stderr: "pipe",
    }),
  };
  children.add(child);
  if (child.process.stdout instanceof ReadableStream) {
    void readLines(child.process.stdout, (line) =>
      console.log(`[${spec.name}] ${line}`),
    );
  }
  if (child.process.stderr instanceof ReadableStream) {
    void readLines(child.process.stderr, (line) =>
      console.log(`[${spec.name}] ${line}`),
    );
  }

  void child.process.exited.then((code) => {
    children.delete(child);
    if (stopping || child.stopping) return;
    console.error(
      `[dev] ${spec.name} exited (${code}); restarting in ${RESTART_MS / 1000}s`,
    );
    setTimeout(() => {
      if (!stopping && !child.stopping) start(spec);
    }, RESTART_MS);
  });
}

async function waitHealthy(spec: ServiceSpec, timeoutMs = 180_000): Promise<boolean> {
  if (!spec.health) return true;
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const response = await fetch(spec.health, {
        signal: AbortSignal.timeout(1_000),
      });
      if (response.ok) return true;
    } catch {
      // Keep waiting until the server binds.
    }
    await Bun.sleep(500);
  }
  return false;
}

async function shutdown(code = 0): Promise<void> {
  if (stopping) return;
  stopping = true;
  stopSerialWatch?.();
  stopSerialWatch = null;
  console.log("[dev] stopping services");
  for (const child of children) {
    child.stopping = true;
    child.process.kill("SIGTERM");
  }
  await Promise.all(
    [...children].map(async (child) => {
      await Promise.race([
        child.process.exited,
        // The worker stops llama-server and the ASR host on SIGTERM; give it
        // enough time to reap both before escalating.
        Bun.sleep(10_000).then(() => child.process.kill("SIGKILL")),
      ]);
    }),
  );
  process.exit(code);
}

process.once("SIGINT", () => void shutdown());
process.once("SIGTERM", () => void shutdown());

ensureDirs();

// The USB node lives in sysfs but not in the container's /dev. Create it here;
// keep checking while the board is absent so plug-in-later needs no restart.
// The receiver itself starts only once the device exists, so a missing board
// produces one notice instead of a warning every second.
// The worker is the single GPU owner and the OpenAI-compatible proxy. Start it
// first: the web decides at boot whether question answering is available.
const worker = workerService();
start(worker);
if (!(await waitHealthy(worker, 60_000))) {
  console.error("[dev] worker never became healthy; stopping");
  await shutdown(1);
}

const services = appServices();
const receiver = services.find((spec) => spec.name === "receiver");
for (const spec of services) {
  if (spec !== receiver) start(spec);
}
if (receiver) startReceiverWhenReady(receiver);

console.log("[dev] ready — Ctrl-C stops everything");
await new Promise<void>(() => {});
