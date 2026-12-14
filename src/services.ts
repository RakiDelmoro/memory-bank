import { config } from "./config.ts";

export interface ServiceSpec {
  name: string;
  cmd: string[];
  env?: Record<string, string>;
  health?: string;
}

/**
 * The worker owns both models and the OpenAI-compatible proxy. It must be up
 * before the web starts, so `dev` starts it separately and waits for health.
 */
export function workerService(): ServiceSpec {
  return {
    name: "worker",
    cmd: [process.execPath, "run", "src/cli.ts", "worker"],
    health: `http://${config.modelHost}:${config.modelPort}/health`,
  };
}

export function appServices(): ServiceSpec[] {
  const specs: ServiceSpec[] = [];
  if (process.env.REPARTEE_DEV_CAPTURE !== "0") {
    // Start it even when the device is absent: the receiver retries, so a
    // board attached later is captured without restarting `dev`.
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
