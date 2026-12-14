/**
 * Recreate the ttyACM node inside the container.
 *
 * usbipd attaches the board to Docker Desktop's VM, so the ttyACM device shows
 * up in this container's sysfs but not in /dev (a fresh tmpfs). The devcontainer
 * grants the major through --device-cgroup-rule, so `mknod` is enough.
 *
 * `dev` calls this at startup and keeps retrying while the board is absent.
 */

import { spawnSync } from "node:child_process";
import { chmodSync, existsSync, readFileSync } from "node:fs";
import { basename } from "node:path";

import { config } from "./config.ts";
import { logger } from "./log.ts";

const log = logger("serial");

let lastFailure = "";

function fail(message: string): false {
  if (message !== lastFailure) log.warn(message);
  lastFailure = message;
  return false;
}

/** True once the device node exists; creates it from sysfs when possible. */
export function ensureSerialNode(path = config.serialDevice): boolean {
  if (!path.startsWith("/dev/")) return existsSync(path);
  if (existsSync(path)) return true;

  const sysfs = `/sys/class/tty/${basename(path)}/dev`;
  let spec: string;
  try {
    spec = readFileSync(sysfs, "utf8").trim();
  } catch {
    return false;
  }

  const [major, minor] = spec.split(":");
  if (!major || !minor) return fail(`invalid ${sysfs}: ${JSON.stringify(spec)}`);

  const made = spawnSync("mknod", [path, "c", major, minor], {
    encoding: "utf8",
  });
  if (made.status !== 0 && !existsSync(path)) {
    const detail =
      made.stderr?.trim() || made.error?.message || `mknod exited ${made.status}`;
    return fail(`could not create ${path} (c ${spec}): ${detail}`);
  }

  try {
    chmodSync(path, 0o660);
  } catch (error) {
    log.warn(
      `could not chmod ${path}: ${error instanceof Error ? error.message : String(error)}`,
    );
  }
  // Ignore carrier detect; otherwise opening can block on a board that does
  // not assert DSR.
  spawnSync("stty", ["-F", path, "clocal"], { stdio: "ignore" });

  lastFailure = "";
  log.info(`${path} ready (c ${spec})`);
  return true;
}
