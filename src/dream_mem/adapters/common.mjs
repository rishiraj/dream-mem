// dream-mem managed adapter. The executable and scope are set at installation.
import { spawn } from "node:child_process";
const config = __DREAM_CONFIG__;
const pending = new Map();
function request(event) {
  return new Promise((resolve, reject) => {
    const child = spawn(config.command[0], config.command.slice(1), {
      stdio: ["pipe", "pipe", "pipe"],
      windowsHide: true,
    });
    let out = "";
    const timeout = setTimeout(() => child.kill(), 60000);
    child.stdout.setEncoding("utf8");
    child.stdout.on("data", (part) => {
      out += part;
      if (out.length > 256000) child.kill();
    });
    child.stderr.resume();
    child.stdin.on("error", () => {});
    child.once("error", reject);
    child.once("close", (code) => {
      clearTimeout(timeout);
      try {
        if (code !== 0)
          throw Error("dream-mem worker failed, check the installation");
        const result = JSON.parse(out);
        if (result.error) throw Error("dream-mem " + result.error);
        resolve(result);
      } catch (error) {
        reject(error);
      }
    });
    child.stdin.end(JSON.stringify(event) + "\n");
  });
}
function send(event) {
  const id = event.session;
  if (!id) throw Error("Missing host session identifier");
  const run = (pending.get(id) ?? Promise.resolve())
    .catch(() => {})
    .then(() => request(event));
  pending.set(id, run);
  const clear = () => {
    if (pending.get(id) === run) pending.delete(id);
  };
  run.then(clear, clear);
  return run;
}
function textOf(parts) {
  return (parts || [])
    .filter((p) => p.type === "text" && !p.synthetic && !p.ignored)
    .map((p) => p.text)
    .join("\n");
}
