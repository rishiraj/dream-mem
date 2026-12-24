// Pinned to the published 2026.12.20 HookRunner build. No gateway or chat transport.
import { pathToFileURL } from "node:url";
import { join } from "node:path";
import assert from "node:assert/strict";
const [dist, entry] = process.argv.slice(2);
const { t: createHookRunner } = await import(
  pathToFileURL(join(dist, "hooks-D0igLe1v.mjs"))
);
const { default: plugin } = await import(pathToFileURL(entry));
const typedHooks = [];
plugin.register({
  registerMemoryCapability: (c) => assert.ok(c.promptBuilder),
  on: (hookName, handler) =>
    typedHooks.push({ pluginId: "dream-mem", hookName, handler }),
});
const runner = createHookRunner(
  { typedHooks, plugins: [] },
  { catchErrors: false },
);
const ctx = {
  turnTainted: false,
  sessionId: "one",
  agentId: "main",
  memoryAudience: { kind: "owner-private", agentId: "main" },
};
const messages = [
  { role: "user", content: "I prefer sapphire for OpenClaw." },
  { role: "assistant", content: "noted" },
];
await runner.runBeforeCompaction(
  { messageCount: messages.length, messages },
  ctx,
);
await runner.runAgentEnd({ messages, success: true }, ctx);
const lookup = (extra) =>
  runner.runBeforePromptBuild(
    { prompt: "What is my OpenClaw color?", messages: [] },
    { ...ctx, sessionId: "two", ...extra },
  );
assert.match((await lookup({})).prependContext, /sapphire/);
for (const change of [
  { sandboxed: true },
  { turnTainted: true },
  { turnTainted: undefined },
  { memoryAudience: undefined },
  {
    memoryAudience: {
      kind: "conversation",
      agentId: "main",
      sessionId: "two",
      sessionKey: "group",
    },
  },
])
  assert.ok(!(await lookup(change))?.prependContext);
console.log(
  JSON.stringify({
    registered: typedHooks.map((h) => h.hookName),
    deniedContexts: 5,
    recall: true,
  }),
);
