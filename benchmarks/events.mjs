// Replay host-shaped inputs through the actual generated extensions.
// No LLM, vector, search, checkpoint or dream outputs are supplied by this driver.
import { readFileSync } from "node:fs";
const {
  host,
  file,
  session,
  rows = [],
  queries = [],
  scope = "main",
  denied = false,
  compact = false,
} = JSON.parse(readFileSync(0, "utf8"));
const mod = (
  await import(
    "data:text/javascript;base64," + readFileSync(file).toString("base64")
  )
).default;
const hooks = {},
  on = (k, fn) => (hooks[k] = fn);
let contexts = [];
const messages = rows.map((m, i) => {
  const { tool_calls, ...rest } = m;
  if (tool_calls)
    return {
      ...rest,
      content: tool_calls.map((c) => ({ ...c, type: "toolCall" })),
    };
  if (m.role === "tool")
    return {
      role: "toolResult",
      content: [{ type: "text", text: m.content }],
      toolCallId: m.tool_call_id,
      isError: !m.success,
    };
  return { ...m, content: [{ type: "text", text: m.content }] };
});
if (host === "pi") {
  mod({ on });
  const entries = messages.map((message, i) => ({
    message,
    type: "message",
    id: "n" + i,
    parentId: i ? "n" + (i - 1) : null,
  }));
  const ctx = {
    sessionManager: { getSessionId: () => session, getBranch: () => entries },
  };
  if (
    compact &&
    (await hooks.session_before_compact({ branchEntries: entries }, ctx))
      ?.cancel
  )
    throw Error("compaction canceled");
  if (rows.length) await hooks.agent_end({ messages }, ctx);
  for (const prompt of queries)
    contexts.push(
      (
        await hooks.before_agent_start({ prompt, systemPrompt: "" }, ctx)
      )?.systemPrompt.trim() || "",
    );
  await hooks.session_shutdown({}, ctx);
} else if (host === "openclaw") {
  mod.register({ on, registerMemoryCapability: () => {} });
  const sessionKey = "agent:main:channel:demo";
  const ctx = {
    agentId: "main",
    sessionId: session,
    sessionKey,
    memoryAudience:
      scope === "main"
        ? { kind: "owner-private", agentId: "main" }
        : {
            kind: "conversation",
            agentId: "main",
            sessionKey,
            sessionId: session,
          },
  };
  if (denied) delete ctx.memoryAudience;
  if (compact)
    await hooks.before_compaction(
      { messages, messageCount: messages.length },
      ctx,
    );
  if (rows.length) await hooks.agent_end({ messages, success: true }, ctx);
  for (const prompt of queries)
    contexts.push(
      (await hooks.before_prompt_build({ prompt, messages: [] }, ctx))
        ?.prependContext || "",
    );
} else if (host === "opencode") {
  const data = rows.flatMap((m, i) => {
    if (m.role === "tool") return [];
    let parts = m.content ? [{ type: "text", text: m.content }] : [];
    for (const call of m.tool_calls || []) {
      const outcome = rows.find((r) => r.tool_call_id === call.id);
      parts.push({
        type: "tool",
        tool: call.name,
        callID: call.id,
        id: "part" + call.id,
        state: {
          status: outcome.success ? "completed" : "error",
          input: call.arguments,
          output: outcome.content,
        },
      });
    }
    return [{ info: { id: "n" + i, role: m.role }, parts }];
  });
  const h = await mod.server({
    client: { session: { messages: async () => ({ data }) } },
  });
  const args = { sessionID: session };
  if (compact) await h["experimental.session.compacting"](args, {});
  if (rows.length)
    await h.event({ event: { type: "session.idle", properties: args } });
  for (const prompt of queries) {
    const output = { system: [] };
    await h["chat.message"](args, { parts: [{ type: "text", text: prompt }] });
    await h["experimental.chat.system.transform"](args, output);
    contexts.push(output.system.join("\n"));
  }
  await h.dispose();
} else throw Error("unexpected host");
process.stdout.write(JSON.stringify(contexts));
