function fromOpenCode(rows) {
  return rows.flatMap(({ info, parts }) => {
    if (!info || !["assistant", "user"].includes(info.role)) return [];
    const completed = (parts || []).filter(
      (p) =>
        p.type === "tool" && ["completed", "error"].includes(p.state?.status),
    );
    const tool_calls = completed.map((p) => ({
      id: p.callID,
      name: p.tool,
      arguments: p.state.input,
      success: p.state.status === "completed",
    }));
    return [
      { id: info.id, role: info.role, content: textOf(parts), tool_calls },
      ...completed.map((p) => ({
        id: p.id,
        role: "tool",
        tool_call_id: p.callID,
        content: p.state.output || p.state.error || "",
        success: p.state.status === "completed",
      })),
    ];
  });
}
async function openCode({ client }) {
  const queries = new Map();
  async function checkpoint(session, action) {
    const response = await client.session.messages({ path: { id: session } });
    if (!Array.isArray(response.data))
      throw Error("dream-mem cannot read OpenCode session");
    const rows = response.data;
    const last = rows.filter((m) => m.info.role === "assistant").at(-1);
    await send({
      session,
      action,
      messages: fromOpenCode(rows),
      success: !!last && !last.info.error,
    });
  }
  return {
    "chat.message": async ({ sessionID }, out) => {
      queries.set(sessionID, textOf(out.parts));
    },
    "experimental.chat.system.transform": async ({ sessionID }, out) => {
      if (!sessionID) return;
      let query = queries.get(sessionID);
      if (!query) {
        const history = await client.session.messages({
          path: { id: sessionID },
        });
        query = textOf(
          history.data?.filter((m) => m.info.role === "user").at(-1)?.parts,
        );
      }
      if (!query) return;
      const { context } = await send({
        action: "recall",
        session: sessionID,
        query,
      });
      if (context) out.system.push(context);
    },
    "experimental.session.compacting": async ({ sessionID }) => {
      await checkpoint(sessionID, "checkpoint");
    },
    event: async ({ event }) => {
      if (event.type === "session.idle") {
        const id = event.properties.sessionID;
        await checkpoint(id, "finish");
        queries.delete(id);
      }
    },
    dispose: async () => {
      await Promise.allSettled([...pending.values()]);
      queries.clear();
    },
  };
}

// Use the stored v2 transcript instead of copying synthetic model request messages.
async function setup(ctx) {
  const hooks = [];
  async function checkpoint(sessionID, action) {
    const transcript = await ctx.session.context({ sessionID });
    const messages = transcript.flatMap((m) => {
      if (m.type === "user")
        return [{ id: m.id, role: "user", content: m.text }];
      if (m.type !== "assistant") return [];
      const tools = m.content.filter(
        (p) =>
          p.type === "tool" && ["completed", "error"].includes(p.state.status),
      );
      return [
        {
          id: m.id,
          role: "assistant",
          content: textOf(m.content),
          tool_calls: tools.map((p) => ({
            id: p.id,
            name: p.name,
            arguments: p.state.input,
            success: p.state.status === "completed",
          })),
        },
        ...tools.map((p) => ({
          role: "tool",
          id: m.id + "-" + p.id,
          tool_call_id: p.id,
          content: textOf(p.state.content) || p.state.error?.message || "",
          success: p.state.status === "completed",
        })),
      ];
    });
    const last = transcript.filter((m) => m.type === "assistant").at(-1);
    await send({
      action,
      session: sessionID,
      messages,
      success: !!last && !last.error && last.finish === "stop",
    });
  }
  hooks.push(
    await ctx.session.hook("context", async (e) => {
      const content = e.messages
        .filter((m) => m.role === "user")
        .at(-1)?.content;
      const query = typeof content === "string" ? content : textOf(content);
      if (!query) return;
      const { context } = await send({
        action: "recall",
        session: e.sessionID,
        query,
      });
      if (context) e.system.push({ type: "text", text: context });
    }),
  );
  hooks.push(
    await ctx.session.hook("compaction", (e) =>
      checkpoint(e.sessionID, "checkpoint"),
    ),
  );
  hooks.push(
    await ctx.session.hook("experimental.idle", (e) =>
      checkpoint(e.sessionID, "finish"),
    ),
  );
  return async () => {
    await Promise.all(hooks.map((h) => h.dispose()));
    await Promise.allSettled([...pending.values()]);
  };
}
export default { id: "dream-mem", server: openCode, setup };
