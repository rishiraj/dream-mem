export default function dreamMem(pi) {
  function current(ctx) {
    return ctx.sessionManager.getSessionId();
  }
  function snapshot(ctx, entries) {
    return (entries ?? ctx.sessionManager.getBranch())
      .filter((e) => e.type === "message")
      .map((e) => ({ ...e.message, id: e.id, parent: e.parentId }));
  }
  pi.on("before_agent_start", async (e, ctx) => {
    if (!e.prompt) return;
    const { context } = await send({
      action: "recall",
      session: current(ctx),
      query: e.prompt,
    });
    if (context) return { systemPrompt: e.systemPrompt + "\n\n" + context };
  });
  pi.on("session_before_compact", async (e, ctx) => {
    try {
      await send({
        action: "checkpoint",
        session: current(ctx),
        messages: snapshot(ctx, e.branchEntries),
      });
    } catch (error) {
      ctx.ui?.notify(error.message, "error");
      return { cancel: true };
    }
  });
  pi.on("agent_end", async (e, ctx) => {
    const branch = snapshot(ctx);
    const messages = branch.length ? branch : e.messages;
    const last = messages.filter((m) => m.role === "assistant").at(-1);
    await send({
      action: "finish",
      session: current(ctx),
      messages,
      success: !!last && !["error", "aborted"].includes(last.stopReason),
    });
  });
  pi.on("session_shutdown", async (_e, ctx) => {
    await pending.get(current(ctx));
  });
}
