"""Drop-in Memory for illustrated_agents.TinyAgent and the ReAct/NativeTools variants."""

import json
import re
from uuid import uuid4

from ..bridge import Bridge


class DreamMemory:
    def __init__(self, workspace=".dream-mem", scope="main", session_id=None, *, mode="skills"):
        self.session_id = session_id or str(uuid4())
        self.bridge = Bridge(workspace, "tinyagent", scope, mode=mode)
        self.messages = []
        self.context = ""
        self.last_call = None

    def add(self, role, content, tool_call=None, **kwargs):
        row = {"role": role, "content": content or ""}
        if tool_call:
            row["tool_calls"] = [tool_call]
        if role == "user" and kwargs.get("image_data"):
            data = kwargs["image_data"]
            row["content"] = [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": data
                        if data.startswith(("http://", "https://"))
                        else "data:image/jpeg;base64," + data
                    },
                },
                {"type": "text", "text": content},
            ]
        self.messages.append(row)
        if role == "system" or self.bridge.mode == "native":
            return
        captured = {"role": role, "content": content or "", "id": uuid4().hex}
        if role == "user" and self.last_call and str(content).startswith("OBSERVATION:"):
            captured.update(
                role="tool",
                tool_call_id=self.last_call,
                success=not bool(
                    re.search(r"(?i)error|failed|not found|denied|exception", str(content))
                ),
            )
            self.last_call = None
        elif role == "tool":
            captured.update(
                tool_call_id=self.last_call,
                success=not bool(
                    re.search(r"(?i)error|failed|not found|denied|exception", str(content))
                ),
            )
            self.last_call = None
        elif role == "user":
            self.context = self.bridge.recall(content)
        if role == "assistant":
            if not tool_call:
                match = re.search(
                    r'(?:ACTION:\s*)?(\{\s*"(?:tool|kwargs)"\s*:.*\})', content or "", re.DOTALL
                )
                if match:
                    try:
                        tool_call = json.loads(match[1])
                    except ValueError:
                        tool_call = None
            if isinstance(tool_call, dict) and tool_call.get("tool") != "final_answer":
                self.last_call = tool_call.get("id") or uuid4().hex
                captured["tool_calls"] = [{**tool_call, "id": self.last_call}]
        final = role == "assistant" and not self.last_call
        self.bridge.handle(
            {
                "action": "finish" if final else "capture",
                "messages": [captured],
                "session": self.session_id,
                "success": final,
            }
        )
        if final:
            c = self.bridge.client
            if (
                sum(len(str(m["content"])) // 4 + 1 for m in self.messages)
                >= c.config.flush_threshold
            ):
                # Checkpoint has already indexed the assertions. Summarize only the model input.
                tail = []
                size = 0
                for message in reversed(self.messages):
                    if message["role"] == "system" or size >= c.config.keep_recent_tokens:
                        break
                    tail.append(message)
                    size += len(str(message["content"])) // 4 + 1
                older = self.messages[: len(self.messages) - len(tail)]
                summary = c.provider.summarize(
                    [str(m["content"]) for m in older if m["role"] != "system"],
                    min(2000, c.config.flush_threshold // 5),
                )
                self.messages = (
                    [m for m in older if m["role"] == "system"]
                    + [{"role": "assistant", "content": summary}]
                    + tail[::-1]
                )

    def get_messages(self):
        rows = [m.copy() for m in self.messages]
        if self.context:
            if rows and rows[0]["role"] == "system":
                rows[0]["content"] += "\n\n" + self.context
            else:
                rows.insert(0, {"role": "system", "content": self.context})
        return rows


def attach(agent, **kwargs):
    """Attach after TinyAgent builds the planner and tools system prompt."""
    memory = DreamMemory(**kwargs)
    for entry in agent.memory.get_messages():
        memory.add(
            entry["role"],
            entry.get("content", ""),
            tool_call=next(iter(entry.get("tool_calls", [])), None),
        )
    agent.memory = memory
    return agent
