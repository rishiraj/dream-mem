"""Conservative setting identity. A topic alone never licenses replacement."""

import re
from dataclasses import dataclass

from .providers.local import TOPICS, clean

VALUES = {
    **TOPICS,
    "language": r"python|ruby|rust|golang|go|typescript|javascript|java|kotlin|swift|scala|perl|bash|lua|elixir",
    "database": r"postgresql|postgres|mysql|mariadb|sqlite|mongodb|dynamodb",
    "editor": r"vscode|vs code|neovim|emacs|intellij|vim|zed|cursor",
    "style": r"concise|brief|short|verbose|detailed|long",
}
UPDATE = re.compile(
    r"\b(?:now|no longer|switched|changed|migrated|moved|replaced|instead|new default|from now on|adopted)\b",
    re.IGNORECASE,
)
UNCERTAIN = re.compile(
    r"\b(?:if|might|may|could|perhaps|possibly|maybe|consider(?:ing)?|experiment\w*|trial|proposal|proposed|temporar\w*|try|trying|unless|not|never|don't|do not|deprecated|no longer|previously|used to)\b|\?",
    re.IGNORECASE,
)
CONTEXT = re.compile(
    r"\b(for|in|on|within|at)\s+(?:the\s+)?(.+?)(?=\s+(?:we|i|they|now|use[sd]?|prefer\w*|switched|migrated|changed|from|instead|everywhere)\b|[,;.!?]|$)"
)
SUBJECT = re.compile(
    r"^(.*?)(?:\s+|^)(?:now\s+)?(?:use[sd]?|prefer\w*|switched|changed|moved|migrated|adopted|replaced|runs?|chose|is|are|standardized)\b"
)
SHARED = {
    "",
    "i",
    "my",
    "user",
    "the user",
    "we",
    "team",
    "our team",
    "my time zone",
    "my timezone",
    "timezone",
    "time zone",
    "default",
    "test runner",
    "the test runner",
}


@dataclass(frozen=True)
class Setting:
    entity: str
    topic: str
    purpose: str
    value: str

    @property
    def key(self):
        return (self.entity, self.topic, self.purpose)


def setting(text):
    body = clean(text).casefold().rstrip(".!")
    if (
        UNCERTAIN.search(body)
        or len(body) > 300
        or re.search(r"\b(?:and|or|but|except|also)\b|[;\n]", body)
    ):
        return None
    candidates = []
    for topic, pattern in VALUES.items():
        matches = list(re.finditer(r"\b(?:" + pattern + r")\b", body))
        if not matches:
            continue
        if len(matches) > 1:
            # Only explicit transitions have an unambiguous destination.
            matches = [m for m in matches if re.search(r"\b(?:to|with)\s*$", body[: m.start()])]
            if len(matches) != 1:
                return None
        candidates.append((topic, matches[0]))
    if len(candidates) != 1:
        return None
    topic, m = candidates[0]
    context = [
        v.strip()
        for _, v in CONTEXT.findall(body)
        if v.strip()
        not in ("now", "the test runner", "the package manager", "test runner", "package manager")
    ]
    subject = SUBJECT.search(body)
    if subject is None and not re.search(
        r"\b(?:timezone|time zone|runner|manager|editor|language|framework|default)\s*:", body
    ):
        return None
    entity = subject[1].strip(" ,:") if subject else body.partition(":")[0]
    entity = re.sub(r"^(?:the|our|my|this|always)\s+", "", entity)
    entity = re.sub(r"^(?:in|on|for)\s+(.+?),?\s+(?:i|we)$", r"\1", entity)
    if entity in SHARED:
        entity = ""
    if entity in ("always", "please", "i always", "we always", "test runner", "package manager"):
        entity = ""
    # Preserve meaningful trailing qualifiers even with an unfamiliar preposition.
    tail = body[m.end() :].strip(" ,:")
    if (
        tail
        and not context
        and tail
        not in (
            "everywhere",
            "as default",
            "as the default",
            "now",
            "for the test runner",
            "for the package manager",
            "for testing",
        )
    ):
        context.append(tail)
    value = {
        "postgresql": "postgres",
        "golang": "go",
        "brief": "concise",
        "short": "concise",
        "vs code": "vscode",
    }.get(m[0], m[0])
    return Setting(entity, topic, " / ".join(context), value)


def conflict(old, new):
    a, b = setting(old), setting(new)
    if not a or not b or a.key != b.key or a.value == b.value:
        return False
    return bool(UPDATE.search(new))
