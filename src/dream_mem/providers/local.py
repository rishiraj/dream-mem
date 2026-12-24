"""Offline ranking and conservative, inspectable extraction rules."""

import math
import re
from collections import Counter
from datetime import date
from functools import lru_cache
from hashlib import blake2s

import numpy as np

from ..models import now, tokens
from .base import EmbeddingProvider, LLMProvider

# Frozen reference corpus keeps document frequencies stable across incremental writes.
CORPUS = (
    "we use a test runner for testing the repository with pytest",
    "the developer prefers short reviews and small diffs",
    "architecture of the project uses a cache and a queue",
    "deploy the service after tests pass in continuous integration",
    "there is a meeting tomorrow and a flight in the evening",
    "the user works in this timezone and likes concise answers",
    "run the build and check the logs for errors",
    "the project uses the package manager for installing dependencies",
    "we need to fix a regression in the database",
    "the team decided to use a framework for the backend",
)
ALIASES = {
    w: k
    for k, values in {
        "test": "tests testing tester pytest unittest",
        "travel": "flight flights flying departure plane ticket",
        "concise": "short brief compact succinct",
        "prefer": "prefers preference preferences preferred likes",
        "db": "postgres postgresql sqlite database databases",
        "repo": "repository codebase project",
        "deploy": "deployment release shipping rollout",
        "tool": "tooling tools",
        "cache": "caching redis cached",
    }.items()
    for w in values.split()
}
STOP = {
    "a",
    "an",
    "the",
    "is",
    "to",
    "with",
    "by",
    "of",
    "and",
    "or",
    "my",
    "i",
    "in",
    "it",
    "what",
    "how",
    "on",
    "at",
    "for",
    "do",
    "does",
    "did",
    "are",
    "we",
    "this",
    "that",
}


def features(text):
    for w in re.findall(r"[^\W_]+", text.casefold()):
        if w in STOP:
            continue
        yield "w:" + w
        if w in ALIASES:
            yield "w:" + ALIASES[w]
        padded = "^" + w + "$"
        for i in range(len(w)):
            yield "c:" + padded[i : i + 3]


DF = Counter(x for d in CORPUS for x in set(features(d)))


@lru_cache(32768)
def feature_weight(term):
    h = int.from_bytes(blake2s(term.encode(), digest_size=4).digest(), "little")
    weight = 1 + math.log((len(CORPUS) + 1) / (DF[term] + 1))
    return h % 384, weight * (0.32 if term.startswith("c:") else 1) * (-1 if h >> 31 else 1)


NOISE = re.compile(
    r"(?i)^(?:hi|hey|thanks|okay|ok|hello|good morning)[!.\s]*$|"
    r"\b(?:CI(?: check)?(?: log)?|build|pytest|tests?|pipeline|job)\b.{0,48}\b(?:pass(?:ed|es)?|fail(?:ed|ure)?|green|successful|succeeded)\b|"
    r"\b\d+ (?:passed|failed|skipped)\b|Traceback \(most recent|^at \w+\.\w+\(|^\s*(?:DEBUG|INFO|WARN|ERROR)[:\s]|stack trace"
)
PERSON = re.compile(
    r"(?i)\b(prefer\w*|my |i (?:am|like|use|work|want|always|switched)|always (?:use|run)|i['’]m|user |timezone|time zone|communication style|please |short diffs|concise)\b"
)
FACT = re.compile(
    r"(?i)\b(always|never|must|use[sd]?|switched|migrated|decided|decision|architecture|requires?|depends|runs?|stores?|avoid|lesson|default|standardized|replaced|built|adopted|configured|supports?|remember|handles?|backed|chosen|chose|works?)\b"
)
EVENT = re.compile(
    r"(?i)\b(flight|meeting|appointment|deadline|tomorrow|today|tonight|expires?|upcoming|remind|scheduled|next week|call at)\b"
)
TOPICS = {
    "test runner": r"pytest|unittest|jest|vitest|mocha|nose2?",
    "package manager": r"npm|pnpm|yarn|bun|uv|poetry|pipenv|pip",
    "timezone": r"(?:utc|gmt)(?:[+-]\d+(?::\d+)?)?|ist|pst|est|cet|(?:asia|america|europe|australia|africa)/[\w_-]+",
    "framework": r"django|flask|fastapi|rails|next\.?js|svelte|react|vue",
}


def clean(text):
    return " ".join(text.strip().lstrip("-* ").split())


def fit(text, limit):
    if tokens(text) <= limit:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if tokens(text[:mid]) <= limit:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip()


class LocalDeterministicProvider(EmbeddingProvider, LLMProvider):
    signature = "tfidf-ngram-v1"

    def embed(self, texts):
        matrix = np.zeros((len(texts), 384), dtype="<f4")
        for row, text in zip(matrix, texts):
            for term, freq in Counter(features(text)).items():
                i, weight = feature_weight(term)
                row[i] += (1 + math.log(freq)) * weight
            row /= np.linalg.norm(row) or 1
        return matrix

    @staticmethod
    def noisy(text):
        if NOISE.search(text):
            # An appended CI status must not erase an independent decision.
            parts = re.split(r"(?<=[.!?;])\s+", text)
            return not any(
                not NOISE.search(p) and (PERSON.search(p) or FACT.search(p)) for p in parts
            )
        for word in text.split():
            if len(word) >= 64:
                probs = [n / len(word) for n in Counter(word).values()]
                if -sum(p * math.log2(p) for p in probs) > 4.25:
                    return True
        if EVENT.search(text):
            for d in re.findall(r"\b\d{4}-\d\d-\d\d\b", text):
                try:
                    if date.fromisoformat(d) < now().date():
                        return True
                except ValueError:
                    continue
        return False

    @staticmethod
    def topic(text):
        for key, pattern in TOPICS.items():
            found = re.findall(rf"(?i)\b({pattern})\b", text)
            if found:
                values = {v.lower() for v in found}
                if len(values) > 1:
                    change = re.search(
                        rf"(?i)\b(?:to|now use|instead use|use)\s+({pattern})\b", text
                    )
                    if not change:
                        return None
                    return key, change[1].lower()
                return key, found[-1].lower()

    def durability(self, text):
        if self.noisy(text):
            return 0.0
        if EVENT.search(text):
            return 0.18
        if PERSON.search(text) or FACT.search(text) or self.topic(text):
            return 0.97
        return 0.46

    def extract(self, text):
        items = []
        for part in re.split(r"\n+|(?<=[.!?;])\s+", text):
            line = clean(part)
            if (
                line
                and not line.endswith("?")
                and not self.noisy(line)
                and (self.durability(line) > 0.6 or EVENT.search(line))
            ):
                items.append(line)
        return list(dict.fromkeys(items))

    def summarize(self, texts, budget):
        if budget <= 0:
            return ""
        facts = list(dict.fromkeys(x for text in texts for x in self.extract(text)))
        snippets = [clean(t)[:230] for t in texts[::-1] if not self.noisy(t)]
        return fit("\n".join(dict.fromkeys(facts + snippets)) or "Routine activity.", budget)

    def steps(self, calls):
        steps = []
        for call in calls:
            fn = call.get("function", call)
            if not isinstance(fn, dict):
                raise TypeError("Tool function must be an object")
            tool = clean(str(fn.get("name", "tool")))[:60]
            args = fn.get("arguments", fn.get("args", {}))
            if isinstance(args, str):
                import json

                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            if not isinstance(args, dict):
                args = {}
            detail = next(
                (
                    str(args[k])
                    for k in ("path", "file", "command", "query", "target")
                    if k in args
                ),
                "",
            )
            detail = re.sub(
                r"(?i)(?:\S*(?:token|password|secret|api.key|authorization)\S*.*|sk-\S+|/home/[^/]+|/Users/[^/]+)",
                "<redacted>",
                clean(detail),
            )
            step = f"Run `{tool}`" + (f" on `{detail[:140]}`" if detail else "") + "."
            if not steps or step != steps[-1]:
                steps.append(step)
        return steps
