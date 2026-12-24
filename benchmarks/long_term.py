"""Controlled retrieval after a simulated 60-day absence, with and without promotion."""

import json
import os
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from dream_mem import DreamMem
from dream_mem.models import now

# One correct item per paraphrase, plus recent distractors on overlapping subjects.
DATA = [
    (
        "The car uses a battery from Mistral.",
        "Who makes the electric automobile's power source?",
        "The car parking lot now requires a pass.",
    ),
    (
        "The database uses an hourly backup on Birch.",
        "Where are the regular SQL snapshots kept?",
        "The backup team uses a daily standup.",
    ),
    (
        "The night shift requires approval from Daria.",
        "Who signs off on overnight work?",
        "The team uses an approval form for equipment.",
    ),
    (
        "Customer support uses a mailbox named Olive.",
        "Where should client complaints be emailed?",
        "The customer portal uses a blue theme.",
    ),
    (
        "The deploy pipeline requires a token from Juniper.",
        "Which credential is needed for shipping a new release?",
        "The pipeline diagram uses purple arrows.",
    ),
    (
        "The cafeteria uses a supplier named Alba.",
        "Who provides food for the staff canteen?",
        "The supplier directory uses alphabetical ordering.",
    ),
    (
        "The website uses a font named Fir.",
        "What typeface is shown on our homepage?",
        "The website uses a revised footer.",
    ),
    (
        "The warehouse uses a keypad code of 4381.",
        "How do I unlock the storage building?",
        "The warehouse orders use a QR code.",
    ),
    (
        "The mobile application uses a crash reporter called Flint.",
        "Where do phone app failures get reported?",
        "The application uses a new logo.",
    ),
    (
        "The finance department requires invoices by Friday.",
        "When are bills due for accounting?",
        "The finance report uses aggregate totals.",
    ),
    (
        "The office requires visitors to check in with Marta.",
        "Who greets guests at reception?",
        "The office uses standing desks.",
    ),
    (
        "The kitchen uses a filter called Moss for drinking water.",
        "Which purifier makes our tap supply safe to drink?",
        "The kitchen uses solar lights.",
    ),
    (
        "The mailing service uses a queue named Rubybell.",
        "Where are outgoing emails buffered?",
        "The service uses a new monitoring dashboard.",
    ),
    (
        "The wireless network uses a router called Koi.",
        "Which device serves our WiFi connection?",
        "The network uses two subnets.",
    ),
    (
        "The archive uses a retention period of 72 months.",
        "How long do we keep old records?",
        "The archive uses compression.",
    ),
    (
        "The patient portal requires authentication through Junco.",
        "Which login provider protects medical accounts?",
        "The portal uses pagination.",
    ),
    (
        "The payroll system uses a bank named Elm.",
        "Which institution pays salaries?",
        "The payroll integration uses UTF-8.",
    ),
    (
        "The travel desk uses Orbit for reservations.",
        "Who books business trips?",
        "The desk booking system uses a calendar.",
    ),
    (
        "The library uses a catalog called Maple.",
        "Where should I search for books?",
        "The library entrance requires a badge.",
    ),
    (
        "The printer requires cartridges from Raven.",
        "Who supplies our toner?",
        "The printer uses a static IP address.",
    ),
]


def run(encoder, promote):
    os.environ["DREAM_MEM_PROVIDER"] = encoder
    with TemporaryDirectory() as temp:
        c = DreamMem(temp)
        stamp = now()
        before = perf_counter()
        c.store().append_many([old for old, q, recent in DATA], timestamp=stamp)
        run = c.dream() if promote else None
        c.store().append_many(
            [recent for old, q, recent in DATA], timestamp=stamp + timedelta(days=60)
        )
        ready = perf_counter()
        rows = []
        for target, q, recent in DATA:
            start = perf_counter()
            hits = c.search(q, top_k=8, at=stamp + timedelta(days=60), record=False)
            took = perf_counter() - start
            rank = next((h.final_rank for h in hits if h.content == target), None)
            rows.append(
                {
                    "query": q,
                    "expected": target,
                    "rank": rank,
                    "first": hits[0].content if hits else None,
                    "ms": round(1000 * took, 2),
                }
            )
        return {
            "encoder": encoder,
            "promote": promote,
            "setup_ms": round(1000 * (ready - before), 2),
            "promotions": len(run.promoted_items) if run else 0,
            "recall_at_1": sum(x["rank"] == 1 for x in rows) / len(rows),
            "recall_at_3": sum(0 < (x["rank"] or 99) <= 3 for x in rows) / len(rows),
            "mrr_at_8": round(sum(1 / x["rank"] for x in rows if x["rank"]) / len(rows), 4),
            "p50_ms": round(float(np.percentile([x["ms"] for x in rows], 50)), 2),
            "p95_ms": round(float(np.percentile([x["ms"] for x in rows], 95)), 2),
            "questions": rows,
        }


if __name__ == "__main__":
    report = [run(enc, flag) for enc in ("local", "minilm") for flag in (False, True)]
    for record in report:
        print({k: v for k, v in record.items() if k != "questions"})
    (Path(__file__).parent / "results" / "long_term.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
