"""Generate the labelled bug corpus and the historical-fix corpus.

Why synthetic data? The Eclipse/Mozilla Bugzilla dump (Lamkanfi et al., MSR
2013) is the right corpus for the severity and duplicate numbers, but it is a
multi-gigabyte download that is not distributable inside a repository, and none
of its bugs correspond to the sandbox codebase — so it cannot exercise fault
localisation or patch validation end to end.

This generator produces a corpus that is:
  * labelled (severity, component, duplicate group, ground-truth fault file),
  * deliberately imbalanced, the way real severity data is,
  * lexically varied — duplicates are paraphrases that share few keywords, which
    is exactly the case TF-IDF misses and embeddings catch,
  * consistent with sandbox_project/, so Layers 3 and 4 can be scored.

To use the real dataset instead: export it to CSV with the same columns and run
    python scripts/seed_db.py --dataset /path/to/bugzilla.csv
Every number in the report should then be regenerated with run_evaluation.py.
"""
from __future__ import annotations

import argparse
import csv
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

SEVERITIES = ["Blocker", "Critical", "Major", "Minor", "Trivial"]
SEVERITY_WEIGHTS = [0.09, 0.18, 0.45, 0.20, 0.08]

# Phrases whose presence genuinely shifts severity — this is the signal the
# classifier learns. It is noisy on purpose (see NOISE below).
SEVERITY_CUES = {
    "Blocker": [
        "the entire nightly batch aborts", "production is down for all tenants",
        "no user can complete checkout", "the service fails to start at all",
        "data is being written incorrectly to the ledger",
    ],
    "Critical": [
        "roughly a third of requests fail", "the report job dies before finishing",
        "we had to roll back the release", "customers on the paid tier are affected",
        "it corrupts the cached totals",
    ],
    "Major": [
        "it happens on most large inputs", "the workaround is to retry manually",
        "affects the weekly export", "reproducible on the staging environment",
        "started after the 0.4 upgrade",
    ],
    "Minor": [
        "only occurs with an unusual configuration", "there is an easy workaround",
        "affects one internal dashboard", "happens rarely and recovers on its own",
        "noticed while testing an edge case",
    ],
    "Trivial": [
        "purely cosmetic", "the wording in the message is slightly off",
        "spacing looks inconsistent", "low priority, noting it for completeness",
        "not blocking anything",
    ],
}

COMPONENTS = {
    "Statistics": {
        "file": "calcx/stats.py",
        "function": "mean",
        "template": "empty_input_guard",
        "exception": "ZeroDivisionError",
        "symptoms": [
            "computing the average of an empty result set crashes",
            "the mean calculation blows up when the filter returns nothing",
            "aggregating zero rows raises a division error",
            "summary statistics fail for accounts with no transactions",
            "an empty series makes the statistics helper throw",
        ],
    },
    "Evaluator": {
        "file": "calcx/evaluator.py",
        "function": "divide",
        "template": "zero_division_guard",
        "exception": "ZeroDivisionError",
        "symptoms": [
            "dividing by a zero denominator aborts the whole expression",
            "expressions containing / 0 terminate evaluation",
            "a zero divisor in the formula kills the calculation",
            "the evaluator raises instead of returning a defined value for x/0",
            "ratio formulas crash when the base quantity is zero",
        ],
    },
    "Cache": {
        "file": "calcx/cache.py",
        "function": "get",
        "template": "missing_key_guard",
        "exception": "KeyError",
        "symptoms": [
            "a cache miss raises instead of returning the default",
            "looking up a key that was never stored throws",
            "the first request after a restart fails because the cache is cold",
            "reading an evicted entry raises a key error",
            "cache lookup does not honour the default argument",
        ],
    },
    "Formatter": {
        "file": "calcx/formatter.py",
        "function": "format_result",
        "template": "none_guard",
        "exception": "AttributeError",
        "symptoms": [
            "rendering a null value from upstream crashes the formatter",
            "a missing value produces a type error during display",
            "the formatter assumes the value is always a string",
            "None coming back from the service breaks the output layer",
            "empty responses cannot be rendered",
        ],
    },
    "Series": {
        "file": "calcx/series.py",
        "function": "nth_value",
        "template": "bounds_guard",
        "exception": "IndexError",
        "symptoms": [
            "reading past the end of the series raises an index error",
            "an off-by-one at the boundary crashes the exporter",
            "requesting an element beyond the length throws",
            "the sequence helper does not validate the index",
            "negative indices are silently accepted and then fail",
        ],
    },
}

# Symptoms that could plausibly come from any component. Around a third of
# reports use these, which is what makes component prediction a real task
# rather than a lookup table — and it mirrors reality, where most reports are
# written by users who do not know the internal module layout.
GENERIC_SYMPTOMS = [
    "the job fails partway through with an unhandled exception",
    "an internal error is returned instead of a result",
    "the request errors out for certain inputs",
    "processing stops with a stack trace in the logs",
    "the operation throws instead of returning an empty result",
    "unexpected exception during the nightly run",
    "the endpoint returns 500 for some payloads",
    "the calculation aborts on edge-case data",
]

# Each latent defect gets its own distinguishing circumstance, so two DIFFERENT
# defects in the same component are genuinely different bugs rather than the
# same sentence twice. Without this, "duplicate" would be meaningless.
CIRCUMSTANCES = [
    "when the upstream filter matches no rows",
    "for accounts created in the current billing period",
    "once the batch size goes above 5000",
    "on the tenant-scoped export path",
    "while replaying the archived event log",
    "if the optional column is absent from the payload",
    "during the end-of-month rollup",
    "when two jobs run concurrently on the same shard",
    "for records imported from the legacy system",
    "after a cache flush triggered by a deploy",
    "on the read replica only",
    "when the currency conversion step is skipped",
    "for the CSV export but not the JSON one",
    "if the request carries no locale header",
    "under the retry path after a timeout",
    "when the series contains a single element",
    "for schedules that cross a DST boundary",
    "on rows whose quantity field is null",
    "for tenants on the legacy pricing plan",
    "when the input arrives compressed",
    "only for the first request after startup",
    "when the audit flag is enabled",
    "for multi-currency baskets",
    "if the schedule window is shorter than an hour",
]

# Real call edges inside calcx. Used to build "deep" stack traces where the
# crash site is a callee of the faulty function — the case that IR-based
# localisation gets wrong and graph propagation gets right.
DOWNSTREAM = {
    "Evaluator": ("calcx/tokenizer.py", "is_number"),
    "Series": ("calcx/stats.py", "mean"),
}

CONTEXTS = [
    "Steps to reproduce: run the daily import, then open the summary view.",
    "Seen while running the integration suite on branch release/0.4.",
    "Reproduced locally on Python 3.11 and on the CI runner.",
    "Happens for one specific customer account but not the others.",
    "First noticed after we increased the batch size to 5000.",
    "Occurs both from the CLI and through the HTTP endpoint.",
    "Attaching the log excerpt below; the traceback is consistent every time.",
    "Cannot reproduce with a single record, only with a full batch.",
]

REPORTERS = [
    "a.singh", "h.kumar", "gangamma.m", "kv.vijayalakshmi", "qa-bot",
    "priya.n", "rahul.d", "external-user-882", "support-triage",
]


def stack_trace(comp_name: str, component: dict, rng: random.Random, deep: bool) -> str:
    """Build a Python traceback.

    `deep=True` produces the harder case: the exception surfaces inside a
    function that the faulty function CALLS, so the deepest frame names a file
    that is not where the defect lives. A human debugs this by reading the trace
    backwards; graph propagation does the same thing mechanically, and it is the
    case where IR/keyword localisation fails.
    """
    fn = component["function"]
    file = component["file"]
    frames = [
        ('app/jobs/daily_report.py', 118, "run", "summary = build_summary(rows)"),
        ('app/jobs/daily_report.py', 74, "build_summary", f"return {fn}(values)"),
        (file, rng.randint(8, 40), fn, "result = compute(values)"),
    ]
    if deep and comp_name in DOWNSTREAM:
        d_file, d_fn = DOWNSTREAM[comp_name]
        frames.append((d_file, rng.randint(6, 30), d_fn, "return convert(token)"))
    body = "".join(
        f'  File "{f}", line {ln}, in {name}\n    {code}\n' for f, ln, name, code in frames
    )
    return (
        "Traceback (most recent call last):\n"
        + body
        + f"{component['exception']}: {_message(component['exception'])}"
    )


def _message(exception: str) -> str:
    return {
        "ZeroDivisionError": "float division by zero",
        "KeyError": "'daily-total-2026-04-11'",
        "AttributeError": "'NoneType' object has no attribute 'strip'",
        "IndexError": "list index out of range",
    }.get(exception, "unexpected failure")


def paraphrase(symptom: str, rng: random.Random) -> str:
    """Produce a lexically different description of the same defect.

    This is the point of the whole exercise: a duplicate that shares wording is
    easy, a duplicate that shares meaning is what embeddings are for.
    """
    swaps = [
        ("crashes", "terminates with an exception"),
        ("raises", "throws an unhandled exception"),
        ("blows up", "fails hard"),
        ("throws", "aborts"),
        ("fails", "does not complete"),
        ("empty", "zero-length"),
        ("null", "absent"),
        ("cache miss", "lookup for an unknown key"),
        ("index error", "out-of-bounds access"),
    ]
    text = symptom
    for a, b in swaps:
        if a in text and rng.random() < 0.8:
            text = text.replace(a, b)
    prefix = rng.choice(
        ["We are seeing that ", "It looks like ", "Observed today: ",
         "Regression: ", "After the latest deploy, "]
    )
    return prefix + text


def latent_defects(n_defects: int, rng: random.Random) -> list[dict]:
    """Create the underlying distinct defects. Reports are drawn FROM these.

    This is the honest model of a bug corpus: a bounded number of real defects,
    each described repeatedly by different people in different words. Duplicate
    labels are then ground truth rather than a guess.
    """
    combos = [
        (name, symptom, circ)
        for name, spec in COMPONENTS.items()
        for symptom in spec["symptoms"]
        for circ in CIRCUMSTANCES
    ]
    rng.shuffle(combos)
    if n_defects > len(combos):
        raise ValueError(
            f"asked for {n_defects} distinct defects but only {len(combos)} unique "
            "(component, symptom, circumstance) combinations exist — add more phrases"
        )
    defects = []
    for d, (comp_name, symptom, circ) in enumerate(combos[:n_defects]):
        defects.append(
            {
                "defect_id": d,
                "component": comp_name,
                "spec": COMPONENTS[comp_name],
                "symptom": symptom,
                "circumstance": circ,
                "severity": rng.choices(SEVERITIES, weights=SEVERITY_WEIGHTS)[0],
            }
        )
    return defects


def generate_bugs(n: int, seed: int = 42, n_defects: int | None = None) -> list[dict]:
    """Target duplicate rate ~30-35%, matching what the literature reports for
    real trackers. That falls out of how many distinct defects exist relative to
    how many reports get filed, so it is set here rather than forced later."""
    rng = random.Random(seed)
    defects = latent_defects(n_defects or int(n * 0.72), rng)
    masters: dict[int, int] = {}
    rows: list[dict] = []
    start = datetime(2026, 1, 5, tzinfo=timezone.utc)
    unopened = list(range(len(defects)))
    rng.shuffle(unopened)

    for i in range(1, n + 1):
        # Open a new defect, or file another report about one already open.
        if unopened and (not masters or rng.random() < 0.68):
            defect = defects[unopened.pop()]
            is_duplicate = False
        else:
            defect = defects[rng.choice(list(masters))]
            is_duplicate = True

        comp_name, comp = defect["component"], defect["spec"]
        duplicate_of = masters.get(defect["defect_id"]) if is_duplicate else None
        if not is_duplicate:
            masters[defect["defect_id"]] = i

        # A third of reports describe the defect in generic terms — the reporter
        # does not know which module is at fault. This is what makes component
        # prediction a real task instead of a lookup.
        generic = rng.random() < 0.30
        base = rng.choice(GENERIC_SYMPTOMS) if generic else defect["symptom"]
        phrase = f"{base} {defect['circumstance']}"

        title = (paraphrase(phrase, rng) if is_duplicate else phrase.capitalize())[:180]
        severity = defect["severity"]
        cue = rng.choice(SEVERITY_CUES[severity])
        # 12% label noise: real severity labels come from disagreeing humans.
        if rng.random() < 0.12:
            cue = rng.choice(SEVERITY_CUES[rng.choice(SEVERITIES)])

        description = " ".join(
            [paraphrase(phrase, rng) + ".", cue.capitalize() + ".", rng.choice(CONTEXTS)]
        )
        has_trace = rng.random() < 0.72
        deep = rng.random() < 0.40  # only takes effect for components with a callee
        rows.append(
            {
                "id": i,
                "defect_id": defect["defect_id"],
                "title": title,
                "description": description,
                "stack_trace": stack_trace(comp_name, comp, rng, deep) if has_trace else "",
                "severity": severity,
                # 8% component label noise: two triagers routinely file the same
                # defect under different components.
                "component": (
                    rng.choice([c for c in COMPONENTS if c != comp_name])
                    if rng.random() < 0.08
                    else comp_name
                ),
                "duplicate_of": duplicate_of or "",
                "fault_file": comp["file"],
                "template": comp["template"],
                "reported_at": (start + timedelta(hours=rng.randint(0, 3200))).isoformat(),
                "reporter": rng.choice(REPORTERS),
            }
        )
    return rows


def generate_fixes(n: int, seed: int = 7) -> list[dict]:
    """The RAG corpus: (bug description -> the diff that resolved it).

    The description side is what gets embedded, because a new bug arrives as a
    description, not as a diff.
    """
    rng = random.Random(seed)
    rows = []
    for i in range(1, n + 1):
        comp_name = rng.choice(list(COMPONENTS))
        comp = COMPONENTS[comp_name]
        symptom = rng.choice(comp["symptoms"])
        guard = {
            "empty_input_guard": ("+    if not values:", "+        return 0.0"),
            "zero_division_guard": ("+    if denominator == 0:", "+        return 0.0"),
            "missing_key_guard": ("+        if key not in self._store:", "+            return default"),
            "none_guard": ("+    if value is None:", '+        return ""'),
            "bounds_guard": ("+    if index < 0 or index >= len(items):", "+        return None"),
        }[comp["template"]]
        diff = (
            f"--- a/{comp['file']}\n+++ b/{comp['file']}\n"
            f"@@ -{rng.randint(5, 30)},3 +{rng.randint(5, 30)},5 @@\n"
            f" def {comp['function']}(...):\n"
            f"{guard[0]}\n{guard[1]}\n"
            f"     ...\n"
        )
        rows.append(
            {
                "id": i,
                "bug_description": f"{paraphrase(symptom, rng)}. Raised {comp['exception']} in {comp['function']}().",
                "root_cause": (
                    f"{comp['function']}() in {comp['file']} used its argument without "
                    f"validating the degenerate case, so {comp['exception']} escaped to the caller."
                ),
                "file_path": comp["file"],
                "code_before": f"def {comp['function']}(...):\n    ...",
                "code_after": f"def {comp['function']}(...):\n{guard[0][1:]}\n{guard[1][1:]}\n    ...",
                "diff": diff,
                "component": comp_name,
                "template": comp["template"],
                "language": "python",
                "source": "dataset",
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate the FixGen AI sample corpora")
    ap.add_argument("--bugs", type=int, default=700)
    ap.add_argument("--fixes", type=int, default=160)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    bugs = generate_bugs(args.bugs, args.seed)
    fixes = generate_fixes(args.fixes, args.seed // 6 + 1)
    write_csv(DATA / "bug_reports.csv", bugs)
    write_csv(DATA / "historical_fixes.csv", fixes)

    dup = sum(1 for b in bugs if b["duplicate_of"])
    print(f"wrote {len(bugs)} bug reports  -> {DATA / 'bug_reports.csv'}")
    print(f"       {dup} of them are duplicates ({dup / len(bugs):.0%})")
    print(f"wrote {len(fixes)} historical fixes -> {DATA / 'historical_fixes.csv'}")


if __name__ == "__main__":
    main()
