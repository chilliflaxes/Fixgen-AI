"""The five-minute demonstration, run from one command.

    python scripts/demo_walkthrough.py

It files a real bug, watches every layer act on it, generates a patch, runs the
sandbox test suite against that patch, and then submits reviewer feedback so the
learning loop visibly moves. Nothing here is pre-recorded — if a layer is broken
this script fails in front of the panel, which is the point of running it live.

Use --keep to leave the bug in the database so you can open it in the UI
afterwards; by default the demo bug is deleted so the script is repeatable.
"""
from __future__ import annotations

import argparse
import textwrap
import time

import _bootstrap  # noqa: F401
from sqlalchemy import select

from app.database import SessionLocal
from app.ml.registry import ML
from app.models import (
    BugReport,
    DuplicateLink,
    LocalizationResult,
    PatchCandidate,
    Project,
    TriageResult,
    User,
)
from app.schemas import FeedbackCreate
from app.services.feedback_service import record_feedback
from app.services.pipeline import run_pipeline

DEMO = {
    "title": "Nightly rollup dies computing the mean when the filter matches no rows",
    "description": (
        "Since Tuesday the end-of-month summary job aborts for tenants whose filter "
        "returns nothing. The whole report is lost, not just that tenant's section. "
        "This blocks the month-end close."
    ),
    "stack_trace": textwrap.dedent(
        """\
        Traceback (most recent call last):
          File "app/jobs/daily_report.py", line 118, in run
            summary = build_summary(rows)
          File "app/jobs/daily_report.py", line 74, in build_summary
            return mean(values)
          File "calcx/stats.py", line 14, in mean
            return total / len(values)
        ZeroDivisionError: division by zero"""
    ),
}


def rule(title: str) -> None:
    print(f"\n\033[1m{title}\033[0m\n" + "─" * 68)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true", help="leave the demo bug in the database")
    args = ap.parse_args()

    db = SessionLocal()
    try:
        project = db.execute(select(Project).order_by(Project.id)).scalars().first()
        if project is None:
            raise SystemExit("No project found. Run scripts/seed_db.py first.")

        rule("0 · what is actually running")
        for key, value in ML.status().items():
            print(f"  {key:22} {value}")

        rule("1 · a report arrives")
        print(f"  {DEMO['title']}")
        print(f"  deepest frame: calcx/stats.py:mean → ZeroDivisionError")

        bug = BugReport(
            project_id=project.id,
            title=DEMO["title"],
            description=DEMO["description"],
            stack_trace=DEMO["stack_trace"],
            reporter="demo@fixgen.ai",
            source_platform="dataset",
        )
        db.add(bug)
        db.commit()

        started = time.time()
        result = run_pipeline(db, bug, generate=True)
        elapsed = int((time.time() - started) * 1000)

        rule("2 · layer 1 — understand the report")
        layer1 = result["stages"]["layer1"]
        print(f"  exception extracted   {layer1['exception']}")
        print(f"  stack frames parsed   {layer1['frames']}")
        print(f"  severity              {result['severity']}")
        print(f"  component             {result['component']}")

        rule("3 · layer 2 — has anyone reported this already?")
        if result["duplicate_of"]:
            master = db.get(BugReport, result["duplicate_of"])
            print(f"  duplicate of #{master.id} at {result['duplicate_similarity']:.3f} cosine")
            print(f"  {master.title}")
            print("  → the reviewer never sees this as separate work")
        else:
            print("  nothing above the 0.68 threshold — this is treated as new")

        rule("4 · layer 3 — where should it sit in the queue?")
        print(f"  priority score        {result['priority_score']:.3f}")
        ahead = db.execute(
            select(TriageResult).where(TriageResult.priority_score > result["priority_score"])
        ).scalars().all()
        print(f"  bugs ranked above it  {len(ahead)}")

        rule("5 · layer 4 — which file is at fault?")
        locs = db.execute(
            select(LocalizationResult)
            .where(LocalizationResult.bug_id == bug.id)
            .order_by(LocalizationResult.rank)
        ).scalars().all()
        for loc in locs:
            seed = (loc.evidence or {}).get("seed", "")
            print(f"  {loc.rank}. {loc.file_path:24} {loc.score:.3f}  {loc.method}{'  ← ' + seed if seed else ''}")

        rule("6 · layer 5 — propose a fix, then prove it")
        patches = db.execute(
            select(PatchCandidate).where(PatchCandidate.bug_id == bug.id).order_by(PatchCandidate.rank)
        ).scalars().all()
        if not patches:
            print("  no candidate cleared the retrieval floor — the system declined to guess")
        for patch in patches:
            print(f"\n  candidate {patch.rank} · {patch.template or patch.llm_model}")
            print(f"  confidence {patch.confidence:.3f}")
            for line in (patch.diff or "").splitlines():
                if line.startswith(("---", "+++", "@@")):
                    marker = ""  # file headers are not additions or removals
                elif line.startswith("+"):
                    marker = "\033[32m"
                elif line.startswith("-"):
                    marker = "\033[31m"
                else:
                    marker = ""
                print(f"    {marker}{line}\033[0m" if marker else f"    {line}")
            verdict = (
                "tests PASS — this patch turns the failing test green"
                if patch.tests_passed
                else "tests FAIL — shown to the reviewer marked unvalidated"
            )
            print(f"  → {verdict}")

        rule("7 · the reviewer responds, and the system updates")
        if patches:
            target = patches[0]
            action = "accept" if target.tests_passed else "reject"
            reviewer = db.execute(select(User).order_by(User.id)).scalars().first()
            if reviewer is None:
                raise SystemExit("No user found. Run scripts/seed_db.py first.")
            out = record_feedback(
                db,
                reviewer,
                FeedbackCreate(
                    bug_id=bug.id, target_type="patch", target_id=target.id, action=action
                ),
            )
            print(f"  reviewer              {reviewer.email}")
            print(f"  reviewer action       {action}")
            print(f"  prior before          {out['prior_before']}")
            print(f"  prior after           {out['prior_after']}")
            print(f"  corpus size           {out['corpus_size']}")
            print(f"  {out['message']}")

        rule("summary")
        print(f"  end to end            {elapsed} ms")
        print(f"  bug id                #{bug.id}")
        print("  every number above was produced just now, on this machine, offline.")

        if not args.keep:
            db.query(PatchCandidate).filter(PatchCandidate.bug_id == bug.id).delete()
            db.query(LocalizationResult).filter(LocalizationResult.bug_id == bug.id).delete()
            db.query(DuplicateLink).filter(DuplicateLink.bug_id == bug.id).delete()
            db.query(TriageResult).filter(TriageResult.bug_id == bug.id).delete()
            db.delete(bug)
            db.commit()
            print("\n  (demo bug removed — pass --keep to open it in the UI instead)")
        else:
            print(f"\n  open http://localhost:5173/bugs/{bug.id}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
