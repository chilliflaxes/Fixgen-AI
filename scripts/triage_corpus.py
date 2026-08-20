"""Run the triage pipeline across the seeded corpus.

seed_db.py only loads reports. This is what turns them into a working queue:
classification, duplicate links, priority scores and suspect files for every
bug, plus generated-and-tested patches for the top of the queue.

    python scripts/triage_corpus.py                  # triage all, patch top 25
    python scripts/triage_corpus.py --patch-top 0    # triage only, no patches
    python scripts/triage_corpus.py --limit 100      # quick pass for a demo

Patch generation is limited on purpose: every candidate is applied to a copy of
the sandbox repo and pytest is actually run against it, which costs about a
second per bug. Triaging 700 reports and patching the 25 that matter is the
same trade-off a real team makes.
"""
from __future__ import annotations

import argparse
import time

import _bootstrap  # noqa: F401
from sqlalchemy import func, select

from app.database import SessionLocal
from app.models import BugReport, DuplicateLink, PatchCandidate, TriageResult
from app.services.pipeline import run_pipeline


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only process the first N reports")
    ap.add_argument("--patch-top", type=int, default=25, help="generate patches for the N highest-priority bugs")
    ap.add_argument("--redo", action="store_true", help="re-triage bugs that already have a result")
    args = ap.parse_args()

    db = SessionLocal()
    try:
        stmt = select(BugReport).order_by(BugReport.reported_at)
        if not args.redo:
            # seed_db creates an empty triage row per bug, so "already done" means
            # a row that actually carries a prediction, not merely a row that exists.
            done = select(TriageResult.bug_id).where(TriageResult.pred_severity.isnot(None))
            stmt = stmt.where(~BugReport.id.in_(done))
        if args.limit:
            stmt = stmt.limit(args.limit)
        bugs = db.execute(stmt).scalars().all()

        if not bugs:
            print("nothing to triage — every report already has a result (use --redo to force)")
            return

        # Pass 1: triage everything. Order matters — duplicate detection compares
        # each report against the ones already indexed, so replaying the corpus
        # in report order reproduces what the team would have seen live.
        print(f"triaging {len(bugs)} reports (patches off in this pass)")
        started = time.time()
        for i, bug in enumerate(bugs, 1):
            run_pipeline(db, bug, generate=False)
            if i % 100 == 0 or i == len(bugs):
                rate = i / max(time.time() - started, 0.001)
                print(f"  {i}/{len(bugs)}  ({rate:.0f} reports/sec)")

        # Pass 2: patches for the top of the queue only.
        if args.patch_top > 0:
            top = db.execute(
                select(BugReport)
                .join(TriageResult, TriageResult.bug_id == BugReport.id)
                .where(~BugReport.id.in_(select(DuplicateLink.bug_id)))
                .order_by(TriageResult.priority_score.desc())
                .limit(args.patch_top)
            ).scalars().all()
            print(f"\ngenerating and test-validating patches for the top {len(top)} bugs")
            for i, bug in enumerate(top, 1):
                result = run_pipeline(db, bug, generate=True)
                mark = "patched" if result["patch_ids"] else "no candidate"
                print(f"  [{i}/{len(top)}] #{bug.id} {bug.title[:46]:<46} {mark}")

        triaged = db.execute(
            select(func.count(TriageResult.bug_id)).where(TriageResult.pred_severity.isnot(None))
        ).scalar()
        dupes = db.execute(select(func.count(DuplicateLink.id))).scalar()
        patches = db.execute(select(func.count(PatchCandidate.id))).scalar()
        validated = db.execute(
            select(func.count(PatchCandidate.id)).where(PatchCandidate.tests_passed.is_(True))
        ).scalar()

        print(
            f"\ntriaged      : {triaged}"
            f"\nduplicates   : {dupes} links"
            f"\npatches      : {patches} generated, {validated} pass their tests"
            f"\n\nnext: uvicorn app.main:app --reload  (from backend/)"
        )
    finally:
        db.close()


if __name__ == "__main__":
    main()
