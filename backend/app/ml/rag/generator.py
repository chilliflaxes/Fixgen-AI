"""Layer 4e — the patch generation orchestrator.

Retrieve -> Augment -> Generate -> Parse -> Validate -> Score.

Two generation paths share everything except the middle step:
  * a configured LLM (groq / gemini / ollama) receives the assembled prompt;
  * the offline provider synthesises the patch from the retrieved fix's repair
    template. Both produce a unified diff that goes through the same parser,
    the same test-suite validation and the same confidence fusion.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

from app.config import settings
from app.ml.rag import templates as tpl_mod
from app.ml.rag.llm_client import get_provider
from app.ml.rag.patch_parser import DiffError, ParsedDiff, apply_diff, parse_diff
from app.ml.rag.prompt import SYSTEM_PROMPT, build_prompt
from app.ml.rag.validator import validate_patch

log = logging.getLogger(__name__)

WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")


def read_source(repo_path: Path, rel_path: str) -> str | None:
    target = Path(repo_path) / rel_path
    if not target.exists() or not target.is_file():
        return None
    return target.read_text(encoding="utf-8", errors="ignore")


def _target_function(source: str, frames: list[dict], rel_path: str, text: str) -> str | None:
    """Which function in the suspect file should be patched?"""
    import ast

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    names = [
        n.name
        for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith("__")
    ]
    if not names:
        return None

    fname = rel_path.split("/")[-1]
    for frame in frames or []:
        if frame.get("file") and frame["file"] != fname:
            continue
        candidate = frame.get("node_key", "").split(":")[-1].split("#")[-1].split(".")[-1]
        if candidate in names:
            return candidate
    words = {w.lower() for w in WORD_RE.findall(text or "")}
    for name in names:
        if name.lower() in words:
            return name
    return names[0]


def _offline_candidates(
    *, source: str, rel_path: str, frames: list[dict], exception: str | None,
    text: str, retrieved: list, n: int,
) -> list[dict]:
    """Template-based synthesis, seeded by the retrieved fixes."""
    function_name = _target_function(source, frames, rel_path, text)
    if not function_name:
        return []

    ordered: list[tpl_mod.RepairTemplate] = []
    for fix in retrieved:
        t = tpl_mod.TEMPLATES.get(fix.template or "")
        if t and t not in ordered:
            ordered.append(t)
    fallback = tpl_mod.pick_template(exception, text)
    if fallback not in ordered:
        ordered.append(fallback)

    out: list[dict] = []
    for template in ordered[:n]:
        applied = tpl_mod.apply_template(source, function_name, template)
        if not applied:
            continue
        new_source, arg = applied
        diff = tpl_mod.make_diff(rel_path, source, new_source)
        if not diff.strip():
            continue
        out.append(
            {
                "diff": diff,
                "new_source": new_source,
                "template": template.key,
                "model": "offline-template-engine",
                "rationale": (
                    f"{template.label} in `{function_name}()` (parameter `{arg}`). "
                    f"{template.rationale} This shape of change was retrieved from "
                    f"{len(retrieved)} similar historical fix(es) in this project."
                ),
            }
        )
    return out


def _llm_candidates(
    *, provider, source: str, rel_path: str, title: str, description: str,
    stack_trace: str | None, exception: str | None, retrieved: list, n: int,
) -> list[dict]:
    user_prompt = build_prompt(
        title=title, description=description, stack_trace=stack_trace, exception=exception,
        suspect_path=rel_path, suspect_source=source, retrieved=retrieved,
    )
    responses = provider.generate(SYSTEM_PROMPT, user_prompt, settings.llm_temperature, n)

    out: list[dict] = []
    for resp in responses:
        if not resp.ok or not resp.text.strip():
            continue
        if "INSUFFICIENT EVIDENCE" in resp.text.upper():
            continue
        try:
            parsed: ParsedDiff = parse_diff(resp.text)
            new_source = apply_diff(source, parsed)
        except DiffError as exc:
            log.info("discarding malformed model output: %s", exc)
            continue
        rationale = _rationale_from(resp.text)
        out.append(
            {
                "diff": parsed.raw,
                "new_source": new_source,
                "template": (retrieved[0].template if retrieved else None),
                "model": resp.model,
                "rationale": rationale,
            }
        )
    return out


def _rationale_from(text: str) -> str:
    tail = re.split(r"```", text)[-1].strip()
    if len(tail) < 20:
        head = re.split(r"```", text)[0].strip()
        tail = head or "No rationale returned by the model."
    return tail[:1500]


def _self_consistency(candidates: list[dict]) -> dict[int, float]:
    """How many of the n samples proposed essentially the same change? Agreement
    across independent samples is a cheap, well-established confidence signal."""
    norm = [re.sub(r"\s+", "", c["diff"]) for c in candidates]
    scores = {}
    for i, a in enumerate(norm):
        same = sum(1 for b in norm if b == a)
        scores[i] = same / max(len(norm), 1)
    return scores


def generate_patches(
    *,
    repo_path: Path,
    suspect_files: list[str],
    frames: list[dict],
    title: str,
    description: str,
    stack_trace: str | None,
    exception: str | None,
    retrieved: list,
    prior_lookup=None,
    validate: bool | None = None,
) -> list[dict]:
    """Return ranked patch candidates with confidence and validation results."""
    validate = settings.enable_patch_validation if validate is None else validate
    provider = get_provider()
    n = max(1, settings.llm_samples)
    text = f"{title} {description}"

    candidates: list[dict] = []
    for rel_path in (suspect_files or [])[:2]:
        source = read_source(repo_path, rel_path)
        if source is None:
            continue
        if provider is not None:
            batch = _llm_candidates(
                provider=provider, source=source, rel_path=rel_path, title=title,
                description=description, stack_trace=stack_trace, exception=exception,
                retrieved=retrieved, n=n,
            )
            if not batch:  # provider unreachable or output unusable -> degrade, never fail
                log.info("LLM produced no usable patch for %s; using template engine", rel_path)
                batch = _offline_candidates(
                    source=source, rel_path=rel_path, frames=frames, exception=exception,
                    text=text, retrieved=retrieved, n=n,
                )
        else:
            batch = _offline_candidates(
                source=source, rel_path=rel_path, frames=frames, exception=exception,
                text=text, retrieved=retrieved, n=n,
            )
        for c in batch:
            c["file_path"] = rel_path
        candidates.extend(batch)
        if candidates:
            break  # the top-ranked suspect file produced something usable

    if not candidates:
        return []

    consistency = _self_consistency(candidates)
    retrieval_sim = retrieved[0].similarity if retrieved else 0.0

    for i, cand in enumerate(candidates):
        validation = {"compiles": None, "tests_passed": None, "output": "", "skipped": True}
        if validate:
            validation = validate_patch(
                repo_path, cand["file_path"], cand["new_source"], settings.validation_timeout
            )
        prior = 0.5
        if prior_lookup and cand.get("template"):
            prior = prior_lookup("patch_template", cand["template"])

        test_signal = 1.0 if validation.get("tests_passed") else (0.0 if validation.get("compiles") is False else 0.35)
        confidence = (
            0.35 * float(retrieval_sim)
            + 0.20 * float(consistency.get(i, 0.0))
            + 0.30 * test_signal
            + 0.15 * float(prior)
        )
        cand.update(
            compiles=validation.get("compiles"),
            tests_passed=validation.get("tests_passed"),
            test_output=validation.get("output", ""),
            confidence=round(min(max(confidence, 0.0), 1.0), 4),
            confidence_breakdown={
                "retrieval_similarity": round(float(retrieval_sim), 4),
                "self_consistency": round(float(consistency.get(i, 0.0)), 4),
                "test_validation": round(test_signal, 4),
                "beta_prior": round(float(prior), 4),
                "weights": {"retrieval": 0.35, "consistency": 0.20, "tests": 0.30, "prior": 0.15},
            },
            retrieved_fix_ids=[f.id for f in retrieved],
        )

    candidates.sort(key=lambda c: -c["confidence"])
    for rank, cand in enumerate(candidates, start=1):
        cand["rank"] = rank
    return candidates[:3]
