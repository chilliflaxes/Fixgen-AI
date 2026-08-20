import { useCallback, useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api, readError } from "../api/client";
import {
  ConfidenceBar,
  DiffView,
  ErrorNote,
  Loading,
  Provenance,
  SeverityPill,
  TestVerdict,
} from "../components/primitives";

/** One review control. Accept / edit / reject is the entire feedback contract:
 *  three buttons, and each one updates a different part of the system. */
function Review({ bugId, targetType, targetId, current, onDone }) {
  const [editing, setEditing] = useState(false);
  const [value, setValue] = useState(current || "");
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);

  async function send(action, corrected) {
    setBusy(true);
    try {
      const { data } = await api.feedback({
        bug_id: bugId,
        target_type: targetType,
        target_id: targetId ?? null,
        action,
        corrected_value: corrected ?? null,
      });
      setNote(data.message);
      setEditing(false);
      onDone?.();
    } catch (err) {
      setNote(readError(err, "The feedback did not save."));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="mt-3">
      <div className="flex flex-wrap items-center gap-2">
        <button className="btn-accept" disabled={busy} onClick={() => send("accept")}>
          Accept
        </button>
        <button className="btn-quiet" disabled={busy} onClick={() => setEditing(!editing)}>
          Correct
        </button>
        <button className="btn-reject" disabled={busy} onClick={() => send("reject")}>
          Reject
        </button>
      </div>

      {editing && (
        <div className="mt-2 flex gap-2">
          <input
            className="field"
            value={value}
            onChange={(e) => setValue(e.target.value)}
            placeholder="The right answer"
          />
          <button className="btn-primary" disabled={busy || !value} onClick={() => send("edit", value)}>
            Save
          </button>
        </div>
      )}

      {note && <Provenance>{note}</Provenance>}
    </div>
  );
}

function Section({ title, hint, children }) {
  return (
    <section className="panel p-5">
      <h2 className="text-sm font-semibold">{title}</h2>
      {hint && <Provenance>{hint}</Provenance>}
      <div className="mt-3">{children}</div>
    </section>
  );
}

export default function BugDetail() {
  const { id } = useParams();
  const [bug, setBug] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [rerunning, setRerunning] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const { data } = await api.bug(id);
      setBug(data);
    } catch (err) {
      setError(readError(err, "That bug could not be loaded."));
    } finally {
      setLoading(false);
    }
  }, [id]);

  useEffect(() => {
    load();
  }, [load]);

  async function rerun() {
    setRerunning(true);
    try {
      await api.rerun(id);
      await load();
    } catch (err) {
      setError(readError(err, "The pipeline run failed."));
    } finally {
      setRerunning(false);
    }
  }

  if (loading) return <Loading label="Loading bug" />;
  if (error) return <ErrorNote message={error} onRetry={load} />;
  if (!bug) return null;

  const t = bug.triage;

  return (
    <div className="space-y-5">
      <div>
        <Link to="/queue" className="provenance hover:underline">← back to queue</Link>
        <h1 className="mt-2 text-xl font-bold tracking-tight">{bug.title}</h1>
        <p className="provenance mt-1">
          #{bug.id} · {bug.source_platform} · {bug.reporter || "unattributed"} ·{" "}
          {new Date(bug.reported_at).toLocaleString()} · {bug.status}
        </p>
      </div>

      <div className="grid gap-5 lg:grid-cols-3">
        <div className="space-y-5 lg:col-span-2">
          <Section title="Report">
            <p className="whitespace-pre-wrap text-sm">{bug.description}</p>
            {bug.stack_trace && (
              <pre className="mt-3 overflow-x-auto rounded-md bg-ink px-3 py-2 font-mono text-xs text-paper-sunk">
                {bug.stack_trace}
              </pre>
            )}
          </Section>

          <Section
            title="Suspect files"
            hint="personalised pagerank over the reversed call graph, seeded from the stack frames"
          >
            {bug.localization.length === 0 ? (
              <p className="text-sm text-ink-muted">
                Nothing to point at — no stack trace and no keyword hit in the graph.
              </p>
            ) : (
              <ol className="space-y-2">
                {bug.localization.map((loc) => (
                  <li key={loc.id} className="flex items-baseline gap-3 border-b border-rule pb-2 last:border-0">
                    <span className="font-mono text-xs text-ink-muted">{loc.rank}</span>
                    <div className="min-w-0 flex-1">
                      <p className="truncate font-mono text-sm">{loc.file_path}</p>
                      <p className="provenance">
                        {loc.method} · score {loc.score.toFixed(3)}
                        {loc.evidence?.seed && ` · seeded from ${loc.evidence.seed}`}
                      </p>
                    </div>
                  </li>
                ))}
              </ol>
            )}
            {bug.localization.length > 0 && (
              <Review bugId={bug.id} targetType="localization" targetId={bug.localization[0].id} onDone={load} />
            )}
          </Section>

          <Section
            title="Candidate patches"
            hint="each one was applied to a copy of the repo and the module's tests were run"
          >
            {bug.patches.length === 0 ? (
              <div>
                <p className="text-sm text-ink-muted">
                  No candidate cleared the retrieval floor. Nothing similar enough exists in the fix corpus yet.
                </p>
                <button className="btn-quiet mt-3" onClick={rerun} disabled={rerunning}>
                  {rerunning ? "Running…" : "Run the pipeline again"}
                </button>
              </div>
            ) : (
              <div className="space-y-6">
                {bug.patches.map((patch) => (
                  <article key={patch.id}>
                    <div className="flex flex-wrap items-center gap-3">
                      <span className="font-mono text-xs text-ink-muted">candidate {patch.rank}</span>
                      <TestVerdict compiles={patch.compiles} testsPassed={patch.tests_passed} />
                      <span className="provenance ml-auto">
                        {patch.template ? `template:${patch.template}` : `llm:${patch.llm_model}`}
                      </span>
                    </div>

                    {patch.rationale && <p className="mt-2 text-sm">{patch.rationale}</p>}

                    <div className="mt-3">
                      <DiffView diff={patch.diff} />
                    </div>

                    <div className="mt-3 max-w-sm">
                      <ConfidenceBar value={patch.confidence} breakdown={patch.confidence_breakdown} />
                    </div>

                    {patch.test_output && (
                      <details className="mt-3">
                        <summary className="provenance cursor-pointer">test output</summary>
                        <pre className="mt-2 overflow-x-auto rounded bg-paper-sunk px-3 py-2 font-mono text-2xs">
                          {patch.test_output}
                        </pre>
                      </details>
                    )}

                    <Review bugId={bug.id} targetType="patch" targetId={patch.id} onDone={load} />
                  </article>
                ))}
              </div>
            )}
          </Section>
        </div>

        <div className="space-y-5">
          <Section title="Severity" hint={t?.model_version ? `model ${t.model_version}` : "not yet triaged"}>
            <SeverityPill value={t?.pred_severity} confidence={t?.severity_conf} />
            {t?.human_severity && (
              <Provenance>corrected by a reviewer to {t.human_severity}</Provenance>
            )}
            {t && <Review bugId={bug.id} targetType="severity" current={t.pred_severity} onDone={load} />}
          </Section>

          <Section title="Component" hint="top-3 shown — routing is a suggestion, not a decision">
            <p className="font-mono text-sm">{t?.pred_component || "—"}</p>
            {t?.component_topk && (
              <ul className="mt-2 space-y-0.5 font-mono text-2xs text-ink-muted">
                {t.component_topk.map((entry) => {
                  const [name, prob] = Array.isArray(entry)
                    ? entry
                    : [entry.label, entry.score];
                  return (
                    <li key={name} className="flex justify-between">
                      <span>{name}</span>
                      <span>{(prob * 100).toFixed(0)}%</span>
                    </li>
                  );
                })}
              </ul>
            )}
            {t && <Review bugId={bug.id} targetType="component" current={t.pred_component} onDone={load} />}
          </Section>

          <Section title="Duplicates" hint={`cosine over report embeddings`}>
            {bug.duplicates.length === 0 ? (
              <p className="text-sm text-ink-muted">Nothing above the threshold.</p>
            ) : (
              <ul className="space-y-2">
                {bug.duplicates.map((dup) => (
                  <li key={dup.id}>
                    <Link to={`/bugs/${dup.master_bug_id}`} className="text-sm hover:underline">
                      #{dup.master_bug_id} — {dup.master_title}
                    </Link>
                    <p className="provenance">
                      {(dup.similarity * 100).toFixed(0)}% · {dup.method}
                      {dup.confirmed === true && " · confirmed"}
                      {dup.confirmed === false && " · rejected"}
                    </p>
                  </li>
                ))}
              </ul>
            )}
            {bug.duplicates.length > 0 && (
              <Review bugId={bug.id} targetType="duplicate" targetId={bug.duplicates[0].id} onDone={load} />
            )}
          </Section>

          {bug.true_fault_file && (
            <Section title="Ground truth" hint="present only for the seeded evaluation corpus">
              <dl className="space-y-1 font-mono text-2xs">
                <div className="flex justify-between"><dt>severity</dt><dd>{bug.true_severity}</dd></div>
                <div className="flex justify-between"><dt>component</dt><dd>{bug.true_component}</dd></div>
                <div className="flex justify-between"><dt>fault file</dt><dd>{bug.true_fault_file}</dd></div>
              </dl>
            </Section>
          )}
        </div>
      </div>
    </div>
  );
}
