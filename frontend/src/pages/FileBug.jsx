import { useState } from "react";
import { Link } from "react-router-dom";
import { api, readError } from "../api/client";
import { ErrorNote, SeverityPill } from "../components/primitives";

const EXAMPLE = {
  title: "Report job crashes computing the mean when the filter matches no rows",
  description:
    "The nightly summary fails for tenants whose filter returns an empty set. " +
    "Blocks the month-end close.",
  stack_trace: `Traceback (most recent call last):
  File "app/jobs/daily_report.py", line 118, in run
    summary = build_summary(rows)
  File "app/jobs/daily_report.py", line 74, in build_summary
    return mean(values)
  File "calcx/stats.py", line 14, in mean
    return total / len(values)
ZeroDivisionError: division by zero`,
};

export default function FileBug() {
  const [form, setForm] = useState({ title: "", description: "", stack_trace: "" });
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const set = (key) => (e) => setForm({ ...form, [key]: e.target.value });

  async function submit() {
    setBusy(true);
    setError("");
    setResult(null);
    try {
      const { data } = await api.fileBug({ ...form, project_id: 1, source_platform: "dataset" });
      setResult(data);
    } catch (err) {
      setError(readError(err, "The report could not be filed."));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="grid gap-6 lg:grid-cols-2">
      <div>
        <h1 className="text-xl font-bold tracking-tight">File a bug</h1>
        <p className="provenance mt-1">the full pipeline runs on submit · usually 1–3 seconds</p>

        <div className="panel mt-4 space-y-4 p-5">
          <div>
            <label className="label" htmlFor="title">Title</label>
            <input id="title" className="field" value={form.title} onChange={set("title")} />
          </div>
          <div>
            <label className="label" htmlFor="description">What happened</label>
            <textarea
              id="description"
              rows={4}
              className="field"
              value={form.description}
              onChange={set("description")}
            />
          </div>
          <div>
            <label className="label" htmlFor="trace">Stack trace</label>
            <textarea
              id="trace"
              rows={9}
              className="field font-mono text-xs"
              value={form.stack_trace}
              onChange={set("stack_trace")}
              placeholder="Paste the traceback if you have one — it is what localisation reads."
            />
          </div>

          {error && <ErrorNote message={error} />}

          <div className="flex gap-2">
            <button className="btn-primary" onClick={submit} disabled={busy || form.title.length < 3}>
              {busy ? "Running the pipeline…" : "File and triage"}
            </button>
            <button className="btn-quiet" onClick={() => setForm(EXAMPLE)}>
              Use the demo report
            </button>
          </div>
        </div>
      </div>

      <div>
        <h2 className="text-xl font-bold tracking-tight">Pipeline result</h2>
        <p className="provenance mt-1">stage by stage, with what each one decided</p>

        {!result && !busy && (
          <div className="panel mt-4 px-5 py-12 text-center text-sm text-ink-muted">
            File a report and the five stages appear here.
          </div>
        )}

        {busy && (
          <div className="panel mt-4 space-y-3 p-5">
            {["classifying", "matching duplicates", "ranking", "localising", "generating and testing a patch"].map(
              (stage, i) => (
                <div key={stage} className="flex items-center gap-3">
                  <span
                    className="h-2 w-2 animate-pulse rounded-full bg-signal"
                    style={{ animationDelay: `${i * 120}ms` }}
                  />
                  <span className="text-sm text-ink-muted">{stage}…</span>
                </div>
              )
            )}
          </div>
        )}

        {result && (
          <div className="panel mt-4 space-y-4 p-5">
            <div className="flex flex-wrap items-center gap-3">
              <SeverityPill value={result.severity} />
              <span className="font-mono text-xs">{result.component}</span>
              <span className="provenance ml-auto">{result.elapsed_ms} ms end to end</span>
            </div>

            <div>
              <p className="label">Priority</p>
              <p className="font-mono text-sm">{result.priority_score.toFixed(3)}</p>
            </div>

            <div>
              <p className="label">Duplicate</p>
              <p className="text-sm">
                {result.duplicate_of
                  ? `Looks like #${result.duplicate_of} (${(result.duplicate_similarity * 100).toFixed(0)}% similar)`
                  : "No earlier report matched above the threshold."}
              </p>
            </div>

            <div>
              <p className="label">Suspect files</p>
              {result.suspect_files.length ? (
                <ol className="mt-1 space-y-0.5 font-mono text-xs">
                  {result.suspect_files.map((f, i) => (
                    <li key={f}>
                      <span className="text-ink-muted">{i + 1}.</span> {f}
                    </li>
                  ))}
                </ol>
              ) : (
                <p className="text-sm text-ink-muted">No trace and no keyword match — nothing to point at.</p>
              )}
            </div>

            <div>
              <p className="label">Patches</p>
              <p className="text-sm">
                {result.patch_ids.length
                  ? `${result.patch_ids.length} candidate(s) generated and run against the tests.`
                  : "No candidate met the retrieval floor."}
              </p>
            </div>

            <Link to={`/bugs/${result.bug_id}`} className="btn-primary">
              Open bug #{result.bug_id}
            </Link>
          </div>
        )}
      </div>
    </div>
  );
}
