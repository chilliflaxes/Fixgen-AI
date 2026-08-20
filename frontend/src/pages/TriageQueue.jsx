import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, readError } from "../api/client";
import { Empty, ErrorNote, Loading, SeverityPill } from "../components/primitives";

const SEVERITIES = ["Blocker", "Critical", "Major", "Minor", "Trivial"];
const PAGE_SIZE = 25;

export default function TriageQueue() {
  const [page, setPage] = useState(0);
  const [filters, setFilters] = useState({ severity: "", component: "", q: "", hide_duplicates: true });
  const [data, setData] = useState(null);
  const [components, setComponents] = useState([]);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  const load = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const params = { limit: PAGE_SIZE, offset: page * PAGE_SIZE };
      if (filters.severity) params.severity = filters.severity;
      if (filters.component) params.component = filters.component;
      if (filters.q) params.q = filters.q;
      if (filters.hide_duplicates) params.hide_duplicates = true;
      const { data } = await api.queue(params);
      setData(data);
    } catch (err) {
      setError(readError(err, "Could not load the queue."));
    } finally {
      setLoading(false);
    }
  }, [page, filters]);

  useEffect(() => {
    load();
  }, [load]);

  useEffect(() => {
    api.stats().then(({ data }) => setComponents(Object.keys(data.component_breakdown || {}))).catch(() => {});
  }, []);

  const set = (key) => (e) => {
    setPage(0);
    setFilters({ ...filters, [key]: e.target.type === "checkbox" ? e.target.checked : e.target.value });
  };

  return (
    <div>
      <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold tracking-tight">Triage queue</h1>
          <p className="provenance mt-1">
            ordered by learned priority · lambdarank over severity, duplicate mass and history
          </p>
        </div>
        <Link to="/file" className="btn-primary">File a bug</Link>
      </div>

      <div className="panel mb-4 flex flex-wrap items-end gap-4 p-4">
        <div className="min-w-[12rem] flex-1">
          <label className="label" htmlFor="q">Search title</label>
          <input id="q" className="field" value={filters.q} onChange={set("q")} placeholder="crash, timeout, null…" />
        </div>
        <div>
          <label className="label" htmlFor="sev">Severity</label>
          <select id="sev" className="field" value={filters.severity} onChange={set("severity")}>
            <option value="">Any</option>
            {SEVERITIES.map((s) => <option key={s} value={s}>{s}</option>)}
          </select>
        </div>
        <div>
          <label className="label" htmlFor="comp">Component</label>
          <select id="comp" className="field" value={filters.component} onChange={set("component")}>
            <option value="">Any</option>
            {components.map((c) => <option key={c} value={c}>{c}</option>)}
          </select>
        </div>
        <label className="flex items-center gap-2 pb-2 text-sm">
          <input type="checkbox" checked={filters.hide_duplicates} onChange={set("hide_duplicates")} />
          Fold duplicates into their master
        </label>
      </div>

      {loading && <Loading label="Loading queue" />}
      {error && <ErrorNote message={error} onRetry={load} />}

      {!loading && !error && data && data.items.length === 0 && (
        <Empty
          title="Nothing in the queue"
          hint="Seed the sample corpus with scripts/seed_db.py, or file a bug to watch the pipeline run."
          action={<Link to="/file" className="btn-primary">File a bug</Link>}
        />
      )}

      {!loading && !error && data && data.items.length > 0 && (
        <>
          <div className="panel overflow-hidden">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-rule bg-paper-sunk">
                <tr className="provenance">
                  <th className="px-4 py-2 font-normal">priority</th>
                  <th className="px-4 py-2 font-normal">bug</th>
                  <th className="hidden px-4 py-2 font-normal sm:table-cell">severity</th>
                  <th className="hidden px-4 py-2 font-normal md:table-cell">component</th>
                  <th className="px-4 py-2 font-normal">patches</th>
                </tr>
              </thead>
              <tbody>
                {data.items.map((bug) => (
                  <tr key={bug.id} className="border-b border-rule last:border-0 hover:bg-paper-sunk/60">
                    <td className="px-4 py-3 font-mono text-xs text-ink-muted">
                      {(bug.priority_score ?? 0).toFixed(2)}
                    </td>
                    <td className="px-4 py-3">
                      <Link to={`/bugs/${bug.id}`} className="font-medium hover:underline">
                        {bug.title}
                      </Link>
                      <p className="provenance">
                        #{bug.id} · {bug.source_platform} · {new Date(bug.reported_at).toLocaleDateString()}
                        {bug.duplicate_of && (
                          <span className="text-signal">
                            {" "}· duplicate of #{bug.duplicate_of} ({(bug.duplicate_similarity * 100).toFixed(0)}%)
                          </span>
                        )}
                      </p>
                    </td>
                    <td className="hidden px-4 py-3 sm:table-cell">
                      <SeverityPill value={bug.pred_severity} confidence={bug.severity_conf} />
                    </td>
                    <td className="hidden px-4 py-3 font-mono text-xs md:table-cell">
                      {bug.pred_component || "—"}
                    </td>
                    <td className="px-4 py-3 font-mono text-xs">{bug.patch_count || "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="mt-4 flex items-center justify-between">
            <p className="provenance">
              {page * PAGE_SIZE + 1}–{Math.min((page + 1) * PAGE_SIZE, data.total)} of {data.total}
            </p>
            <div className="flex gap-2">
              <button className="btn-quiet" disabled={page === 0} onClick={() => setPage(page - 1)}>
                Previous
              </button>
              <button
                className="btn-quiet"
                disabled={(page + 1) * PAGE_SIZE >= data.total}
                onClick={() => setPage(page + 1)}
              >
                Next
              </button>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
