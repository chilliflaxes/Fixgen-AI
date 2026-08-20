import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, readError } from "../api/client";
import { ErrorNote, Loading } from "../components/primitives";

function Stat({ label, value, hint }) {
  return (
    <div className="panel p-4">
      <p className="label">{label}</p>
      <p className="font-mono text-2xl font-semibold">{value}</p>
      {hint && <p className="provenance mt-0.5">{hint}</p>}
    </div>
  );
}

export default function Metrics() {
  const [state, setState] = useState({ loading: true, error: "" });
  const [stats, setStats] = useState(null);
  const [priors, setPriors] = useState([]);
  const [calibration, setCalibration] = useState(null);
  const [evaluation, setEvaluation] = useState(null);
  const [system, setSystem] = useState(null);

  useEffect(() => {
    Promise.all([api.stats(), api.priors(), api.calibration(), api.evaluation(), api.system()])
      .then(([s, p, c, e, sys]) => {
        setStats(s.data);
        setPriors(p.data);
        setCalibration(c.data);
        setEvaluation(e.data);
        setSystem(sys.data);
        setState({ loading: false, error: "" });
      })
      .catch((err) => setState({ loading: false, error: readError(err, "Metrics unavailable.") }));
  }, []);

  if (state.loading) return <Loading label="Loading evidence" />;
  if (state.error) return <ErrorNote message={state.error} />;

  const severityData = Object.entries(stats.severity_breakdown || {}).map(([name, count]) => ({ name, count }));
  const priorData = priors.map((p) => ({
    name: `${p.scope_type}:${p.scope_key}`.slice(0, 22),
    accept_rate: Number((p.mean ?? 0).toFixed(3)),
    observations: p.observations,
  }));
  const calData = (calibration?.bins || []).map((b) => ({
    predicted: Number((b.predicted ?? b.mid ?? 0).toFixed(2)),
    observed: Number((b.observed ?? 0).toFixed(2)),
    n: b.n,
  }));

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-xl font-bold tracking-tight">Evidence</h1>
        <p className="provenance mt-1">
          every number here is read live from the database or from ml-artifacts/evaluation.json
        </p>
      </div>

      <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
        <Stat label="bugs" value={stats.bugs_total} hint={`${stats.bugs_triaged} triaged`} />
        <Stat label="duplicates folded" value={stats.duplicates_flagged} />
        <Stat
          label="patches"
          value={stats.patches_generated}
          hint={`${stats.patches_validated} pass their tests`}
        />
        <Stat label="reviews" value={stats.feedback_events} hint={`corpus ${stats.corpus_size}`} />
      </div>

      <section>
        <h2 className="mb-3 text-sm font-semibold">Measured performance</h2>
        {!evaluation || evaluation.error ? (
          <div className="panel p-5 text-sm text-ink-muted">
            No evaluation on disk yet. Run <code className="font-mono">python scripts/run_evaluation.py</code>.
          </div>
        ) : (
          <div className="panel overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-rule bg-paper-sunk">
                <tr className="provenance">
                  <th className="px-4 py-2 font-normal">task</th>
                  <th className="px-4 py-2 font-normal">control</th>
                  <th className="px-4 py-2 font-normal">baseline</th>
                  <th className="px-4 py-2 font-normal">fixgen</th>
                </tr>
              </thead>
              <tbody className="font-mono text-xs">
                <tr className="border-b border-rule">
                  <td className="px-4 py-2 font-sans">severity accuracy</td>
                  <td className="px-4 py-2">{evaluation.classification?.severity?.majority_baseline}</td>
                  <td className="px-4 py-2">{evaluation.classification?.severity?.tfidf_svm}</td>
                  <td className="px-4 py-2 font-semibold">{evaluation.classification?.severity?.fixgen}</td>
                </tr>
                <tr className="border-b border-rule">
                  <td className="px-4 py-2 font-sans">component accuracy</td>
                  <td className="px-4 py-2">{evaluation.classification?.component?.majority_baseline}</td>
                  <td className="px-4 py-2">{evaluation.classification?.component?.tfidf_svm}</td>
                  <td className="px-4 py-2 font-semibold">{evaluation.classification?.component?.fixgen}</td>
                </tr>
                <tr className="border-b border-rule">
                  <td className="px-4 py-2 font-sans">localisation top-1 (all)</td>
                  <td className="px-4 py-2">—</td>
                  <td className="px-4 py-2">{evaluation.localization?.ir_baseline?.top1}</td>
                  <td className="px-4 py-2 font-semibold">{evaluation.localization?.graph?.top1}</td>
                </tr>
                <tr className="border-b border-rule">
                  <td className="px-4 py-2 font-sans">
                    localisation top-1 (trace does not name the file)
                  </td>
                  <td className="px-4 py-2">—</td>
                  <td className="px-4 py-2">{evaluation.localization?.hard_subset?.ir_top1}</td>
                  <td className="px-4 py-2 font-semibold">
                    {evaluation.localization?.hard_subset?.graph_top1}
                  </td>
                </tr>
                <tr>
                  <td className="px-4 py-2 font-sans">priority ndcg@10</td>
                  <td className="px-4 py-2">—</td>
                  <td className="px-4 py-2">{evaluation.ranking?.severity_sort_ndcg10}</td>
                  <td className="px-4 py-2 font-semibold">{evaluation.ranking?.lambdarank_ndcg10}</td>
                </tr>
              </tbody>
            </table>
          </div>
        )}
      </section>

      <div className="grid gap-6 lg:grid-cols-2">
        <section>
          <h2 className="mb-3 text-sm font-semibold">Queue by severity</h2>
          <div className="panel p-4">
            <ResponsiveContainer width="100%" height={220}>
              <BarChart data={severityData}>
                <CartesianGrid stroke="#DBDFE4" vertical={false} />
                <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="count" fill="#C77A0A" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section>
          <h2 className="mb-3 text-sm font-semibold">What reviewers actually accept</h2>
          <div className="panel p-4">
            {priorData.length === 0 ? (
              <p className="py-16 text-center text-sm text-ink-muted">
                No reviews yet. Accept or reject a patch and the posterior appears here.
              </p>
            ) : (
              <ResponsiveContainer width="100%" height={220}>
                <BarChart data={priorData}>
                  <CartesianGrid stroke="#DBDFE4" vertical={false} />
                  <XAxis dataKey="name" tick={{ fontSize: 9 }} interval={0} angle={-20} textAnchor="end" height={50} />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Bar dataKey="accept_rate" fill="#1B7F5A" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            )}
            <p className="provenance mt-2">
              beta posterior mean per scope · a scope with few observations sits near the prior by design
            </p>
          </div>
        </section>
      </div>

      <section>
        <h2 className="mb-3 text-sm font-semibold">Is the confidence honest?</h2>
        <div className="panel p-4">
          {calData.length === 0 ? (
            <p className="py-10 text-center text-sm text-ink-muted">
              Not enough reviewed patches to draw a reliability curve yet.
            </p>
          ) : (
            <ResponsiveContainer width="100%" height={240}>
              <LineChart data={calData}>
                <CartesianGrid stroke="#DBDFE4" />
                <XAxis dataKey="predicted" domain={[0, 1]} type="number" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend />
                <Line type="monotone" dataKey="observed" stroke="#101828" strokeWidth={2} name="observed accept rate" />
                <Line type="monotone" dataKey="predicted" stroke="#C77A0A" strokeDasharray="4 4" name="perfect calibration" />
              </LineChart>
            </ResponsiveContainer>
          )}
          <p className="provenance mt-2">
            a point below the dashed line means the system was more confident than it deserved
          </p>
        </div>
      </section>

      <section>
        <h2 className="mb-3 text-sm font-semibold">What is actually running</h2>
        <div className="panel p-4">
          <dl className="grid gap-x-8 gap-y-1 font-mono text-2xs sm:grid-cols-2">
            {Object.entries(system || {}).map(([key, value]) => (
              <div key={key} className="flex justify-between border-b border-rule py-1">
                <dt className="text-ink-muted">{key.replace(/_/g, " ")}</dt>
                <dd className="truncate pl-4">{String(value)}</dd>
              </div>
            ))}
          </dl>
          <p className="provenance mt-3">
            the encoder and classifier fall back to lite backends when the optional ML extras are not installed —
            this panel says which one answered
          </p>
        </div>
      </section>
    </div>
  );
}
