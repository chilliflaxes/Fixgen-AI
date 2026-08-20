/**
 * Shared display primitives.
 *
 * Provenance is the design thesis of this console: nothing the system asserts
 * appears without a mono strip naming the model, method or score behind it.
 * An unattributed machine judgement is exactly what engineers refuse to trust.
 */

const SEVERITY_STYLE = {
  Blocker: "bg-verdict-failSoft text-verdict-fail border-verdict-fail/30",
  Critical: "bg-signal-soft text-signal border-signal/30",
  Major: "bg-paper-sunk text-ink border-rule",
  Minor: "bg-paper-sunk text-ink-muted border-rule",
  Trivial: "bg-paper-sunk text-ink-muted border-rule",
};

export function SeverityPill({ value, confidence }) {
  if (!value) return <span className="provenance">unclassified</span>;
  return (
    <span
      className={`inline-flex items-center gap-2 rounded border px-2 py-0.5 text-xs font-semibold ${
        SEVERITY_STYLE[value] || SEVERITY_STYLE.Major
      }`}
    >
      {value}
      {confidence != null && (
        <span className="font-mono text-2xs font-normal opacity-70">
          {(confidence * 100).toFixed(0)}%
        </span>
      )}
    </span>
  );
}

export function Provenance({ children }) {
  return <p className="provenance mt-1.5">{children}</p>;
}

export function ConfidenceBar({ value, breakdown }) {
  const pct = Math.round((value || 0) * 100);
  const tone = pct >= 70 ? "bg-verdict-pass" : pct >= 45 ? "bg-signal" : "bg-verdict-fail";
  return (
    <div>
      <div className="flex items-baseline justify-between">
        <span className="provenance">confidence</span>
        <span className="font-mono text-sm font-medium">{pct}%</span>
      </div>
      <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-paper-sunk">
        <div className={`h-full ${tone}`} style={{ width: `${pct}%` }} />
      </div>
      {breakdown && (
        <dl className="mt-2 grid grid-cols-2 gap-x-4 gap-y-0.5 font-mono text-2xs text-ink-muted">
          {Object.entries(breakdown)
            .filter(([k]) => k !== "weights")
            .map(([k, v]) => (
              <div key={k} className="flex justify-between">
                <dt>{k.replace(/_/g, " ")}</dt>
                <dd>{typeof v === "number" ? v.toFixed(2) : String(v)}</dd>
              </div>
            ))}
        </dl>
      )}
    </div>
  );
}

export function TestVerdict({ compiles, testsPassed }) {
  if (testsPassed) {
    return (
      <span className="inline-flex items-center gap-1.5 rounded bg-verdict-passSoft px-2 py-0.5 text-xs font-semibold text-verdict-pass">
        Tests pass — verified
      </span>
    );
  }
  if (compiles === false) {
    return (
      <span className="inline-flex items-center gap-1.5 rounded bg-verdict-failSoft px-2 py-0.5 text-xs font-semibold text-verdict-fail">
        Does not compile
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1.5 rounded bg-paper-sunk px-2 py-0.5 text-xs font-medium text-ink-muted">
      Not validated
    </span>
  );
}

/** Unified diff rendering. Colour here is not decoration — it is the standard
 *  diff vocabulary every engineer already reads fluently. */
export function DiffView({ diff }) {
  const lines = (diff || "").split("\n");
  return (
    <pre className="overflow-x-auto rounded-md border border-rule bg-ink px-0 py-2 font-mono text-xs leading-relaxed">
      {lines.map((line, i) => {
        let tone = "text-paper-sunk";
        if (line.startsWith("+++") || line.startsWith("---")) tone = "text-ink-muted";
        else if (line.startsWith("@@")) tone = "text-signal";
        else if (line.startsWith("+")) tone = "bg-verdict-pass/20 text-verdict-passSoft";
        else if (line.startsWith("-")) tone = "bg-verdict-fail/20 text-verdict-failSoft";
        return (
          <div key={i} className={`px-3 ${tone}`}>
            {line || " "}
          </div>
        );
      })}
    </pre>
  );
}

export function Loading({ label = "Loading" }) {
  return (
    <div className="flex items-center gap-2 py-10 text-sm text-ink-muted">
      <span className="h-2 w-2 animate-pulse rounded-full bg-signal" />
      {label}…
    </div>
  );
}

export function ErrorNote({ message, onRetry }) {
  return (
    <div className="rounded-md border border-verdict-fail/30 bg-verdict-failSoft px-4 py-3 text-sm text-verdict-fail">
      <p>{message}</p>
      {onRetry && (
        <button className="btn-quiet mt-2" onClick={onRetry}>
          Try again
        </button>
      )}
    </div>
  );
}

export function Empty({ title, hint, action }) {
  return (
    <div className="panel px-6 py-12 text-center">
      <p className="text-sm font-medium">{title}</p>
      {hint && <p className="mt-1 text-sm text-ink-muted">{hint}</p>}
      {action && <div className="mt-4 flex justify-center">{action}</div>}
    </div>
  );
}
