import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { readError } from "../api/client";
import { useAuth } from "../context/AuthContext";

export default function Login() {
  const { login, register } = useAuth();
  const navigate = useNavigate();
  const [mode, setMode] = useState("login");
  const [form, setForm] = useState({ email: "", password: "", full_name: "" });
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const set = (key) => (e) => setForm({ ...form, [key]: e.target.value });

  async function submit() {
    setBusy(true);
    setError("");
    try {
      if (mode === "login") await login(form.email, form.password);
      else await register(form);
      navigate("/queue");
    } catch (err) {
      setError(readError(err, "Sign in failed. Check the email and password."));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="flex min-h-screen items-center justify-center px-4">
      <div className="w-full max-w-sm">
        <div className="mb-8">
          <h1 className="text-2xl font-bold tracking-tight">FixGen</h1>
          <p className="provenance mt-1">bug triage and patch generation</p>
          <p className="mt-4 text-sm text-ink-muted">
            Reports come in, ranked work goes out, and every patch has already been run
            against the test suite.
          </p>
        </div>

        <div className="panel space-y-4 p-6">
          <div className="flex gap-1 rounded-md bg-paper-sunk p-1">
            {["login", "register"].map((m) => (
              <button
                key={m}
                onClick={() => {
                  setMode(m);
                  setError("");
                }}
                className={`flex-1 rounded px-3 py-1.5 text-sm font-medium transition-colors ${
                  mode === m ? "bg-paper-raised shadow-sm" : "text-ink-muted"
                }`}
              >
                {m === "login" ? "Sign in" : "Create account"}
              </button>
            ))}
          </div>

          {mode === "register" && (
            <div>
              <label className="label" htmlFor="full_name">Name</label>
              <input id="full_name" className="field" value={form.full_name} onChange={set("full_name")} />
            </div>
          )}

          <div>
            <label className="label" htmlFor="email">Email</label>
            <input
              id="email"
              type="email"
              autoComplete="email"
              className="field"
              value={form.email}
              onChange={set("email")}
              onKeyDown={(e) => e.key === "Enter" && submit()}
            />
          </div>

          <div>
            <label className="label" htmlFor="password">Password</label>
            <input
              id="password"
              type="password"
              autoComplete={mode === "login" ? "current-password" : "new-password"}
              className="field"
              value={form.password}
              onChange={set("password")}
              onKeyDown={(e) => e.key === "Enter" && submit()}
            />
            {mode === "register" && (
              <p className="provenance mt-1">at least 8 characters · stored as a bcrypt hash</p>
            )}
          </div>

          {error && (
            <p className="rounded border border-verdict-fail/30 bg-verdict-failSoft px-3 py-2 text-sm text-verdict-fail">
              {error}
            </p>
          )}

          <button className="btn-primary w-full justify-center" onClick={submit} disabled={busy}>
            {busy ? "Working…" : mode === "login" ? "Sign in" : "Create account"}
          </button>
        </div>

        <p className="provenance mt-4 text-center">
          the first account created becomes the admin
        </p>
      </div>
    </div>
  );
}
