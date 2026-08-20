import { NavLink, Outlet, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";

const LINKS = [
  { to: "/queue", label: "Queue" },
  { to: "/file", label: "File a bug" },
  { to: "/metrics", label: "Evidence" },
];

export default function Layout() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();

  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-20 border-b border-rule bg-paper/90 backdrop-blur">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center gap-x-6 gap-y-2 px-4 py-3">
          <NavLink to="/queue" className="flex items-baseline gap-2">
            <span className="text-lg font-bold tracking-tight">FixGen</span>
            <span className="provenance">triage console</span>
          </NavLink>

          <nav className="flex items-center gap-1">
            {LINKS.map((link) => (
              <NavLink
                key={link.to}
                to={link.to}
                className={({ isActive }) =>
                  `rounded-md px-3 py-1.5 text-sm font-medium transition-colors ${
                    isActive ? "bg-ink text-paper" : "text-ink-muted hover:bg-paper-sunk hover:text-ink"
                  }`
                }
              >
                {link.label}
              </NavLink>
            ))}
          </nav>

          <div className="ml-auto flex items-center gap-3">
            <span className="hidden font-mono text-2xs text-ink-muted sm:inline">
              {user?.email} · {user?.role}
            </span>
            <button
              className="btn-quiet"
              onClick={() => {
                logout();
                navigate("/login");
              }}
            >
              Sign out
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-8">
        <Outlet />
      </main>

      <footer className="mx-auto max-w-6xl px-4 pb-10">
        <p className="provenance">
          every judgement on this screen is attributed · patches are run against the test suite before you see them
        </p>
      </footer>
    </div>
  );
}
