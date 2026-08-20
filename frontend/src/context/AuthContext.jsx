import { createContext, useCallback, useContext, useMemo, useState } from "react";
import { api } from "../api/client";

const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [user, setUser] = useState(() => {
    const raw = localStorage.getItem("fixgen_user");
    return raw ? JSON.parse(raw) : null;
  });

  const persist = useCallback((data) => {
    localStorage.setItem("fixgen_token", data.access_token);
    localStorage.setItem("fixgen_user", JSON.stringify(data.user));
    setUser(data.user);
  }, []);

  const login = useCallback(
    async (email, password) => persist((await api.login(email, password)).data),
    [persist]
  );

  const register = useCallback(
    async (payload) => persist((await api.register(payload)).data),
    [persist]
  );

  const logout = useCallback(() => {
    localStorage.removeItem("fixgen_token");
    localStorage.removeItem("fixgen_user");
    setUser(null);
  }, []);

  const value = useMemo(() => ({ user, login, register, logout }), [user, login, register, logout]);
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}
