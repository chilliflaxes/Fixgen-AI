import axios from "axios";

/**
 * One axios instance for the whole app. The interceptor attaches the JWT to
 * every request and pushes the user back to /login on a 401, so no component
 * ever has to think about auth.
 */
const client = axios.create({ baseURL: "/api", timeout: 120000 });

client.interceptors.request.use((config) => {
  const token = localStorage.getItem("fixgen_token");
  if (token) config.headers.Authorization = `Bearer ${token}`;
  return config;
});

client.interceptors.response.use(
  (response) => response,
  (error) => {
    if (error.response?.status === 401 && !window.location.pathname.startsWith("/login")) {
      localStorage.removeItem("fixgen_token");
      localStorage.removeItem("fixgen_user");
      window.location.assign("/login");
    }
    return Promise.reject(error);
  }
);

/** Turn any axios failure into one readable sentence for the UI. */
export function readError(error, fallback = "Something went wrong.") {
  const detail = error?.response?.data?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) return detail.map((d) => d.msg).join("; ");
  if (error?.code === "ECONNABORTED") return "The request timed out. The pipeline may still be running.";
  if (error?.message === "Network Error") return "Cannot reach the API. Is the backend running on port 8000?";
  return fallback;
}

export const api = {
  login: (email, password) => client.post("/auth/login", { email, password }),
  register: (payload) => client.post("/auth/register", payload),
  me: () => client.get("/auth/me"),

  projects: () => client.get("/projects"),
  queue: (params) => client.get("/bugs", { params }),
  bug: (id) => client.get(`/bugs/${id}`),
  fileBug: (payload) => client.post("/bugs", payload),
  rerun: (id) => client.post(`/bugs/${id}/pipeline`, { generate_patches: true }),

  ingestGithub: (payload) => client.post("/ingest/github", payload),
  ingestDataset: (payload) => client.post("/ingest/dataset", payload),

  feedback: (payload) => client.post("/feedback", payload),
  recentFeedback: () => client.get("/feedback/recent"),

  stats: () => client.get("/metrics/stats"),
  priors: () => client.get("/metrics/priors"),
  calibration: () => client.get("/metrics/calibration"),
  bandit: () => client.get("/metrics/bandit"),
  models: () => client.get("/metrics/models"),
  evaluation: () => client.get("/metrics/evaluation"),
  system: () => client.get("/metrics/system"),
};

export default client;
