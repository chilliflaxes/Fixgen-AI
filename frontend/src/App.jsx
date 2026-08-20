import { Navigate, Route, Routes } from "react-router-dom";
import Layout from "./components/Layout";
import { useAuth } from "./context/AuthContext";
import BugDetail from "./pages/BugDetail";
import FileBug from "./pages/FileBug";
import Login from "./pages/Login";
import Metrics from "./pages/Metrics";
import TriageQueue from "./pages/TriageQueue";

/** Every route below /login requires a token. The API enforces this too — this
 *  only saves the user a pointless round trip. */
function Protected({ children }) {
  const { user } = useAuth();
  return user ? children : <Navigate to="/login" replace />;
}

export default function App() {
  return (
    <Routes>
      <Route path="/login" element={<Login />} />
      <Route
        element={
          <Protected>
            <Layout />
          </Protected>
        }
      >
        <Route path="/" element={<Navigate to="/queue" replace />} />
        <Route path="/queue" element={<TriageQueue />} />
        <Route path="/bugs/:id" element={<BugDetail />} />
        <Route path="/file" element={<FileBug />} />
        <Route path="/metrics" element={<Metrics />} />
      </Route>
      <Route path="*" element={<Navigate to="/queue" replace />} />
    </Routes>
  );
}
