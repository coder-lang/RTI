import { Header } from "./components/Header";
import { api } from "./api";
import { usePolling } from "./hooks/usePolling";
import { useRoute } from "./hooks/useRoute";
import CheckPage from "./pages/CheckPage";
import DraftPage from "./pages/DraftPage";
import LibraryPage from "./pages/LibraryPage";

export default function App() {
  const [route, go] = useRoute();
  const health = usePolling(api.health, 30000);

  return (
    <div className="app">
      <Header health={health.data} view={route.view} onNavigate={(v) => go(v)} />
      {route.view === "draft" && (
        <DraftPage activeId={route.id} navigate={(id) => go("draft", id)} openSource={(id) => go("library", id)} health={health.data} />
      )}
      {route.view === "check" && <CheckPage activeId={route.id} navigate={(id) => go("check", id)} />}
      {route.view === "library" && <LibraryPage activeId={route.id} navigate={(id) => go("library", id)} />}
    </div>
  );
}
