import { useEffect, useState } from "react";
import rawData from "./generated/benchmark-data.json";
import type { BenchmarkPayload, PageId, UnitMode } from "./types";
import { Layout } from "./components/Layout";
import { LeaderboardPage } from "./pages/LeaderboardPage";
import { ExplorerPage } from "./pages/ExplorerPage";
import { ProblemPage } from "./pages/ProblemPage";
import { LiteraturePage } from "./pages/LiteraturePage";
import { SubmitPage } from "./pages/SubmitPage";
import { AboutPage } from "./pages/AboutPage";

const VALID_PAGES: PageId[] = [
  "leaderboard",
  "explore",
  "problem",
  "literature",
  "submit",
  "about",
];

function pageFromHash(): PageId {
  const clean = window.location.hash.replace(/^#\/?/, "").toLowerCase() as PageId;
  return VALID_PAGES.includes(clean) ? clean : "leaderboard";
}

const data = rawData as BenchmarkPayload;

export function App() {
  const [page, setPage] = useState<PageId>(pageFromHash);
  const [unit, setUnit] = useState<UnitMode>("nats");
  const [dark, setDark] = useState<boolean>(() => {
    const saved = localStorage.getItem("highdimmi-theme");
    return saved === "dark";
  });

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    localStorage.setItem("highdimmi-theme", dark ? "dark" : "light");
  }, [dark]);

  useEffect(() => {
    const onHash = () => setPage(pageFromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const navigate = (next: PageId) => {
    setPage(next);
    window.location.hash = next === "leaderboard" ? "" : `#${next}`;
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  return (
    <Layout
      activePage={page}
      onNavigate={navigate}
      dark={dark}
      onToggleDark={() => setDark((d) => !d)}
      maintainer={data.meta.maintainer}
    >
      {page === "leaderboard" && (
        <LeaderboardPage
          data={data}
          unit={unit}
          onChangeUnit={setUnit}
          onNavigate={navigate}
        />
      )}
      {page === "explore" && (
        <ExplorerPage data={data} unit={unit} onChangeUnit={setUnit} dark={dark} />
      )}
      {page === "problem" && <ProblemPage data={data} unit={unit} />}
      {page === "literature" && (
        <LiteraturePage data={data} unit={unit} onNavigate={navigate} />
      )}
      {page === "submit" && <SubmitPage />}
      {page === "about" && <AboutPage data={data} />}
    </Layout>
  );
}

export default App;
