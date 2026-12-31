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
import { MethodPage } from "./pages/MethodPage";
import { parseRoute, routeHref, type RouteState } from "./utils/routes";

export const benchmarkData = rawData as BenchmarkPayload;

export function getRouteMeta(route: RouteState): { title: string; description: string } {
  if (route.page === "method" && route.methodId) {
    const m = benchmarkData.leaderboard.find((x) => x.method === route.methodId);
    if (m) {
      return {
        title: `${m.name} (${m.year}) | HighDimMI Benchmark`,
        description: `${m.name} mutual information estimator benchmarked at d_x = 1,024, N = 20,000: Rank #${m.rank}, Equal-Suite RMSE ${m.overall_equal_suite_rmse_nats.toFixed(4)} nats, Null RMSE ${m.overall_null_rmse_nats.toFixed(4)} nats. ${m.summary}`,
      };
    }
  }
  switch (route.page) {
    case "explore":
      return {
        title: "Explorer & Failure Heatmap | HighDimMI Benchmark",
        description:
          "Interactive 16 x 9 failure-mode heatmap, additive and fixed-width noise-invariance curves, and side-by-side estimator comparisons for high-dimensional mutual information.",
      };
    case "problem":
      return {
        title: "Problem, Proficiency & Metrics | HighDimMI Benchmark",
        description:
          "Scientific formulation of high-dimensional mutual information, Theil proficiency U(Y|X), continuous Linfoot correlation rho_I, metric design, and exact ground-truth benchmark derivations.",
      };
    case "literature":
      return {
        title: "History (1948 to 2026) & Papers | HighDimMI Benchmark",
        description:
          "Historical progression of mutual information estimation from Shannon (1948) and KSG (2004) to normalizing flows and partitioned copulas (2026), plus comparison with BMI and mutinfo.",
      };
    case "submit":
      return {
        title: "Submit an Estimator or Test | HighDimMI Benchmark",
        description:
          "How to submit a mutual information estimator or a new ground-truth benchmark challenge via GitHub Pull Request or an AI coding agent.",
      };
    case "about":
      return {
        title: "About, Governance & Citation | HighDimMI Benchmark",
        description:
          "About the HighDimMI open benchmark, maintainer verification policy by Jeremy Couthures, local reproduction commands, MIT license, and BibTeX citation.",
      };
    default:
      return {
        title: "HighDimMI: High-Dimensional Mutual Information Benchmark & Leaderboard",
        description:
          "Open, maintainer-verified benchmark and leaderboard comparing 16 mutual information estimators (1948 to 2026) at d_x = 1,024 and N = 20,000 across 4 suites and 1,696 evaluations.",
      };
  }
}

interface AppProps {
  initialRoute?: RouteState;
}

export function App({ initialRoute }: AppProps) {
  const [route, setRoute] = useState<RouteState>(() => {
    if (initialRoute) return initialRoute;
    if (typeof window !== "undefined") {
      return parseRoute(window.location.pathname, window.location.hash);
    }
    return { page: "leaderboard" };
  });
  const [unit, setUnit] = useState<UnitMode>("nats");
  const [dark, setDark] = useState<boolean>(false);

  // Sync saved color theme on client after hydration
  useEffect(() => {
    const saved = window.localStorage.getItem("highdimmi-theme");
    if (saved === "dark") {
      setDark(true);
    }
  }, []);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    window.localStorage.setItem("highdimmi-theme", dark ? "dark" : "light");
  }, [dark]);

  // Normalize legacy #hash URLs on initial load and sync browser back/forward
  useEffect(() => {
    if (window.location.hash) {
      const parsed = parseRoute(window.location.pathname, window.location.hash);
      const target = routeHref(parsed.page, parsed.methodId);
      if (target !== window.location.pathname) {
        window.history.replaceState(null, "", target);
      }
      setRoute(parsed);
    }
    const onPop = () => {
      setRoute(parseRoute(window.location.pathname, window.location.hash));
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  useEffect(() => {
    const meta = getRouteMeta(route);
    document.title = meta.title;
  }, [route]);

  const navigate = (nextPage: PageId, methodId?: string) => {
    const next: RouteState = { page: nextPage, methodId };
    setRoute(next);
    const target = routeHref(nextPage, methodId);
    if (typeof window !== "undefined") {
      if (window.location.pathname !== target) {
        window.history.pushState(null, "", target);
      }
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  };

  return (
    <Layout
      activePage={route.page}
      onNavigate={navigate}
      dark={dark}
      onToggleDark={() => setDark((d) => !d)}
      maintainer={benchmarkData.meta.maintainer}
    >
      {route.page === "leaderboard" && (
        <LeaderboardPage
          data={benchmarkData}
          unit={unit}
          onChangeUnit={setUnit}
          onNavigate={navigate}
        />
      )}
      {route.page === "explore" && (
        <ExplorerPage data={benchmarkData} unit={unit} onChangeUnit={setUnit} dark={dark} />
      )}
      {route.page === "problem" && <ProblemPage data={benchmarkData} unit={unit} />}
      {route.page === "literature" && (
        <LiteraturePage data={benchmarkData} unit={unit} onNavigate={navigate} />
      )}
      {route.page === "submit" && <SubmitPage />}
      {route.page === "about" && <AboutPage data={benchmarkData} />}
      {route.page === "method" && route.methodId && (
        <MethodPage
          data={benchmarkData}
          methodId={route.methodId}
          unit={unit}
          onChangeUnit={setUnit}
          onNavigate={navigate}
        />
      )}
    </Layout>
  );
}

export default App;
