import { renderToString } from "react-dom/server";
import { App, benchmarkData, getRouteMeta } from "./App";
import { routeSubpath, type RouteState } from "./utils/routes";

export function getAllRoutes(): RouteState[] {
  const baseRoutes: RouteState[] = [
    { page: "leaderboard" },
    { page: "explore" },
    { page: "problem" },
    { page: "literature" },
    { page: "submit" },
    { page: "about" },
  ];
  const methodRoutes: RouteState[] = benchmarkData.leaderboard.map((m) => ({
    page: "method",
    methodId: m.method,
  }));
  return [...baseRoutes, ...methodRoutes];
}

export function renderRoute(route: RouteState): {
  html: string;
  title: string;
  description: string;
  subpath: string;
} {
  const html = renderToString(<App initialRoute={route} />);
  const meta = getRouteMeta(route);
  const subpath = routeSubpath(route.page, route.methodId);
  return { html, ...meta, subpath };
}
