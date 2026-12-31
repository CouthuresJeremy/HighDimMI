import type { PageId } from "../types";

export interface RouteState {
  page: PageId;
  methodId?: string;
}

export const CANONICAL_SITE_URL = "https://couthuresjeremy.github.io/HighDimMI/";

export function getBasePath(): string {
  const raw = import.meta.env.BASE_URL || "/";
  if (raw === "./" || raw === ".") return "/";
  const withLead = raw.startsWith("/") ? raw : `/${raw}`;
  return withLead.endsWith("/") ? withLead : `${withLead}/`;
}

export function routeSubpath(page: PageId, methodId?: string): string {
  switch (page) {
    case "explore":
      return "explore/";
    case "problem":
      return "problem/";
    case "literature":
      return "history/";
    case "submit":
      return "submit/";
    case "about":
      return "about/";
    case "method":
      return methodId ? `methods/${methodId}/` : "";
    default:
      return "";
  }
}

export function routeHref(page: PageId, methodId?: string): string {
  return `${getBasePath()}${routeSubpath(page, methodId)}`;
}

export function assetHref(relPath: string): string {
  const clean = relPath.replace(/^\/+/, "");
  return `${getBasePath()}${clean}`;
}

export function parseRoute(pathname: string, hash = ""): RouteState {
  const base = getBasePath();
  let rel = pathname;
  if (base !== "/" && rel.startsWith(base)) {
    rel = rel.slice(base.length);
  } else if (rel.startsWith("/")) {
    rel = rel.slice(1);
  }
  rel = rel.replace(/index\.html$/i, "").replace(/^\/+|\/+$/g, "");

  // Support legacy #hash routes gracefully
  if (!rel && hash) {
    const cleanHash = hash.replace(/^#\/?/, "").toLowerCase();
    if (cleanHash === "explore") return { page: "explore" };
    if (cleanHash === "problem") return { page: "problem" };
    if (cleanHash === "literature" || cleanHash === "history") return { page: "literature" };
    if (cleanHash === "submit") return { page: "submit" };
    if (cleanHash === "about") return { page: "about" };
  }

  if (!rel) return { page: "leaderboard" };
  if (rel === "explore") return { page: "explore" };
  if (rel === "problem") return { page: "problem" };
  if (rel === "history" || rel === "literature") return { page: "literature" };
  if (rel === "submit") return { page: "submit" };
  if (rel === "about") return { page: "about" };
  if (rel.startsWith("methods/")) {
    const slug = rel.slice("methods/".length).split("/")[0];
    if (slug) return { page: "method", methodId: slug };
  }
  return { page: "leaderboard" };
}
