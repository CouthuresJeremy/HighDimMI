import type { ReactNode } from "react";
import {
  BarChart3,
  BookOpen,
  Compass,
  ExternalLink,
  GitPullRequest,
  Info,
  Moon,
  ShieldCheck,
  Sun,
  Trophy,
} from "lucide-react";
import type { PageId } from "../types";

interface LayoutProps {
  activePage: PageId;
  onNavigate: (page: PageId) => void;
  dark: boolean;
  onToggleDark: () => void;
  maintainer: string;
  children: ReactNode;
}

const NAV_ITEMS: Array<{ id: PageId; label: string; icon: typeof Trophy }> = [
  { id: "leaderboard", label: "Leaderboard", icon: Trophy },
  { id: "explore", label: "Explorer", icon: BarChart3 },
  { id: "problem", label: "Problem", icon: Compass },
  { id: "literature", label: "History", icon: BookOpen },
  { id: "submit", label: "Submit", icon: GitPullRequest },
  { id: "about", label: "About", icon: Info },
];

export function Layout({
  activePage,
  onNavigate,
  dark,
  onToggleDark,
  maintainer,
  children,
}: LayoutProps) {
  return (
    <div className="min-h-screen flex flex-col">
      <header
        className="sticky top-0 z-30 backdrop-blur-md border-b"
        style={{
          backgroundColor: dark ? "rgba(13, 16, 22, 0.90)" : "rgba(250, 250, 248, 0.92)",
          borderColor: "var(--border-hairline)",
        }}
      >
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-4">
          <button
            type="button"
            onClick={() => onNavigate("leaderboard")}
            className="flex items-center gap-3 text-left group cursor-pointer shrink-0"
          >
            <div
              className="w-9 h-9 rounded-xl flex items-center justify-center shadow-sm shrink-0"
              style={{ backgroundColor: "var(--accent-primary)" }}
              aria-hidden="true"
            >
              <svg viewBox="0 0 36 36" className="w-9 h-9" fill="none">
                <defs>
                  <clipPath id="mi-left-circle">
                    <circle cx="13.5" cy="18" r="8.5" />
                  </clipPath>
                </defs>
                <circle
                  cx="13.5"
                  cy="18"
                  r="8.5"
                  stroke="rgba(255,255,255,0.88)"
                  strokeWidth="1.9"
                />
                <circle
                  cx="22.5"
                  cy="18"
                  r="8.5"
                  stroke="rgba(255,255,255,0.88)"
                  strokeWidth="1.9"
                />
                <circle
                  cx="22.5"
                  cy="18"
                  r="8.5"
                  fill="rgba(255,255,255,0.92)"
                  clipPath="url(#mi-left-circle)"
                />
              </svg>
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-editorial text-xl font-semibold tracking-tight whitespace-nowrap">
                  HighDimMI
                </span>
              </div>
              <p className="text-[11px] text-[var(--ink-muted)] hidden xl:block leading-none mt-0.5 whitespace-nowrap">
                High-Dimensional Mutual Information Benchmark
              </p>
            </div>
          </button>

          <nav className="hidden lg:flex items-center gap-1" aria-label="Main navigation">
            {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
              const active = activePage === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => onNavigate(id)}
                  className={`px-3 py-1.5 rounded-md text-sm font-medium inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
                    active
                      ? "accent-soft"
                      : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] hover:bg-[var(--bg-subtle)]"
                  }`}
                >
                  <Icon className="w-3.5 h-3.5 shrink-0" />
                  <span>{label}</span>
                </button>
              );
            })}
          </nav>

          <div className="flex items-center gap-2 shrink-0">
            <a
              href="https://github.com/CouthuresJeremy/HighDimMI"
              target="_blank"
              rel="noreferrer"
              className="hidden sm:inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium surface-card hover:border-[var(--accent-primary)] transition-colors whitespace-nowrap"
            >
              GitHub
              <ExternalLink className="w-3 h-3 opacity-60" />
            </a>
            <button
              type="button"
              onClick={onToggleDark}
              aria-label="Toggle color theme"
              className="p-2 rounded-md surface-card hover:border-[var(--accent-primary)] transition-colors cursor-pointer"
            >
              {dark ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </button>
          </div>
        </div>

        {/* Tablet & mobile single-line scrollable nav */}
        <div className="lg:hidden border-t border-[var(--border-hairline)] overflow-x-auto">
          <div className="flex items-center gap-1 px-3 py-2 min-w-max">
            {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
              const active = activePage === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => onNavigate(id)}
                  className={`px-2.5 py-1 rounded-md text-xs font-medium inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer ${
                    active ? "accent-soft" : "text-[var(--ink-secondary)]"
                  }`}
                >
                  <Icon className="w-3.5 h-3.5 shrink-0" />
                  <span>{label}</span>
                </button>
              );
            })}
          </div>
        </div>
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8 sm:py-10">
        {children}
      </main>

      <footer className="border-t border-[var(--border-hairline)] mt-12">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 text-xs text-[var(--ink-muted)]">
          <div className="space-y-1">
            <div className="flex items-center gap-2 text-[var(--ink-secondary)] font-medium">
              <ShieldCheck className="w-4 h-4 text-[var(--accent-verified)] shrink-0" />
              <span>
                HighDimMI Public Benchmark. Maintainer:{" "}
                <button
                  type="button"
                  onClick={() => onNavigate("about")}
                  className="underline decoration-dotted hover:text-[var(--ink-primary)] cursor-pointer"
                >
                  {maintainer}
                </button>
                .
              </span>
            </div>
            <p>
              Scores come from reproducible runs on seeded SHA-256 verified datasets. MIT License.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-4">
            <button
              type="button"
              onClick={() => onNavigate("submit")}
              className="hover:text-[var(--ink-primary)] cursor-pointer"
            >
              Submit
            </button>
            <button
              type="button"
              onClick={() => onNavigate("literature")}
              className="hover:text-[var(--ink-primary)] cursor-pointer"
            >
              History &amp; Papers
            </button>
            <button
              type="button"
              onClick={() => onNavigate("about")}
              className="hover:text-[var(--ink-primary)] cursor-pointer"
            >
              Cite &amp; Contact
            </button>
          </div>
        </div>
      </footer>
    </div>
  );
}
