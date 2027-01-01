import { useState } from "react";
import { Check, Copy, ExternalLink, Mail } from "lucide-react";
import type { BenchmarkPayload } from "../types";

interface AboutPageProps {
  data: BenchmarkPayload;
}

const BIBTEX = `@misc{couthures2026highdimmi,
  author       = {Couthures, Jeremy},
  title        = {HighDimMI: A Reproducible Benchmark and Leaderboard for High-Dimensional Mutual Information Estimation},
  year         = {2026},
  howpublished = {\\url{https://github.com/CouthuresJeremy/HighDimMI}}
}`;

const REPRO_CMDS = `python -m pip install -e ".[fast-benchmark,figures]"
python -m unittest discover -s tests
python -m highdimmi benchmark-manifest --verify benchmarks/dataset-manifest.csv
python scripts/build_site_data.py --check`;

export function AboutPage({ data }: AboutPageProps) {
  const [copied, setCopied] = useState<string | null>(null);

  const copy = (k: string, val: string) => {
    navigator.clipboard.writeText(val);
    setCopied(k);
    setTimeout(() => setCopied(null), 1800);
  };

  return (
    <div className="space-y-8 max-w-4xl mx-auto">
      <header className="space-y-3">
        <div className="text-xs font-mono-num uppercase tracking-wider text-[var(--accent-primary)] font-semibold">
          Governance, Reproducibility &amp; Contact
        </div>
        <h1 className="font-editorial text-3xl sm:text-4xl font-medium tracking-tight">
          About HighDimMI
        </h1>
        <p className="text-sm sm:text-base text-[var(--ink-secondary)] leading-relaxed">
          HighDimMI is an open, reproducible benchmark for high-dimensional mutual information
          estimation. Its goal is simple: let researchers and practitioners test estimators on
          shared ground-truth problems, see clearly where methods fail, and build better
          proficiency estimators for concept-based interpretability and science.
        </p>
      </header>

      {/* Maintainer & Verification */}
      <section className="surface-card rounded-2xl p-6 sm:p-8 space-y-4">
        <h2 className="font-editorial text-2xl font-semibold">
          Maintainer and Verification Rules
        </h2>

        <div className="p-4 rounded-xl subtle-panel flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="text-base font-semibold">{data.meta.maintainer}</div>
            <div className="text-xs text-[var(--ink-secondary)]">
              Creator and Maintainer · HighDimMI
            </div>
            <p className="text-xs text-[var(--ink-muted)] max-w-xl leading-relaxed">
              Works on high-dimensional mutual information estimation, analytical fitted models,
              and concept-based interpretability.
            </p>
          </div>
          <div className="flex flex-wrap gap-2 shrink-0">
            <a
              href="https://github.com/CouthuresJeremy/HighDimMI"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg surface-card text-xs font-medium hover:border-[var(--accent-primary)]"
            >
              @CouthuresJeremy
              <ExternalLink className="w-3 h-3 opacity-60" />
            </a>
            <a
              href="https://github.com/CouthuresJeremy/HighDimMI/issues"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg surface-card text-xs font-medium hover:border-[var(--accent-primary)]"
            >
              <Mail className="w-3.5 h-3.5" />
              Issues &amp; Contact
            </a>
          </div>
        </div>

        <div className="space-y-2 text-xs sm:text-sm text-[var(--ink-secondary)] leading-relaxed">
          <p>
            <strong>What Verified means:</strong> Every verified method passed automated API checks,
            full <span className="font-mono-num">106/106</span> dataset coverage, and dataset
            fingerprint verification, and was reviewed by the maintainer to confirm there is no test-case
            leakage or hard-coding.
          </p>
          <p>
            <strong>Benchmark scope:</strong> This is a{" "}
            <strong>Public Development Benchmark</strong> with two seeded replicates per condition.
            Scores reflect the exact tested code and hyperparameters, not a final verdict on an
            entire method family. As community submissions grow, a blind held-out track with 10 to
            30 replicates will be added.
          </p>
        </div>
      </section>

      {/* Reproducibility */}
      <section className="surface-card rounded-2xl p-6 space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="font-semibold text-sm">Reproduce Everything Locally</h2>
          <button
            type="button"
            onClick={() => copy("repro", REPRO_CMDS)}
            className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md subtle-panel text-xs font-medium cursor-pointer"
          >
            {copied === "repro" ? (
              <Check className="w-3.5 h-3.5 text-[var(--accent-verified)]" />
            ) : (
              <Copy className="w-3.5 h-3.5" />
            )}
            {copied === "repro" ? "Copied" : "Copy"}
          </button>
        </div>
        <pre className="p-4 rounded-xl subtle-panel text-xs overflow-x-auto leading-relaxed">
          <code>{REPRO_CMDS}</code>
        </pre>
      </section>

      {/* Citation */}
      <section className="surface-card rounded-2xl p-6 space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="font-editorial text-xl font-semibold">Cite HighDimMI</h2>
          <button
            type="button"
            onClick={() => copy("bib", BIBTEX)}
            className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md subtle-panel text-xs font-medium cursor-pointer"
          >
            {copied === "bib" ? (
              <Check className="w-3.5 h-3.5 text-[var(--accent-verified)]" />
            ) : (
              <Copy className="w-3.5 h-3.5" />
            )}
            {copied === "bib" ? "Copied BibTeX" : "Copy BibTeX"}
          </button>
        </div>
        <pre className="p-4 rounded-xl subtle-panel text-xs overflow-x-auto leading-relaxed">
          <code>{BIBTEX}</code>
        </pre>
        <p className="text-xs text-[var(--ink-muted)]">
          Released under the <strong>MIT License</strong>. Questions, bug reports, and new baseline
          ideas are welcome on GitHub Issues.
        </p>
      </section>
    </div>
  );
}
