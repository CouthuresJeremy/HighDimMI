import { useState } from "react";
import { Check, Copy, ExternalLink, ShieldCheck } from "lucide-react";

const ESTIMATOR_SNIPPET = `def estimate_mi(x: np.ndarray, y: np.ndarray, *, seed: int = 0) -> float:
    """Return one finite signed MI estimate in nats.
    x has shape (N, d_x) and y has shape (N, d_y).
    """
    ...`;

const CLI_SNIPPET = `# 1. Fork and clone the repository
git clone https://github.com/CouthuresJeremy/HighDimMI.git
cd HighDimMI

# 2. Copy the starter template
cp -r submissions/templates/estimator_template submissions/estimators/my_method

# 3. Edit estimator.py and select rankings in metadata.json
#    Example for low-dimensional outcomes only: "rankings": ["vector-low-dim"]
# 4. Run the local verifier (add --quick to skip the full-size null check)
python scripts/verify_submission.py submissions/estimators/my_method

# 5. (Optional) Run the selected rankings locally — otherwise the maintainer
#    can run them on GitHub Actions after reviewing your PR
# python scripts/run_submission.py submissions/estimators/my_method

# 6. Commit, push to your fork, and open a Pull Request on GitHub`;

const AGENT_PROMPT = `Clone https://github.com/CouthuresJeremy/HighDimMI and read AGENTS.md.
Look at the hardest cases in site/src/generated/benchmark-data.json (separate-shear, local-copulas, rare-labels, and fixed-width with k=16 to 1024 at d_x=1024).
Write a general-purpose MI estimator (no hard-coded test detection) in submissions/estimators/<slug>/ implementing estimate_mi(x, y, *, seed=0) -> float.
Run \`python scripts/verify_submission.py submissions/estimators/<slug>\` (running \`run_submission.py\` locally is optional — the maintainer can run the selected rankings and fresh-seed check on GitHub Actions after review), and prepare a clean Pull Request.`;

export function SubmitPage() {
  const [copied, setCopied] = useState<string | null>(null);

  const copyText = (key: string, text: string) => {
    navigator.clipboard.writeText(text);
    setCopied(key);
    setTimeout(() => setCopied(null), 1800);
  };

  return (
    <div className="space-y-9 max-w-5xl mx-auto">
      <header className="space-y-3">
        <div className="text-xs font-mono-num uppercase tracking-wider text-[var(--accent-primary)] font-semibold">
          How to Participate
        </div>
        <h1 className="font-editorial text-3xl sm:text-4xl font-medium tracking-tight">
          How to Submit to the Leaderboard
        </h1>
        <p className="text-sm sm:text-base text-[var(--ink-secondary)] leading-relaxed max-w-3xl">
          Anyone can submit a new estimator or propose a hard test case through a GitHub Pull
          Request. You can use your real name or a GitHub handle. Automated checks run first, then
          maintainer <strong>Jeremy Couthures</strong> reviews the code and adds a{" "}
          <span className="text-[var(--accent-verified)] font-medium">Verified</span> badge.
        </p>
      </header>

      {/* Clear 4-Step Visual Flow */}
      <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
        {[
          {
            step: "Step 1",
            title: "Copy the Template",
            desc: "Copy submissions/templates/estimator_template into submissions/estimators/your_name.",
          },
          {
            step: "Step 2",
            title: "Add One Function",
            desc: "Put your code inside estimate_mi(x, y, *, seed=0) and add your name or @handle in metadata.json.",
          },
          {
            step: "Step 3",
            title: "Run Quick Checks",
            desc: "verify_submission.py tests row order, signal detection and null calibration. Running the selected rankings locally is optional.",
          },
          {
            step: "Step 4",
            title: "Open a Pull Request",
            desc: "GitHub Actions validates your PR. After code review, Jeremy runs the full benchmark + fresh-seed check on GitHub and merges.",
          },
        ].map((item) => (
          <div key={item.step} className="surface-card rounded-xl p-4 space-y-1.5">
            <div className="font-mono-num text-xs font-semibold text-[var(--accent-primary)]">
              {item.step}
            </div>
            <h2 className="font-semibold text-sm">{item.title}</h2>
            <p className="text-xs text-[var(--ink-secondary)] leading-relaxed">{item.desc}</p>
          </div>
        ))}
      </section>

      {/* Quick-Start Commands (Front and Center!) */}
      <section className="surface-card rounded-2xl p-6 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="font-semibold text-sm">Copy-Paste Commands to Submit an Estimator</h2>
          <div className="flex items-center gap-2">
            <a
              href="https://github.com/CouthuresJeremy/HighDimMI/pulls"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md subtle-panel text-xs font-medium hover:border-[var(--accent-primary)]"
            >
              Open PR on GitHub
              <ExternalLink className="w-3 h-3 opacity-60" />
            </a>
            <button
              type="button"
              onClick={() => copyText("cli", CLI_SNIPPET)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md subtle-panel text-xs font-medium hover:border-[var(--accent-primary)] cursor-pointer"
            >
              {copied === "cli" ? (
                <Check className="w-3.5 h-3.5 text-[var(--accent-verified)]" />
              ) : (
                <Copy className="w-3.5 h-3.5" />
              )}
              {copied === "cli" ? "Copied" : "Copy"}
            </button>
          </div>
        </div>
        <pre className="p-4 rounded-xl subtle-panel text-xs overflow-x-auto leading-relaxed">
          <code>{CLI_SNIPPET}</code>
        </pre>
      </section>

      {/* Two Tracks */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="surface-card rounded-2xl p-6 space-y-4">
          <h2 className="font-editorial text-2xl font-semibold">Option A: Submit an Estimator</h2>
          <p className="text-xs sm:text-sm text-[var(--ink-secondary)] leading-relaxed">
            Submit your own method or a literature baseline (like InfoNCE, MINDE, or PECC-MI). Your
            file only needs one Python function:
          </p>
          <pre className="p-3.5 rounded-xl subtle-panel text-xs overflow-x-auto leading-relaxed">
            <code>{ESTIMATOR_SNIPPET}</code>
          </pre>
          <ul className="space-y-1.5 text-xs text-[var(--ink-secondary)] list-disc pl-4">
            <li>Use only the arrays x and y. Never read case names or true MI.</li>
            <li>Keep signed outputs (do not artificially clip negative held-out scores to zero).</li>
            <li>
              Choose one or more entries in the metadata.json rankings list. Use vector-scalar
              for 106 runs, vector-low-dim for 120 runs with 2, 4 or 8 outcomes, or vector-vector
              for the 16-run comparison. The maintainer can run the selected suites after review.
            </li>
            <li>Add your name or GitHub handle, assumptions, and paper link in metadata.json.</li>
          </ul>
        </div>

        <div className="surface-card rounded-2xl p-6 space-y-4">
          <h2 className="font-editorial text-2xl font-semibold">Option B: Submit a New Test</h2>
          <p className="text-xs sm:text-sm text-[var(--ink-secondary)] leading-relaxed">
            Found a hard distribution that breaks current estimators? Add a new benchmark test under{" "}
            <code className="px-1 py-0.5 rounded subtle-panel">
              submissions/challenges/&lt;slug&gt;/
            </code>{" "}
            with three files:
          </p>
          <ul className="space-y-2 text-xs text-[var(--ink-secondary)] list-disc pl-4">
            <li>
              <strong>generator.py:</strong> deterministic function{" "}
              <code className="px-1 py-0.5 rounded subtle-panel">
                generate(n_samples, d_x, d_y, seed) -&gt; (x, y, true_mi_nats)
              </code>
              .
            </li>
            <li>
              <strong>truth_derivation.md:</strong> exact mathematical proof or 1-D numerical
              quadrature derivation of true MI (never another estimator&apos;s output).
            </li>
            <li>
              <strong>metadata.json:</strong> short description of the challenge and your name or
              handle. Optionally add <code>true_mi_nats</code> at d_x = 1,024 to show it on the site.
            </li>
          </ul>
          <div className="p-3 rounded-xl subtle-panel font-mono-num text-[11px] text-[var(--ink-secondary)]">
            python scripts/verify_submission.py submissions/challenges/&lt;slug&gt; --kind challenge
          </div>
        </div>
      </section>

      {/* AI Agent Formalization Section */}
      <section className="surface-card rounded-2xl p-6 sm:p-8 border-[var(--accent-primary)]/35 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h2 className="font-editorial text-2xl font-semibold">
              Option C: Submit with an AI Coding Agent
            </h2>
            <p className="text-xs text-[var(--ink-muted)] mt-0.5">
              Includes <code className="text-[var(--ink-primary)]">AGENTS.md</code> for
              Antigravity, Claude Code, Codex, and Cursor
            </p>
          </div>
          <button
            type="button"
            onClick={() => copyText("agent", AGENT_PROMPT)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium text-white cursor-pointer shrink-0"
            style={{ backgroundColor: "var(--accent-primary)" }}
          >
            {copied === "agent" ? (
              <Check className="w-3.5 h-3.5" />
            ) : (
              <Copy className="w-3.5 h-3.5" />
            )}
            {copied === "agent" ? "Prompt Copied" : "Copy Agent Prompt"}
          </button>
        </div>

        <p className="text-xs sm:text-sm text-[var(--ink-secondary)] leading-relaxed">
          You can also use a coding agent to build and verify a submission. Paste this prompt into
          your agent. It reads <code>AGENTS.md</code>, follows the fairness rules, and runs the
          verification script automatically.
        </p>

        <pre className="p-4 rounded-xl subtle-panel text-xs whitespace-pre-wrap leading-relaxed">
          <code>{AGENT_PROMPT}</code>
        </pre>

        <div className="flex items-start gap-2 text-xs text-[var(--ink-muted)]">
          <ShieldCheck className="w-4 h-4 text-[var(--accent-verified)] shrink-0 mt-0.5" />
          <span>
            AI-assisted entries follow the same rules as human entries: general-purpose methods
            only, clear assumptions, and manual review by Jeremy before receiving a Verified badge.
          </span>
        </div>
      </section>
    </div>
  );
}
