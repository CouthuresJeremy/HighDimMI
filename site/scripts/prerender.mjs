import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const siteRoot = path.resolve(__dirname, "..");
const distDir = path.join(siteRoot, "dist");
const ssrEntry = path.join(siteRoot, "dist-ssr", "entry-server.js");

const SITE_CANONICAL = "https://couthuresjeremy.github.io/HighDimMI/";

function escapeAttr(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll('"', "&quot;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function buildDatasetJsonLd() {
  const schema = {
    "@context": "https://schema.org",
    "@type": "Dataset",
    name: "HighDimMI Benchmark Results",
    description:
      "Reproducible high-dimensional mutual information estimation benchmark comparing 16 continuous estimators across 4 wide vector-scalar suites (d_x up to 1,024, N = 20,000, 1,696 evaluations).",
    url: SITE_CANONICAL,
    sameAs: "https://github.com/CouthuresJeremy/HighDimMI",
    license: "https://opensource.org/licenses/MIT",
    creator: {
      "@type": "Person",
      name: "Jeremy Couthures",
      url: "https://github.com/CouthuresJeremy",
    },
    datePublished: "2026-12-31",
    keywords: [
      "mutual information",
      "high-dimensional statistics",
      "proficiency",
      "Linfoot correlation",
      "benchmark",
      "leaderboard",
      "interpretability",
    ],
    distribution: [
      {
        "@type": "DataDownload",
        encodingFormat: "text/csv",
        contentUrl: `${SITE_CANONICAL}data/leaderboard.csv`,
      },
      {
        "@type": "DataDownload",
        encodingFormat: "application/json",
        contentUrl: `${SITE_CANONICAL}data/benchmark-data.json`,
      },
    ],
  };
  return `<script type="application/ld+json">${JSON.stringify(schema)}</script>`;
}

async function main() {
  const template = fs.readFileSync(path.join(distDir, "index.html"), "utf-8");
  const mod = await import(pathToFileURL(ssrEntry).href);
  const routes = mod.getAllRoutes();
  const sitemapUrls = [];

  for (const route of routes) {
    const { html, title, description, subpath } = mod.renderRoute(route);
    const canonicalUrl = `${SITE_CANONICAL}${subpath}`;
    sitemapUrls.push(canonicalUrl);

    const headExtras = [
      `<link rel="canonical" href="${escapeAttr(canonicalUrl)}" />`,
      `<meta property="og:type" content="website" />`,
      `<meta property="og:site_name" content="HighDimMI" />`,
      `<meta property="og:title" content="${escapeAttr(title)}" />`,
      `<meta property="og:description" content="${escapeAttr(description)}" />`,
      `<meta property="og:url" content="${escapeAttr(canonicalUrl)}" />`,
      `<meta name="twitter:card" content="summary" />`,
      `<meta name="twitter:title" content="${escapeAttr(title)}" />`,
      `<meta name="twitter:description" content="${escapeAttr(description)}" />`,
      route.page === "leaderboard" ? buildDatasetJsonLd() : "",
    ]
      .filter(Boolean)
      .join("\n    ");

    let pageHtml = template
      .replace(/<title>[\s\S]*?<\/title>/, `<title>${escapeAttr(title)}</title>`)
      .replace(
        /<meta\s+name="description"[\s\S]*?\/>/,
        `<meta name="description" content="${escapeAttr(description)}" />`
      )
      .replace("<!--seo-head-->", headExtras)
      .replace('<div id="root"></div>', `<div id="root">${html}</div>`);

    const outPath = subpath
      ? path.join(distDir, subpath, "index.html")
      : path.join(distDir, "index.html");
    fs.mkdirSync(path.dirname(outPath), { recursive: true });
    fs.writeFileSync(outPath, pageHtml, "utf-8");
  }

  // Write GitHub Pages 404 fallback (renders app shell cleanly for unknown paths)
  fs.copyFileSync(path.join(distDir, "index.html"), path.join(distDir, "404.html"));

  // Write sitemap.xml
  const today = new Date().toISOString().slice(0, 10);
  const sitemapXml = `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
${sitemapUrls
  .map(
    (u, idx) =>
      `  <url>\n    <loc>${escapeAttr(u)}</loc>\n    <lastmod>${today}</lastmod>\n    <priority>${idx === 0 ? "1.0" : idx < 6 ? "0.8" : "0.7"}</priority>\n  </url>`
  )
  .join("\n")}
</urlset>
`;
  fs.writeFileSync(path.join(distDir, "sitemap.xml"), sitemapXml, "utf-8");

  // Clean temporary SSR bundle directory
  fs.rmSync(path.join(siteRoot, "dist-ssr"), { recursive: true, force: true });

  console.log(
    `[OK] Pre-rendered ${routes.length} static HTML pages + sitemap.xml + 404.html into site/dist.`
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
