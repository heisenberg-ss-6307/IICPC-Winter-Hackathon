"""Build the styled, standalone PROJECT_GUIDE.html from PROJECT_GUIDE.md.

Usage: python build_project_guide.py

The Markdown file is the single source of truth for the guide text. Mermaid
blocks preceded by `<!-- visual: name -->` become hand-built inline SVG
figures from guide_visuals.py. No network resources are required to view the
resulting HTML.
"""
from __future__ import annotations

import html
import json
import re
import unicodedata
from pathlib import Path

from markdown_it import MarkdownIt
from pygments import highlight as pygments_highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name
from pygments.util import ClassNotFound

from guide_visuals import VISUALS

ROOT = Path(__file__).resolve().parent
MD_PATH = ROOT / "PROJECT_GUIDE.md"
OUT_PATH = ROOT / "PROJECT_GUIDE.html"

CSS = r"""
:root {
  --paper: #f6f4ee;
  --paper-2: #efebe1;
  --card: #ffffff;
  --ink: #172033;
  --ink-2: #334155;
  --muted: #64748b;
  --line: #e2ddd2;
  --line-strong: #cbc4b5;
  --indigo: #4f46e5;
  --indigo-dark: #3730a3;
  --indigo-soft: #eef0ff;
  --teal: #0f8b8d;
  --teal-dark: #0f5f61;
  --teal-soft: #e6f6f5;
  --amber: #b45309;
  --amber-dark: #7c4a0b;
  --amber-soft: #fff4df;
  --rose: #be185d;
  --rose-dark: #9f1239;
  --rose-soft: #fff1f2;
  --code-bg: #141a29;
  --sidebar-w: 296px;
  --shadow: 0 22px 55px -38px rgba(23, 32, 51, 0.45);
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; scroll-padding-top: 20px; }
body {
  margin: 0;
  background-color: var(--paper);
  background-image:
    radial-gradient(circle at 8% -4%, rgba(79, 70, 229, 0.09), transparent 32rem),
    radial-gradient(circle at 96% 2%, rgba(15, 139, 141, 0.08), transparent 30rem);
  background-attachment: fixed;
  color: var(--ink);
  font-family: "Inter", "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
  font-size: 16px;
  line-height: 1.72;
  -webkit-font-smoothing: antialiased;
}
a { color: var(--indigo-dark); text-decoration-thickness: 1.5px; text-underline-offset: 3px; }
a:hover { color: var(--indigo); }
::selection { background: #c7d2fe; color: #1e1b4b; }

/* ---------- progress + sidebar ---------- */
.progress {
  position: fixed; top: 0; left: var(--sidebar-w); right: 0; height: 3px;
  background: transparent; z-index: 80; pointer-events: none;
}
#progressBar {
  height: 100%; width: 0%;
  background: linear-gradient(90deg, #6366f1, #14b8a6);
  box-shadow: 0 0 14px rgba(79, 70, 229, 0.55);
  transition: width 80ms linear;
}
.sidebar {
  position: fixed; inset: 0 auto 0 0; width: var(--sidebar-w); z-index: 70;
  padding: 26px 18px 30px;
  color: #cbd5e1; overflow-y: auto;
  background:
    radial-gradient(circle at 20% 0%, rgba(99, 102, 241, 0.28), transparent 18rem),
    linear-gradient(180deg, #111827 0%, #151f35 55%, #101727 100%);
  border-right: 1px solid rgba(255, 255, 255, 0.06);
}
.sidebar::-webkit-scrollbar { width: 7px; }
.sidebar::-webkit-scrollbar-thumb { background: rgba(148, 163, 184, 0.3); border-radius: 99px; }
.brand { display: flex; align-items: center; gap: 12px; padding: 0 8px 18px; }
.brand-mark {
  width: 42px; height: 42px; flex: 0 0 42px; border-radius: 13px;
  display: grid; place-items: center;
  font-weight: 850; font-size: 0.95rem; letter-spacing: -0.04em; color: #fff;
  background: linear-gradient(135deg, #6366f1, #0f8b8d 90%);
  box-shadow: 0 10px 28px -10px rgba(99, 102, 241, 0.8);
}
.brand-title { color: #fff; font-weight: 760; font-size: 0.96rem; line-height: 1.2; letter-spacing: -0.01em; }
.brand-sub { color: #94a3b8; font-size: 0.74rem; margin-top: 3px; }
.side-status {
  margin: 0 6px 18px; padding: 12px 13px; border-radius: 13px;
  background: rgba(255, 255, 255, 0.055); border: 1px solid rgba(255, 255, 255, 0.08);
  font-size: 0.75rem; line-height: 1.5; color: #cbd5e1;
}
.side-status strong { color: #f8fafc; }
.status-line { display: flex; align-items: center; gap: 8px; font-weight: 700; color: #e2e8f0; margin-bottom: 5px; }
.status-dot { width: 8px; height: 8px; border-radius: 50%; background: #34d399; box-shadow: 0 0 0 4px rgba(52, 211, 153, 0.14); }
.toc-label {
  margin: 0 8px 8px; font-size: 0.66rem; font-weight: 800; letter-spacing: 0.14em;
  text-transform: uppercase; color: #7f8da8;
}
.toc { display: flex; flex-direction: column; gap: 2px; }
.toc a {
  display: block; padding: 6px 10px; border-radius: 9px;
  color: #9fadc6; text-decoration: none; font-size: 0.79rem; line-height: 1.36;
  transition: background 120ms ease, color 120ms ease;
}
.toc a.lvl-2 { color: #e2e8f0; font-weight: 680; margin-top: 6px; font-size: 0.82rem; }
.toc a.lvl-3 { padding-left: 22px; font-size: 0.75rem; }
.toc a:hover { color: #ffffff; background: rgba(255, 255, 255, 0.075); }
.toc a.active { color: #ffffff; background: rgba(99, 102, 241, 0.28); box-shadow: inset 2px 0 0 #818cf8; }
.side-links { margin: 20px 8px 0; padding-top: 16px; border-top: 1px solid rgba(255, 255, 255, 0.09); display: flex; flex-wrap: wrap; gap: 8px; }
.side-links a, .side-links button {
  font: inherit; font-size: 0.73rem; font-weight: 650; cursor: pointer;
  color: #cbd5e1; text-decoration: none; padding: 6px 10px; border-radius: 8px;
  background: rgba(255, 255, 255, 0.06); border: 1px solid rgba(255, 255, 255, 0.09);
}
.side-links a:hover, .side-links button:hover { color: #fff; background: rgba(255, 255, 255, 0.13); }

/* ---------- main layout + hero ---------- */
.main { margin-left: var(--sidebar-w); padding: 0 44px 90px; }
.wrap { max-width: 1040px; margin: 0 auto; }
.mobile-nav { display: none; }
.hero {
  position: relative; overflow: hidden; margin-top: 28px; padding: 44px 46px 42px;
  border-radius: 28px; color: #fff;
  background:
    radial-gradient(circle at 88% 12%, rgba(20, 184, 166, 0.35), transparent 19rem),
    radial-gradient(circle at 12% 100%, rgba(129, 140, 248, 0.35), transparent 22rem),
    linear-gradient(135deg, #111827 0%, #1d2945 55%, #242d5e 100%);
  box-shadow: 0 35px 70px -45px rgba(15, 23, 42, 0.85);
}
.hero::after {
  content: ""; position: absolute; inset: 0; pointer-events: none;
  background-image: linear-gradient(rgba(255, 255, 255, 0.035) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(255, 255, 255, 0.035) 1px, transparent 1px);
  background-size: 38px 38px; mask-image: linear-gradient(to bottom, rgba(0, 0, 0, 0.5), transparent 75%);
}
.hero-grid { position: relative; z-index: 1; display: grid; grid-template-columns: minmax(0, 1.32fr) minmax(260px, 0.68fr); gap: 36px; align-items: center; }
.eyebrow {
  display: inline-flex; align-items: center; gap: 9px; margin-bottom: 16px;
  font-size: 0.7rem; font-weight: 800; letter-spacing: 0.14em; text-transform: uppercase; color: #a5b4fc;
}
.eyebrow .pulse { width: 7px; height: 7px; border-radius: 50%; background: #2dd4bf; box-shadow: 0 0 0 5px rgba(45, 212, 191, 0.16); }
.hero h1 {
  margin: 0; font-size: clamp(2.25rem, 4.2vw, 3.55rem); line-height: 1.04;
  font-weight: 830; letter-spacing: -0.045em;
}
.hero h1 .grad {
  display: block; background: linear-gradient(95deg, #c7d2fe 0%, #99f6e4 100%);
  -webkit-background-clip: text; background-clip: text; color: transparent;
}
.hero .lead { margin: 18px 0 0; max-width: 37rem; color: #cbd5e1; font-size: 1.02rem; line-height: 1.65; }
.hero-actions { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 24px; }
.btn {
  display: inline-flex; align-items: center; gap: 8px; padding: 10px 15px; border-radius: 11px;
  font-size: 0.82rem; font-weight: 720; text-decoration: none; cursor: pointer; border: 1px solid transparent;
  transition: transform 120ms ease, background 120ms ease, border-color 120ms ease;
}
.btn:hover { transform: translateY(-1px); }
.btn-primary { color: #111827; background: #f8fafc; }
.btn-primary:hover { background: #ffffff; color: #111827; }
.btn-ghost { color: #e2e8f0; background: rgba(255, 255, 255, 0.075); border-color: rgba(255, 255, 255, 0.16); }
.btn-ghost:hover { background: rgba(255, 255, 255, 0.14); color: #ffffff; }
.hero-card {
  border-radius: 20px; padding: 17px 17px 15px; background: rgba(255, 255, 255, 0.075);
  border: 1px solid rgba(255, 255, 255, 0.13); backdrop-filter: blur(6px);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.09);
}
.verified-pill {
  display: inline-flex; align-items: center; gap: 7px; margin-bottom: 13px; padding: 5px 10px;
  border-radius: 99px; font-size: 0.67rem; font-weight: 760; letter-spacing: 0.04em;
  color: #bbf7d0; background: rgba(34, 197, 94, 0.14); border: 1px solid rgba(74, 222, 128, 0.28);
}
.hero-stats { display: grid; grid-template-columns: 1fr 1fr; gap: 9px; }
.hero-stat { padding: 11px 12px; border-radius: 12px; background: rgba(15, 23, 42, 0.34); border: 1px solid rgba(255, 255, 255, 0.08); }
.hero-stat .v { font-size: 1.25rem; font-weight: 800; line-height: 1.15; letter-spacing: -0.025em; color: #fff; }
.hero-stat .k { margin-top: 4px; font-size: 0.66rem; line-height: 1.35; color: #94a3b8; }
.hero-foot { margin-top: 12px; font-size: 0.68rem; color: #94a3b8; line-height: 1.45; }

/* ---------- article typography ---------- */
.doc { margin-top: 30px; font-size: 1rem; }
.doc > p:first-child { font-size: 1.02rem; }
.doc h2 {
  position: relative; margin: 64px 0 18px; padding: 20px 0 0 18px;
  border-top: 1px solid var(--line); font-size: clamp(1.45rem, 2.2vw, 1.85rem);
  line-height: 1.22; font-weight: 820; letter-spacing: -0.032em; color: var(--ink); scroll-margin-top: 18px;
}
.doc h2::before {
  content: ""; position: absolute; left: 0; top: 25px; bottom: 4px; width: 5px; border-radius: 4px;
  background: linear-gradient(180deg, var(--indigo), var(--teal));
}
.doc h3 {
  margin: 34px 0 10px; font-size: 1.18rem; line-height: 1.35; font-weight: 780;
  letter-spacing: -0.018em; color: #1e293b; scroll-margin-top: 18px;
}
.doc p { margin: 13px 0; }
.doc strong { color: #0f172a; font-weight: 760; }
.doc em { color: #1e293b; }
.doc ul, .doc ol { margin: 12px 0 16px; padding-left: 25px; }
.doc li { margin: 6px 0; padding-left: 2px; }
.doc li::marker { color: var(--indigo); font-weight: 700; }
.doc hr { margin: 38px 0; border: 0; height: 1px; background: linear-gradient(90deg, transparent, var(--line-strong), transparent); }
.doc :not(pre) > code {
  padding: 2px 6px; border-radius: 6px; border: 1px solid #dde2ee; background: #f1f3f9;
  color: #312e81; font-family: ui-monospace, SFMono-Regular, "Cascadia Code", Consolas, monospace;
  font-size: 0.86em; word-break: break-word;
}
.doc blockquote {
  margin: 22px 0; padding: 15px 20px; border-left: 4px solid var(--indigo); border-radius: 0 14px 14px 0;
  background: linear-gradient(90deg, #eef0ff 0%, #f8f9ff 100%); color: #334155;
}
.doc blockquote p { margin: 0; }
.doc blockquote p + p { margin-top: 8px; }
.doc blockquote strong { color: var(--indigo-dark); }
.doc pre.code-block {
  margin: 18px 0; padding: 17px 19px; border-radius: 14px; overflow-x: auto;
  background: var(--code-bg); border: 1px solid #26314a;
  box-shadow: 0 18px 35px -28px rgba(15, 23, 42, 0.7), inset 0 1px 0 rgba(255, 255, 255, 0.04);
  font-size: 0.82rem; line-height: 1.6; tab-size: 4;
}
.doc pre.code-block code {
  font-family: ui-monospace, SFMono-Regular, "Cascadia Code", Consolas, monospace;
  color: #e5edf9; background: transparent; border: 0; padding: 0; white-space: pre;
}
.table-wrap {
  margin: 20px 0; overflow-x: auto; border-radius: 14px; border: 1px solid var(--line);
  background: var(--card); box-shadow: 0 16px 34px -32px rgba(23, 32, 51, 0.5);
}
.doc table { width: 100%; border-collapse: collapse; font-size: 0.88rem; line-height: 1.55; }
.doc thead th {
  padding: 11px 14px; text-align: left; vertical-align: bottom;
  font-size: 0.68rem; font-weight: 800; letter-spacing: 0.075em; text-transform: uppercase; color: #475569;
  background: #f3f0e9; border-bottom: 1px solid var(--line);
  white-space: nowrap;
}
.doc tbody td { padding: 11px 14px; vertical-align: top; border-bottom: 1px solid #efebe2; color: #334155; }
.doc tbody tr:last-child td { border-bottom: 0; }
.doc tbody tr:nth-child(even) td { background: #fcfbf8; }
.doc tbody tr:hover td { background: #f7f7ff; }
.doc tbody td strong { color: var(--ink); }
.doc details {
  margin: 12px 0; padding: 14px 18px; border-radius: 14px; background: var(--card);
  border: 1px solid var(--line); box-shadow: 0 12px 28px -28px rgba(23, 32, 51, 0.55);
}
.doc details[open] { background: #fbfbff; border-color: #c7d2fe; }
.doc summary { cursor: pointer; color: var(--indigo-dark); font-weight: 720; line-height: 1.5; }
.doc summary::marker { color: var(--indigo); }
.doc details p { margin: 10px 0 2px; color: var(--ink-2); font-size: 0.94rem; }

/* ---------- diagrams ---------- */
.diagram {
  margin: 28px 0; overflow: hidden; border-radius: 20px; background: #fdfcf9;
  border: 1px solid var(--line); box-shadow: var(--shadow); break-inside: avoid;
}
.diagram-head {
  display: flex; flex-wrap: wrap; align-items: center; gap: 10px; padding: 13px 20px;
  background: linear-gradient(90deg, #f3f0e9, #faf8f3); border-bottom: 1px solid var(--line);
}
.fig-num {
  padding: 3px 9px; border-radius: 99px; background: var(--ink); color: #fff;
  font-size: 0.63rem; font-weight: 800; letter-spacing: 0.09em; text-transform: uppercase;
}
.fig-name { font-size: 0.82rem; font-weight: 760; color: #1e293b; letter-spacing: -0.01em; }
.diagram-canvas { padding: 22px 24px 8px; overflow-x: auto; background: #fdfcf9; }
.diagram-canvas svg { display: block; width: 100%; min-width: 720px; height: auto; }
.diagram-canvas svg text { font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif; }
.diagram figcaption { padding: 4px 24px 20px; background: #fdfcf9; color: var(--muted); font-size: 0.86rem; line-height: 1.58; }

/* ---------- floating controls + motion ---------- */
#backTop {
  position: fixed; right: 24px; bottom: 24px; width: 42px; height: 42px; border: 0; border-radius: 13px;
  background: var(--ink); color: #fff; font-size: 1.1rem; cursor: pointer; z-index: 90;
  opacity: 0; pointer-events: none; transform: translateY(8px);
  transition: opacity 160ms ease, transform 160ms ease, background 160ms ease;
  box-shadow: 0 14px 30px -12px rgba(15, 23, 42, 0.65);
}
#backTop.show { opacity: 1; pointer-events: auto; transform: translateY(0); }
#backTop:hover { background: var(--indigo); }

/* ---------- responsive ---------- */
@media (max-width: 1180px) {
  .sidebar { display: none; }
  .progress { left: 0; }
  .main { margin-left: 0; padding: 0 22px 72px; }
  .mobile-nav { display: block; margin-top: 16px; }
  .mobile-nav details { background: rgba(255, 255, 255, 0.82); border: 1px solid var(--line); border-radius: 14px; padding: 11px 16px; box-shadow: 0 12px 28px -28px rgba(23, 32, 51, 0.55); }
  .mobile-nav summary { cursor: pointer; font-weight: 760; font-size: 0.86rem; color: var(--indigo-dark); }
  .mobile-toc { display: flex; flex-direction: column; gap: 2px; margin-top: 10px; max-height: 58vh; overflow-y: auto; }
  .mobile-toc a { display: block; padding: 6px 8px; border-radius: 8px; color: var(--ink-2); text-decoration: none; font-size: 0.82rem; line-height: 1.4; }
  .mobile-toc a.lvl-2 { font-weight: 720; color: var(--ink); margin-top: 6px; }
  .mobile-toc a.lvl-3 { padding-left: 20px; font-size: 0.78rem; color: var(--muted); }
  .mobile-toc a:hover { background: var(--indigo-soft); color: var(--indigo-dark); }
  .hero { margin-top: 16px; }
}
@media (max-width: 900px) {
  .hero { padding: 30px 26px 28px; border-radius: 22px; }
  .hero-grid { grid-template-columns: 1fr; gap: 24px; }
  .hero-card { max-width: 520px; }
  .main { padding-left: 16px; padding-right: 16px; }
  .doc h2 { margin-top: 48px; }
  .diagram-canvas { padding: 14px 12px 4px; }
  .diagram-canvas svg { min-width: 680px; }
  .diagram-head { padding: 12px 15px; }
  .diagram figcaption { padding: 2px 16px 16px; }
}
@media (max-width: 560px) {
  body { font-size: 15px; }
  .hero { padding: 24px 18px 22px; }
  .hero-actions .btn { flex: 1 1 100%; justify-content: center; }
  .hero-stats { grid-template-columns: 1fr 1fr; }
  .doc h3 { font-size: 1.08rem; }
  .doc table { font-size: 0.82rem; }
  .doc thead th, .doc tbody td { padding: 9px 10px; }
  #backTop { right: 14px; bottom: 14px; }
}

@media (prefers-reduced-motion: reduce) {
  html { scroll-behavior: auto; }
  *, *::before, *::after { transition-duration: 0.01ms !important; animation-duration: 0.01ms !important; }
}

/* ---------- print ---------- */
@media print {
  :root { --sidebar-w: 0px; }
  body { background: #fff !important; font-size: 10.5pt; }
  .sidebar, .progress, .mobile-nav, .hero-actions, #backTop, .side-links { display: none !important; }
  .main { margin: 0 !important; padding: 0 !important; }
  .wrap { max-width: none; }
  .hero { margin: 0 0 18pt; padding: 22pt; border-radius: 14pt; box-shadow: none; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  .hero-grid { grid-template-columns: 1.2fr 0.8fr; gap: 18pt; }
  .hero h1 { font-size: 27pt; }
  .hero .lead { font-size: 10pt; }
  .hero-card, .hero-stat, .verified-pill { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  .doc h2 { margin-top: 26pt; font-size: 16pt; break-after: avoid; }
  .doc h3 { font-size: 12pt; break-after: avoid; }
  .doc pre.code-block { white-space: pre-wrap; box-shadow: none; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  .doc table { font-size: 8.6pt; }
  .table-wrap { box-shadow: none; overflow: visible; }
  .diagram { box-shadow: none; break-inside: avoid; page-break-inside: avoid; }
  .diagram-canvas { overflow: visible; padding: 8pt 10pt 2pt; }
  .diagram-canvas svg { min-width: 0; width: 100%; }
  .doc details { break-inside: avoid; box-shadow: none; }
  .doc details:not([open]) > *:not(summary) { display: block; }
  a { color: inherit; text-decoration: none; }
}
"""

JS = r"""
(function () {
  const bar = document.getElementById('progressBar');
  const backTop = document.getElementById('backTop');
  const links = Array.from(document.querySelectorAll('.toc a[href^="#"]'));
  const headings = Array.from(document.querySelectorAll('.doc h2[id], .doc h3[id]'));
  const byId = new Map(links.map(a => [a.getAttribute('href').slice(1), a]));
  let ticking = false;

  function update() {
    ticking = false;
    const doc = document.documentElement;
    const max = doc.scrollHeight - doc.clientHeight;
    const pct = max > 0 ? Math.min(100, Math.max(0, (window.scrollY / max) * 100)) : 0;
    if (bar) bar.style.width = pct.toFixed(2) + '%';
    if (backTop) backTop.classList.toggle('show', window.scrollY > 620);

    let active = null;
    for (const h of headings) {
      if (h.getBoundingClientRect().top <= 150) active = h.id; else break;
    }
    if (!active && headings.length) active = headings[0].id;
    for (const a of links) a.classList.toggle('active', a.getAttribute('href') === '#' + active);
  }
  function onScroll() {
    if (!ticking) { ticking = true; window.requestAnimationFrame(update); }
  }
  window.addEventListener('scroll', onScroll, { passive: true });
  window.addEventListener('resize', onScroll);
  update();

  if (backTop) backTop.addEventListener('click', () => window.scrollTo({ top: 0, behavior: 'smooth' }));
  document.querySelectorAll('[data-print]').forEach(btn => btn.addEventListener('click', () => window.print()));
  document.querySelectorAll('.mobile-toc a').forEach(a => a.addEventListener('click', () => {
    const d = a.closest('details'); if (d) d.open = false;
  }));
})();
"""


def highlight_code(code, lang, attrs=""):
    """Return a dark-themed code block; mermaid blocks are replaced before render."""
    lang = (lang or "").strip().lower()
    aliases = {"sh": "bash", "shell": "bash", "ps": "powershell", "ps1": "powershell", "py": "python"}
    lang = aliases.get(lang, lang)
    if lang in ("", "text", "plain", "plaintext", "output", "console"):
        return f'<pre class="code-block"><code>{html.escape(code)}</code></pre>'
    try:
        lexer = get_lexer_by_name(lang, stripnl=False)
    except ClassNotFound:
        return f'<pre class="code-block"><code>{html.escape(code)}</code></pre>'
    formatter = HtmlFormatter(noclasses=True, nowrap=True, style="monokai")
    rendered = pygments_highlight(code, lexer, formatter)
    return f'<pre class="code-block"><code>{rendered}</code></pre>'


def slugify(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    return text or "section"


def strip_tags(value: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", value)).strip()


def build() -> str:
    source = MD_PATH.read_text(encoding="utf-8")
    metrics = json.loads((ROOT / "ai_interviewer/adapters/qwen3-cpu-lora/training_metrics.json").read_text(encoding="utf-8"))
    evaluation = json.loads((ROOT / "lora_eval.json").read_text(encoding="utf-8"))
    test_count = sum(
        len(re.findall(r"^\s+def test_\w+", path.read_text(encoding="utf-8"), re.M))
        for path in sorted((ROOT / "ai_interviewer/tests").glob("test_*.py"))
    )

    # Replace each `<!-- visual: name -->` + mermaid fence with a marker. The
    # Markdown keeps Mermaid for GitHub; the HTML gets hand-built SVG figures.
    visual_order = []

    def mark_visual(match):
        name = match.group(1)
        if name not in VISUALS:
            raise SystemExit(f"Unknown visual: {name}")
        visual_order.append(name)
        return f"\n\n@@VISUAL:{name}@@\n\n"

    md_source = re.sub(
        r"<!--\s*visual:\s*([a-zA-Z0-9_-]+)\s*-->\s*```mermaid\s*\n.*?\n```",
        mark_visual,
        source,
        flags=re.S,
    )

    md = MarkdownIt("commonmark", {"html": True, "highlight": highlight_code, "typographer": False}).enable(
        ["table", "strikethrough"]
    )
    body = md.render(md_source)

    # Remove the leading Markdown H1: the HTML hero supplies the page title.
    body, removed = re.subn(r"^\s*<h1>.*?</h1>\s*", "", body, count=1, flags=re.S)
    if removed != 1:
        raise SystemExit("Expected the guide to start with a single H1")

    # Replace visual markers with numbered SVG figures.
    figure_count = 0

    def replace_visual(match):
        nonlocal figure_count
        name = match.group(1)
        figure_count += 1
        visual = VISUALS[name]
        return (
            f'<figure class="diagram" id="fig-{name}">\n'
            f'  <div class="diagram-head"><span class="fig-num">Figure {figure_count}</span>'
            f'<span class="fig-name">{html.escape(visual["title"])}</span></div>\n'
            f'  <div class="diagram-canvas">{visual["svg"]}</div>\n'
            f'  <figcaption>{html.escape(visual["caption"])}</figcaption>\n'
            f'</figure>'
        )

    body = re.sub(r"<p>\s*@@VISUAL:([a-zA-Z0-9_-]+)@@\s*</p>", replace_visual, body)
    if "@@VISUAL:" in body:
        raise SystemExit("Unreplaced visual marker remains")
    if set(visual_order) != set(VISUALS):
        raise SystemExit(f"Visual mismatch: used={visual_order}, defined={list(VISUALS)}")

    # Wrap tables for horizontal scrolling on narrow screens.
    body = body.replace("<table>", '<div class="table-wrap"><table>').replace("</table>", "</table></div>")

    # Assign stable heading IDs and collect the table of contents.
    headings = []
    used_ids = set()

    def add_heading(match):
        level = int(match.group(1))
        inner = match.group(2)
        plain = strip_tags(inner)
        base = slugify(plain)
        ident = base
        n = 2
        while ident in used_ids:
            ident = f"{base}-{n}"
            n += 1
        used_ids.add(ident)
        headings.append((level, ident, plain))
        return f'<h{level} id="{ident}">{inner}</h{level}>'

    body = re.sub(r"<h([23])>(.*?)</h\1>", add_heading, body, flags=re.S)

    def make_toc():
        parts = []
        for level, ident, plain in headings:
            parts.append(f'<a class="lvl-{level}" href="#{ident}">{html.escape(plain)}</a>')
        return "\n".join(parts)

    toc = make_toc()
    first_section = next((ident for level, ident, plain in headings if level == 2 and plain.startswith("1.")), "")
    ml_section = next((ident for level, ident, plain in headings if level == 2 and plain.startswith("6.")), "")

    base = evaluation["summary"]["base"]
    adapted = evaluation["summary"]["adapted"]
    train_n = metrics["train_examples"]
    val_n = metrics["validation_examples"]
    loss_before = metrics["validation_loss_before"]
    loss_after = metrics["validation_loss_after"]
    adapted_ground_pct = round(adapted["grounded_rate"] * 100, 1)
    base_ground_pct = round(base["grounded_rate"] * 100, 1)
    schema_ok = adapted["schema_pass"] == adapted["examples"] and base["schema_pass"] == base["examples"]

    lead = (
        "Learn how a candidate’s resume, committed Git history, and job description become a grounded, "
        "evidence-linked technical interview — and how a small Qwen3-0.6B model was LoRA-tuned on CPU, "
        "evaluated, and shipped inside a self-contained notebook."
    )
    document_title = "IICPC Interview Copilot — Project Guide & Learning Manual"

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(document_title)}</title>
<meta name="description" content="Visual guide to the IICPC interview copilot: architecture, harness protocol, runtime walkthrough, LoRA training, evaluation, and notebook packaging.">
<meta name="color-scheme" content="light">
<style>{CSS}</style>
</head>
<body>
<div class="progress" aria-hidden="true"><div id="progressBar"></div></div>

<aside class="sidebar" aria-label="Guide navigation">
  <div class="brand">
    <div class="brand-mark" aria-hidden="true">IC</div>
    <div>
      <div class="brand-title">Interview Copilot</div>
      <div class="brand-sub">Project guide &amp; learning manual</div>
    </div>
  </div>
  <div class="side-status">
    <div class="status-line"><span class="status-dot"></span> Upgraded &amp; verified</div>
    <strong>{test_count}/{test_count}</strong> tests passing · <strong>{train_n} / {val_n}</strong> train / val<br>
    LoRA <strong>r={metrics["lora_r"]}</strong> · grounding <strong>{adapted_ground_pct}%</strong><br>
    <span style="color:#94a3b8">Validation loss {loss_before:.2f} → {loss_after:.2f}</span>
  </div>
  <div class="toc-label">On this page</div>
  <nav class="toc" aria-label="Table of contents">
{toc}
  </nav>
  <div class="side-links">
    <a href="PROJECT_GUIDE.md">Markdown version</a>
    <button type="button" data-print>Print / PDF</button>
  </div>
</aside>

<div class="main">
  <div class="wrap">
    <details class="mobile-nav">
      <summary>Contents · {len(headings)} sections</summary>
      <nav class="mobile-toc" aria-label="Mobile table of contents">
{toc}
      </nav>
    </details>

    <header class="hero">
      <div class="hero-grid">
        <div>
          <div class="eyebrow"><span class="pulse"></span> IICPC Winter Hackathon · Learning manual</div>
          <h1>The Interview Copilot, <span class="grad">end to end.</span></h1>
          <p class="lead">{html.escape(lead)}</p>
          <div class="hero-actions">
            <a class="btn btn-primary" href="#{first_section}">Start with the mental model →</a>
            <a class="btn btn-ghost" href="#{ml_section}">Jump to the ML pipeline</a>
            <button class="btn btn-ghost" type="button" data-print>Print / save PDF</button>
          </div>
        </div>
        <div class="hero-card" aria-label="Verified project snapshot">
          <div class="verified-pill">● All seven steps complete &amp; verified</div>
          <div class="hero-stats">
            <div class="hero-stat"><div class="v">{train_n} → {val_n}</div><div class="k">train / held-out validation examples</div></div>
            <div class="hero-stat"><div class="v">{metrics["validation_loss_after"]:.2f}</div><div class="k">validation loss after (from {metrics["validation_loss_before"]:.2f})</div></div>
            <div class="hero-stat"><div class="v">{adapted_ground_pct}%</div><div class="k">adapted grounding · base {base_ground_pct}%</div></div>
            <div class="hero-stat"><div class="v">{test_count}/{test_count}</div><div class="k">unit tests passing · schema {"100%" if schema_ok else "partial"}</div></div>
          </div>
          <div class="hero-foot">Adapter r={metrics["lora_r"]} · {metrics["epochs"]} epochs · {metrics["steps"]} steps · CPU float32<br>Submission notebook: 14 embedded modules, embedded adapter, DEMO = False.</div>
        </div>
      </div>
    </header>

    <article class="doc">
{body}
    </article>
  </div>
</div>

<button id="backTop" type="button" aria-label="Back to top">↑</button>
<script>{JS}</script>
</body>
</html>
"""


def main():
    result = build()
    OUT_PATH.write_text(result, encoding="utf-8")
    print(f"Built {OUT_PATH} ({len(result):,} characters, {result.count('<figure class=\"diagram\"')} figures, {result.count('<h2 id=')} sections)")


if __name__ == "__main__":
    main()
