"""Render the analysis-terms glossary (tools/glossary_terms.py) to docs/analysis_terms_glossary.md and .pdf.

    uv run python -m tools.glossary            # both
    uv run python -m tools.glossary --no-pdf   # Markdown only

The PDF is printed from an HTML page by headless Microsoft Edge (or Chrome); without a browser only the
Markdown is written.
"""
import argparse
import re
import shutil
import subprocess
import tempfile
from datetime import date
from pathlib import Path

from tools.glossary_terms import SECTIONS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "analysis_terms_glossary"
SUBTITLE = ("Every metric, setting and label used in the stage analysis PDFs, ResNet-50 on Food-101, "
            "RTX 4060 Laptop. {n} terms. Generated {d} by <code>uv run python -m tools.glossary</code>.")
BETTER = ("<b>Better when:</b> <span class=\"b hi\">Higher</span> or <span class=\"b lo\">Lower</span> is better for "
          "speed or quality. Grey labels: <b>Depends</b> (read with other metrics), <b>Setting</b> (a config choice, "
          "not a result), <b>n/a</b> (a label or definition).")
RULES = ("<b>Two rules apply throughout.</b> (1) Only the timing suite measures speed; profiles (nsys, ncu) explain "
         "it. (2) Utilisation and occupancy describe <i>how</i> a kernel runs; elapsed time decides whether it is "
         "faster. A high percentage is good only if it is the useful kind of work.")

CSS = """
@page { size: A4 landscape; margin: 11mm 11mm 12mm 11mm; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: "Segoe UI", system-ui, sans-serif; font-size: 8.6pt; line-height: 1.35; color:#0b0b0b; margin:0; background:#fff; }
h1 { font-size: 18pt; margin: 0 0 2pt; }
.sub { color:#52514e; margin:0 0 8pt; font-size:9.4pt; }
h2 { font-size: 12pt; margin: 12pt 0 3pt; padding-top: 3pt; border-top: 1.5px solid #0b0b0b; break-after: avoid; }
p.intro { margin: 0 0 4pt; color:#52514e; break-after: avoid; }
table { border-collapse: collapse; width: 100%; table-layout: fixed; margin-bottom: 6pt; }
tr { break-inside: avoid; }
th { background:#f3f2ee; text-align:left; font-weight:600; padding:3pt 5pt; border-bottom:1px solid #d9d8d3; }
td { padding: 2.6pt 5pt; border-bottom: 1px solid #e6e5e0; vertical-align: top; }
td.t { font-weight: 600; }
code { font-family: Consolas, monospace; font-size: 8pt; background:#f3f2ee; padding:0 2pt; border-radius:2px; }
.b { display:inline-block; padding:0 5pt; border-radius:3px; font-size:7.8pt; font-weight:600; }
.hi { background:#e3f3e6; color:#0f6b1c; }
.lo { background:#e6effb; color:#1d5aa6; }
.dep { background:#efeeea; color:#52514e; }
.key { background:#fdf3ee; border-left:3px solid #eb6834; padding:6pt 9pt; margin: 4pt 0 6pt; }
.key p { margin: 0 0 3pt; } .key p:last-child { margin:0; }
"""
COLS = "<colgroup>" + "".join(f'<col style="width:{w}%">' for w in (17, 22, 21, 9, 31)) + "</colgroup>"
HEAD = ("Term", "Full form", "What it measures", "Better when", "Short explanation / example")


def n_terms() -> int:
    return sum(len(rows) for _, _, rows in SECTIONS)


def to_md(s: str) -> str:
    s = s.replace("<code>", "`").replace("</code>", "`")
    s = re.sub(r"<sup>(.*?)</sup>", r"^\1", s)
    s = re.sub(r"<i>(.*?)</i>", r"*\1*", s)
    s = re.sub(r"<b>(.*?)</b>", r"**\1**", s)
    return re.sub(r"<[^>]+>", "", s)


def cell(s: str) -> str:
    return to_md(s).replace("|", "\\|")


def render_md() -> str:
    today = date.today().isoformat()
    out = ["# Analysis Terms Glossary", "", to_md(SUBTITLE.format(n=n_terms(), d=today)) +
           " PDF version: `analysis_terms_glossary.pdf`.", "",
           "**Better when:** *Higher* or *Lower* is better for speed or quality. *Depends*: read with other metrics. "
           "*Setting*: a config choice, not a result. *n/a*: a label or definition.", "", to_md(RULES), "",
           "## Contents", ""]
    for title, _, _ in SECTIONS:
        anchor = re.sub(r"[^a-z0-9 -]", "", title.lower()).replace(" ", "-")
        out.append(f"- [{title}](#{anchor})")
    for title, intro, rows in SECTIONS:
        out += ["", f"## {title}", ""]
        if intro:
            out += [to_md(intro), ""]
        out += ["| " + " | ".join(HEAD) + " |", "|---|---|---|---|---|"]
        out += [f"| **{cell(t)}** | {cell(f)} | {cell(m)} | {cell(b)} | {cell(e)} |" for t, f, m, b, e in rows]
    return "\n".join(out) + "\n"


def render_html() -> str:
    body = []
    for title, intro, rows in SECTIONS:
        body.append(f"<h2>{title}</h2>")
        if intro:
            body.append(f'<p class="intro">{intro}</p>')
        body.append(f"<table>{COLS}<tr>" + "".join(f"<th>{h}</th>" for h in HEAD) + "</tr>")
        for t, f, m, b, e in rows:
            cls = {"Higher": "hi", "Lower": "lo"}.get(b, "dep")
            body.append(f'<tr><td class="t">{t}</td><td>{f}</td><td>{m}</td>'
                        f'<td><span class="b {cls}">{b}</span></td><td>{e}</td></tr>')
        body.append("</table>")
    sub = SUBTITLE.format(n=n_terms(), d=date.today().isoformat())
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Analysis Terms Glossary</title>'
            f"<style>{CSS}</style></head><body><h1>Analysis Terms Glossary</h1><p class=\"sub\">{sub}</p>"
            f'<div class="key"><p>{BETTER}</p><p>{RULES}</p></div>{"".join(body)}</body></html>')


def find_browser() -> str | None:
    for name in ("msedge", "chrome"):
        if p := shutil.which(name):
            return p
    for p in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe"):
        if Path(p).exists():
            return p
    return None


def print_pdf(html: str, pdf: Path) -> bool:
    browser = find_browser()
    if not browser:
        print("no Edge/Chrome found: PDF skipped")
        return False
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "glossary.html"
        page.write_text(html, encoding="utf-8")
        subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={pdf}", page.as_uri()], check=True, capture_output=True, timeout=180)
    return pdf.exists()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-pdf", action="store_true", help="write only the Markdown")
    args = ap.parse_args()
    md = OUT.with_suffix(".md")
    md.write_text(render_md(), encoding="utf-8")
    print(f"wrote {md.relative_to(ROOT)} ({n_terms()} terms)")
    if not args.no_pdf and print_pdf(render_html(), OUT.with_suffix(".pdf")):
        print(f"wrote {OUT.with_suffix('.pdf').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
