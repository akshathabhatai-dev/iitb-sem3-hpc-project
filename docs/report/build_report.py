"""Build the final report PDF from the part files in docs/report/src/.

Numbers sections (h2/h3), figures and tables, resolves [[id]] cross references, fills the table of
contents, list of figures and list of tables, prints the page with headless Microsoft Edge, then reads
the PDF back with pdftotext to put page numbers into the contents and lists and prints it again.

Run from the repo root:  uv run python docs/report/build_report.py
Output: docs/report/HPC_Final_Report_ResNet50_v2.pdf (version 1, single machine: HPC_Final_Report_ResNet50.pdf) (and report.html next to it).
"""
import html
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "src"  # part files, concatenated in name order
OUT_HTML = HERE / "report.html"
OUT_PDF = HERE / "HPC_Final_Report_ResNet50_v2.pdf"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
BODY_MARK = "ZQXBODYSTARTZQX"


def strip_tags(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", s))).strip()


def number(src):
    """Number headings, figures, tables; return (html, toc, figs, tabs)."""
    labels, toc, figs, tabs = {}, [], [], []
    st = {"sec": 0, "sub": 0, "app": "", "in_app": False}

    def head(m):
        level, attrs, text = m.group(1), m.group(2), m.group(3)
        hid = re.search(r'id="([^"]+)"', attrs)
        hid = hid.group(1) if hid else None
        cls = re.search(r'class="([^"]*)"', attrs)
        cls = cls.group(1) if cls else ""
        if "nonum" in cls:
            if hid and "notoc" not in cls:
                toc.append((level, "", strip_tags(text), hid))
            return m.group(0)
        if level == "2":
            st["sub"] = 0
            st["in_app"] = "appendix" in cls
            if st["in_app"]:
                st["app"] = chr(ord(st["app"]) + 1) if st["app"] else "A"
                num, shown, lab = st["app"], f"Appendix {st['app']}:", f"Appendix {st['app']}"
            else:
                st["sec"] += 1
                num = str(st["sec"])
                shown, lab = num, f"Section {num}"
        else:
            st["sub"] += 1
            num = f"{st['app'] if st['in_app'] else st['sec']}.{st['sub']}"
            shown, lab = num, f"Section {num}"
        if hid:
            labels[hid] = lab
            toc.append((level, shown, strip_tags(text), hid))
        return f'<h{level}{attrs}><span class="secnum">{shown}</span> {text}</h{level}>'

    src = re.sub(r"<h([23])((?:\s[^>]*)?)>(.*?)</h\1>", head, src, flags=re.S)

    def fig(m):
        fid, attrs, body = m.group(1), m.group(2), m.group(3)
        n = len(figs) + 1
        labels[fid] = f"Figure {n}"
        cap = re.search(r"<figcaption>(.*?)</figcaption>", body, flags=re.S)
        short = strip_tags(cap.group(1)).split(". ")[0].rstrip(".") if cap else fid
        figs.append((n, short, fid))
        body = body.replace("<figcaption>", f"<figcaption><b>Figure {n}:</b> ", 1)
        return f'<figure id="{fid}"{attrs}>{body}</figure>'

    src = re.sub(r'<figure id="([^"]+)"([^>]*)>(.*?)</figure>', fig, src, flags=re.S)

    def tab(m):
        tid, rest, cap = m.group(1), m.group(2), m.group(3)
        n = len(tabs) + 1
        labels[tid] = f"Table {n}"
        tabs.append((n, strip_tags(cap).split(". ")[0].rstrip("."), tid))
        return f'<table id="{tid}"{rest}><caption><b>Table {n}:</b> {cap}</caption>'

    src = re.sub(r'<table id="([^"]+)"([^>]*)>\s*<caption>(.*?)</caption>', tab, src, flags=re.S)

    def ref(m):
        k = m.group(1)
        if k not in labels:
            print("WARNING: unresolved reference", k, file=sys.stderr)
            return f"??{k}??"
        return f'<a href="#{k}">{labels[k]}</a>'

    src = re.sub(r"\[\[([\w-]+)\]\]", ref, src)
    return src, toc, figs, tabs


def lists(src, toc, figs, tabs, pages):
    def pg(i):
        return f'<span class="pg">{pages.get(i, "")}</span>'

    t = ['<div class="toc">']
    for level, num, text, hid in toc:
        if hid in ("contents", "lof", "lot"):
            continue
        t.append(f'<div class="toc{level}"><a href="#{hid}"><span class="tn">{num}</span>'
                 f'<span class="tt">{html.escape(text)}</span></a><span class="dots"></span>{pg(hid)}</div>')
    t.append("</div>")
    f = ['<div class="toc">'] + [
        f'<div class="lof"><a href="#{i}"><span class="tn">Figure {n}</span><span class="tt">{html.escape(s)}</span></a>'
        f'<span class="dots"></span>{pg(i)}</div>' for n, s, i in figs] + ["</div>"]
    tb = ['<div class="toc">'] + [
        f'<div class="lof"><a href="#{i}"><span class="tn">Table {n}</span><span class="tt">{html.escape(s)}</span></a>'
        f'<span class="dots"></span>{pg(i)}</div>' for n, s, i in tabs] + ["</div>"]
    return (src.replace("<!--TOC-->", "\n".join(t)).replace("<!--LOF-->", "\n".join(f))
            .replace("<!--LOT-->", "\n".join(tb)))


def render(page_html):
    OUT_HTML.write_text(page_html, encoding="utf-8")
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--run-all-compositor-stages-before-draw", "--virtual-time-budget=20000",
                    f"--print-to-pdf={OUT_PDF}", OUT_HTML.as_uri()], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def find_pages(toc, figs, tabs):
    txt = subprocess.run(["pdftotext", "-layout", str(OUT_PDF), "-"], capture_output=True,
                         text=True, encoding="utf-8", errors="replace").stdout
    pages = [re.sub(r"\s+", " ", p) for p in txt.split("\f")]
    start = next(i for i, p in enumerate(pages) if BODY_MARK in p)
    out = {}

    def locate(key, needle, from_page):
        needle = re.sub(r"\s+", " ", needle)[:38]
        for i in range(from_page, len(pages)):
            if needle in pages[i]:
                out[key] = i + 1
                return
        print("WARNING: page not found for", key, repr(needle), file=sys.stderr)

    for level, num, text, hid in toc:
        if hid in ("contents", "lof", "lot"):
            continue
        locate(hid, (num + " " + text).strip(), 0 if hid == "abstract" else start)
    for n, s, i in figs:
        locate(i, f"Figure {n}:", start)
    for n, s, i in tabs:
        locate(i, f"Table {n}:", start)
    return out, len(pages)


def main():
    src = "".join(p.read_text(encoding="utf-8") for p in sorted(SRC.glob("*.html")))
    src, toc, figs, tabs = number(src)
    pages = {}
    for _ in range(6):  # repeat until the printed page numbers match the PDF they are printed in
        render(lists(src, toc, figs, tabs, pages))
        found, n = find_pages(toc, figs, tabs)
        if found == pages:
            break
        pages = found
    else:
        print("WARNING: page numbers did not settle", file=sys.stderr)
    print(f"{OUT_PDF} ({n} pages, {len(figs)} figures, {len(tabs)} tables)")


if __name__ == "__main__":
    main()
