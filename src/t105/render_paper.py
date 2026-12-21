"""Render research/paper/T105_submission.md to a print-formatted HTML and PDF.

No pandoc/LaTeX is installed; Chrome headless is available. This is a small, dependency-free
markdown subset renderer for the manuscript's constructs (headings, paragraphs, tables,
figures, lists, code fences, inline bold/italic/code).

Usage: python -m src.t105.render_paper
"""
import html
import re
import subprocess
from pathlib import Path

ROOT = Path("research/paper")
MD = ROOT / "T105_submission.md"
HTML_PATH = ROOT / "T105_submission.html"
PDF_PATH = ROOT / "T105_submission.pdf"

CSS = """
@page { size: A4; margin: 18mm 15mm 16mm 15mm;
        @bottom-center { content: counter(page); font-size: 8pt; color: #666; } }
body { font-family: "DejaVu Serif", Georgia, serif; font-size: 9.4pt; line-height: 1.36;
       color: #191919; max-width: 180mm; margin: 0 auto; }
h1 { font-size: 16pt; line-height: 1.2; margin: 0 0 4pt 0; }
h2 { font-size: 12pt; margin: 13pt 0 4pt 0; border-bottom: 0.6px solid #bbb; padding-bottom: 2pt; }
h3 { font-size: 10.2pt; margin: 10pt 0 3pt 0; }
p { margin: 0 0 5pt 0; text-align: justify; }
ul { margin: 2pt 0 6pt 16pt; padding: 0; }
li { margin: 1pt 0; }
table { border-collapse: collapse; width: 100%; margin: 5pt 0 8pt 0; font-size: 7.8pt;
        page-break-inside: avoid; }
th { border-top: 0.9px solid #444; border-bottom: 0.6px solid #444; padding: 2.5pt 3pt;
     text-align: left; background: #f4f4f4; }
td { border-bottom: 0.4px solid #ccc; padding: 2.2pt 3pt; vertical-align: top; }
tr:last-child td { border-bottom: 0.9px solid #444; }
img { max-width: 92%; height: auto; display: block; margin: 5pt auto 2pt auto; }
figure { margin: 7pt 0; page-break-inside: avoid; text-align: center; }
figcaption { font-size: 8pt; color: #333; text-align: justify; margin: 2pt 8pt 8pt 8pt; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 8.2pt; background: #f2f2f2;
       padding: 0 1.5pt; }
pre { background: #f5f5f5; border: 0.4px solid #ddd; padding: 5pt; overflow-x: hidden;
      font-size: 7.8pt; line-height: 1.25; page-break-inside: avoid; }
pre code { background: none; padding: 0; }
blockquote { margin: 4pt 12pt; color: #444; font-style: italic; }
.meta { color: #555; font-size: 9pt; margin-bottom: 8pt; }
"""


def inline(text):
    text = html.escape(text, quote=False)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", text)
    return text


def table(lines):
    rows = []
    for line in lines:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        rows.append(cells)
    if len(rows) < 2:
        return ""
    out = ["<table>"]
    header = rows[0]
    out.append("<thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in header) + "</tr></thead><tbody>")
    for row in rows[2:]:
        out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in row) + "</tr>")
    out.append("</tbody></table>")
    return "\n".join(out)


def render(md: str) -> str:
    lines = md.splitlines()
    out, para, i = [], [], 0
    caption_next = False

    def flush_para():
        nonlocal para, caption_next
        if not para:
            return
        text = " ".join(para).strip()
        if caption_next:
            out.append(f"<figcaption>{inline(text)}</figcaption></figure>")
            caption_next = False
        else:
            out.append(f"<p>{inline(text)}</p>")
        para = []

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            flush_para()
            i += 1
            continue
        if stripped.startswith("```"):
            flush_para()
            code = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            i += 1
            out.append("<pre><code>" + html.escape("\n".join(code)) + "</code></pre>")
            continue
        if stripped.startswith("|"):
            flush_para()
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i])
                i += 1
            out.append(table(block))
            continue
        image = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", stripped)
        if image:
            flush_para()
            alt, src = image.group(1), image.group(2)
            out.append(f'<figure><img src="{src}" alt="{html.escape(alt)}">')
            caption_next = True
            i += 1
            continue
        if stripped.startswith("#"):
            flush_para()
            level = len(stripped) - len(stripped.lstrip("#"))
            out.append(f"<h{level}>{inline(stripped[level:].strip())}</h{level}>")
            i += 1
            continue
        if stripped.startswith("- "):
            flush_para()
            items = []
            while i < len(lines) and lines[i].strip().startswith("- "):
                items.append(lines[i].strip()[2:])
                i += 1
            out.append("<ul>" + "".join(f"<li>{inline(x)}</li>" for x in items) + "</ul>")
            continue
        if stripped.startswith(">"):
            flush_para()
            quote = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                quote.append(lines[i].strip()[1:].strip())
                i += 1
            out.append(f"<blockquote>{inline(' '.join(quote))}</blockquote>")
            continue
        para.append(stripped)
        i += 1
    flush_para()
    if caption_next:
        out.append("</figure>")
    return "\n".join(out)


def main():
    md = MD.read_text()
    body = render(md)
    page = f"""<!doctype html><html><head><meta charset="utf-8">
<title>What Would Change the Answer?</title><style>{CSS}</style></head>
<body>{body}</body></html>"""
    HTML_PATH.write_text(page)
    subprocess.run([
        "google-chrome", "--headless=new", "--disable-gpu", "--no-sandbox",
        f"--print-to-pdf={PDF_PATH}", "--no-pdf-header-footer",
        HTML_PATH.resolve().as_uri(),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("wrote", HTML_PATH, PDF_PATH)


if __name__ == "__main__":
    main()