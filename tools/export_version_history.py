"""Export the manager version history locally to Word and offline HTML.

Uses only the Python standard library. Reads existing result summaries; never
imports Modal, reads .env, starts compute or sends document contents anywhere.
"""
import html
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
ET.register_namespace("w", W)
ET.register_namespace("r", R)


def tag(name):
    return "{" + W + "}" + name


def element(parent, name, **attrs):
    return ET.SubElement(parent, tag(name), {tag(k): str(v) for k, v in attrs.items()})


def inline_runs(parent, text, header=False):
    for fragment in re.split(r"(\*\*.*?\*\*|`[^`]+`|\n)", text):
        if not fragment:
            continue
        run = element(parent, "r")
        if fragment == "\n":
            element(run, "br")
            continue
        bold = fragment.startswith("**") and fragment.endswith("**")
        code = fragment.startswith("`") and fragment.endswith("`")
        if bold or code or header:
            props = element(run, "rPr")
            if bold or header:
                element(props, "b")
            if header:
                element(props, "color", val="FFFFFF")
            if code:
                element(props, "rFonts", ascii="Consolas", hAnsi="Consolas")
                element(props, "sz", val="18")
        value = fragment[2:-2] if bold else fragment[1:-1] if code else fragment
        node = element(run, "t")
        node.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        node.text = value


def paragraph(parent, text, style=None, list_id=None, header=False):
    p = element(parent, "p")
    if style or list_id:
        props = element(p, "pPr")
        if style:
            element(props, "pStyle", val=style)
        if list_id:
            numbering = element(props, "numPr")
            element(numbering, "ilvl", val="0")
            element(numbering, "numId", val=list_id)
    inline_runs(p, text, header)
    return p


def blocks(source):
    lines = source.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        if not line.strip():
            index += 1
            continue
        if line.startswith("|"):
            rows = []
            while index < len(lines) and lines[index].startswith("|"):
                cells = [cell.strip() for cell in lines[index].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", cell) for cell in cells):
                    rows.append(cells)
                index += 1
            yield "table", rows
            continue
        if line.startswith("#"):
            level, text = line.split(" ", 1)
            yield "heading", (len(level), text)
        elif line.startswith("- "):
            yield "bullet", line[2:]
        elif re.match(r"^\d+\. ", line):
            yield "number", re.sub(r"^\d+\. ", "", line)
        else:
            parts = [line]
            while (index + 1 < len(lines) and lines[index + 1].strip()
                   and not re.match(r"^(#|\||- |\d+\. )", lines[index + 1])):
                index += 1
                parts.append(lines[index])
            text = ""
            for part in parts:
                text += part.rstrip() + ("\n" if part.endswith("  ") else " ")
            yield "paragraph", text.rstrip()
        index += 1


def xml(node):
    return ET.tostring(node, encoding="utf-8", xml_declaration=True)


def word_document(items):
    root = ET.Element(tag("document"))
    body = element(root, "body")
    for kind, value in items:
        if kind == "heading":
            level, text = value
            paragraph(body, text, "Title" if level == 1 else "Heading" + str(level - 1))
        elif kind == "table":
            table = element(body, "tbl")
            props = element(table, "tblPr")
            element(props, "tblW", w="9906", type="dxa")
            borders = element(props, "tblBorders")
            for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
                element(borders, side, val="single", sz="4", color="CBD5E1")
            element(props, "tblLayout", type="fixed")
            margins = element(props, "tblCellMar")
            for side in ("top", "left", "bottom", "right"):
                element(margins, side, w="95", type="dxa")
            count = len(value[0])
            widths = {2: [2972, 6934], 3: [2774, 3566, 3566], 4: [2478, 2476, 2476, 2476]}[count]
            grid = element(table, "tblGrid")
            for width in widths:
                element(grid, "gridCol", w=width)
            for row_index, values in enumerate(value):
                row = element(table, "tr")
                props = element(row, "trPr")
                element(props, "cantSplit")
                if row_index == 0:
                    element(props, "tblHeader")
                for width, text in zip(widths, values):
                    cell = element(row, "tc")
                    props = element(cell, "tcPr")
                    element(props, "tcW", w=width, type="dxa")
                    if row_index == 0:
                        element(props, "shd", fill="24324A")
                    element(props, "vAlign", val="top")
                    paragraph(cell, text, "TableText", header=row_index == 0)
            paragraph(body, "", "TableSpacer")
        else:
            paragraph(body, value, "Normal", list_id="1" if kind == "bullet" else "2" if kind == "number" else None)
    section = element(body, "sectPr")
    ET.SubElement(section, tag("footerReference"), {tag("type"): "default", "{" + R + "}id": "rId4"})
    element(section, "pgSz", w="11906", h="16838")
    element(section, "pgMar", top="1000", bottom="1000", left="1000", right="1000", header="400", footer="450")
    return xml(root)


def write_word(items, path):
    styles = '''<w:styles xmlns:w="''' + W + '''"><w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/><w:sz w:val="22"/><w:color w:val="202938"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="120" w:line="276" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>
<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>
<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/><w:spacing w:after="240"/></w:pPr><w:rPr><w:b/><w:sz w:val="48"/><w:color w:val="17233A"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/><w:keepLines/><w:spacing w:before="300" w:after="140"/><w:outlineLvl w:val="0"/></w:pPr><w:rPr><w:b/><w:sz w:val="32"/><w:color w:val="243B63"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/><w:keepLines/><w:spacing w:before="220" w:after="100"/><w:outlineLvl w:val="1"/></w:pPr><w:rPr><w:b/><w:sz w:val="26"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="TableText"><w:name w:val="Table text"/><w:basedOn w:val="Normal"/><w:pPr><w:spacing w:after="60" w:line="240" w:lineRule="auto"/></w:pPr><w:rPr><w:sz w:val="19"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="TableSpacer"><w:name w:val="Table spacer"/><w:pPr><w:spacing w:after="80"/></w:pPr><w:rPr><w:sz w:val="6"/></w:rPr></w:style></w:styles>'''
    numbering = '<w:numbering xmlns:w="' + W + '">'
    for index, fmt, label in ((0, "bullet", "•"), (1, "decimal", "%1.")):
        numbering += f'<w:abstractNum w:abstractNumId="{index}"><w:multiLevelType w:val="singleLevel"/><w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="{fmt}"/><w:lvlText w:val="{label}"/><w:lvlJc w:val="left"/><w:pPr><w:tabs><w:tab w:val="num" w:pos="360"/></w:tabs><w:ind w:left="360" w:hanging="240"/></w:pPr></w:lvl></w:abstractNum>'
    numbering += '<w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num><w:num w:numId="2"><w:abstractNumId w:val="1"/></w:num></w:numbering>'
    footer = ET.Element(tag("ftr"))
    p = paragraph(footer, "Fynd Studio  |  Version history  |  Page ")
    props = ET.Element(tag("pPr"))
    p.insert(0, props)
    element(props, "jc", val="center")
    field = element(p, "fldSimple", instr="PAGE")
    inline_runs(field, "1")
    ct = '''<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>'''
    for name, content in (("document", "document.main"), ("styles", "styles"), ("numbering", "numbering"), ("footer1", "footer")):
        ct += f'<Override PartName="/word/{name}.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.{content}+xml"/>'
    ct += '</Types>'
    base = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
    package_rels = '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="' + base + 'officeDocument" Target="word/document.xml"/></Relationships>'
    document_rels = '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    for index, name, part in ((1, "styles", "styles.xml"), (2, "numbering", "numbering.xml"), (4, "footer", "footer1.xml")):
        document_rels += f'<Relationship Id="rId{index}" Type="{base}{name}" Target="{part}"/>'
    document_rels += '</Relationships>'
    with ZipFile(path, "w", ZIP_DEFLATED) as output:
        for name, data in {"[Content_Types].xml": ct, "_rels/.rels": package_rels,
                           "word/document.xml": word_document(items), "word/styles.xml": styles,
                           "word/numbering.xml": numbering, "word/footer1.xml": xml(footer),
                           "word/_rels/document.xml.rels": document_rels}.items():
            output.writestr(name, data)


def html_inline(text):
    text = html.escape(text)
    text = re.sub(r"\*\*(.*?)\*\*", r"<strong>\1</strong>", text)
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", text).replace("\n", "<br>")


def write_html(items, path):
    out = []
    list_kind = None
    for kind, value in items:
        desired = "ul" if kind == "bullet" else "ol" if kind == "number" else None
        if desired != list_kind:
            if list_kind:
                out.append("</" + list_kind + ">")
            if desired:
                out.append("<" + desired + ">")
            list_kind = desired
        if kind == "heading":
            level, text = value
            out.append(f"<h{level}>" + html_inline(text) + f"</h{level}>")
        elif kind == "table":
            out.append('<div class="table"><table><thead><tr>' + ''.join('<th>' + html_inline(cell) + '</th>' for cell in value[0]) + '</tr></thead><tbody>')
            out.extend('<tr>' + ''.join('<td>' + html_inline(cell) + '</td>' for cell in row) + '</tr>' for row in value[1:])
            out.append('</tbody></table></div>')
        else:
            out.append(('<li>' if desired else '<p>') + html_inline(value) + ('</li>' if desired else '</p>'))
    if list_kind:
        out.append('</' + list_kind + '>')
    page = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Fynd Studio Virtual Try On Version History</title><style>
body{font:16px/1.6 system-ui,sans-serif;color:#202938;background:#eef1f6;margin:0}main{max-width:1050px;background:white;margin:32px auto;padding:48px;border-radius:12px}h1{font-size:32px;line-height:1.2;color:#17233a}h2{margin-top:36px;color:#243b63;line-height:1.3}h3{margin-top:26px}p,li{max-width:90ch}li{margin-bottom:7px}.table{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;margin:18px 0}th,td{border:1px solid #cbd5e1;padding:10px 12px;text-align:left;vertical-align:top}th{background:#24324a;color:white}tbody tr:nth-child(even){background:#f5f7fa}code{font-size:.9em;overflow-wrap:anywhere}h1,h2,h3{break-after:avoid}tr{break-inside:avoid}@media(max-width:700px){main{padding:22px;margin:0;border-radius:0}}@media print{body{background:white;font-size:10.5pt}main{margin:0;padding:0;max-width:none}h1{font-size:23pt}h2{font-size:16pt}table{font-size:9pt}th{color:black;background:#e5eaf3}thead{display:table-header-group}@page{size:A4;margin:18mm}}</style><main>'''
    path.write_text(page + ''.join(out) + '</main></html>', encoding="utf-8")


def main():
    source = DOCS / "VERSION_HISTORY.md"
    items = list(blocks(source.read_text(encoding="utf-8")))
    write_word(items, DOCS / "Fynd_TryOn_Version_History.docx")
    write_html(items, DOCS / "Fynd_TryOn_Version_History.html")
    b200_path = ROOT.parent / ".local_runs/full-lower-gpu-8241bf1a5b8b4d7b962841fa3393759d/comparison-summary.json"
    review_path = ROOT / "benchmarks/h100-b200-20261126/comparison.json"
    if not b200_path.exists() or not review_path.exists():
        print("Exported Word and offline HTML; existing evidence extract retained. No private logs required for document export.")
        return
    b200 = json.loads(b200_path.read_text())
    review = json.loads(review_path.read_text())
    observed_runtime = {}
    for gpu, run in (("B200", "8241bf1a5b8b4d7b962841fa3393759d"), ("H100", "f4ee6c6c1b4a402ea7d6bfbc824c669e")):
        root = ROOT.parent / (".local_runs/full-lower-gpu-" + run)
        info = json.loads(max(root.glob("live-probe-*.json"), key=lambda path: path.stat().st_mtime).read_text())["server_info"]
        observed_runtime[gpu] = {key: info.get(key) for key in ("torch", "python", "steps", "resolution", "interpolation_factor", "compile_models")}
    evidence = {"document_date": "2026-11-27", "document_revision": "1.1",
                "version_mapping": {"V1": "normal B200", "V2": "H100", "V3": "weight experiments"},
                "version_folders": ["versions/v1_normal_b200", "versions/v2_h100", "versions/v3_weight_space"],
                "b200_saved_photo_date_ist": "2026-11-25/2026-11-26",
                "h100_phone_test_date_ist": "2026-11-26",
                "b200_saved_photo": {key: b200[key] for key in (
                    "metrics", "steady_state_saving_gib", "overall_peak_allocated_saving_mib",
                    "comparison_count", "pixel_identical_count")},
                "optimized_live_comparison": review,
                "observed_live_runtime": observed_runtime,
                "version_labels_are_git_tags": False,
                "new_gpu_or_model_execution_for_document": False}
    (DOCS / "version-history-evidence.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print("Exported Word, offline HTML and sanitized numerical evidence. No cloud calls.")


if __name__ == "__main__":
    main()
