"""Job titles from official national classifications, each with its ISCO-08 unit group: the evaluation set.

    python3 -m official.build --cuoc CUOC-indice-2026.xlsx --cuoc-corr corr_ac_int.xlsx --cpp cpp2010.txt \
        --out out/official/titles.jsonl

Spanish: Colombia's CUOC 2026 alphabetical index (DANE): every title "Abogado / Abogada" with a code such as
26110.001, whose first four digits are the CIUO-08 A.C. unit group; DANE's CIUO-08 A.C. to CIUO-08 table
takes it to ISCO-08 (identical codes for most groups; a group the table maps to more than one ISCO-08
group is left out). Each gendered form is its own title.
Portuguese: Portugal's CPP/2010 (INE), whose professions (2111.1 Físico) carry the ISCO-08 unit group as
their first four digits; read from the publication's text, keeping only lines that hold one code and its
title, and leaving out residual "Outros ..." entries and titles cut by the page layout.
A title whose folded form appears with two different unit groups is left out. Standard library only.
"""
import argparse
import json
import re
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

from official.snap import fold

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
SOURCES = {
    "cuoc": "DANE, Clasificación Única de Ocupaciones para Colombia (CUOC) 2026, índice alfabético; "
            "correlativa CIUO-08 A.C. vs CIUO-08",
    "cpp": "INE, Classificação Portuguesa das Profissões 2010",
}


def xlsx_rows(path, sheet_name):
    z = zipfile.ZipFile(path)
    strings = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS):
            strings.append("".join(t.text or "" for t in si.iter("{%s}t" % NS["m"])))
    names = [s.get("name") for s in ET.fromstring(z.read("xl/workbook.xml")).find("m:sheets", NS)]
    i = next(k for k, n in enumerate(names, 1) if n.strip() == sheet_name.strip())
    for r in ET.fromstring(z.read(f"xl/worksheets/sheet{i}.xml")).iter("{%s}row" % NS["m"]):
        vals = []
        for c in r.findall("m:c", NS):
            v = c.find("m:v", NS)
            if v is None:
                inline = c.find("m:is", NS)
                vals.append("".join(x.text or "" for x in inline.iter("{%s}t" % NS["m"])) if inline is not None else "")
            else:
                vals.append(strings[int(v.text)] if c.get("t") == "s" else v.text)
        yield [x.strip() for x in vals]


def ac_to_isco(corr_path):
    """CIUO-08 A.C. unit group -> ISCO-08 unit group, only where the table gives exactly one."""
    seen = defaultdict(set)
    for r in xlsx_rows(corr_path, " 08 AC vs 08 Int"):
        if len(r) >= 3 and re.fullmatch(r"\d{4}", r[0] or "") and re.fullmatch(r"\d{4}", r[2] or ""):
            seen[r[0]].add(r[2])
    return {ac: next(iter(i)) for ac, i in seen.items() if len(i) == 1}


def cuoc_titles(index_path, corr_path):
    table = ac_to_isco(corr_path)
    out = []
    for r in xlsx_rows(index_path, "Índice Alfabético"):
        if len(r) < 2 or not re.fullmatch(r"\d{5}\.\d{3}", r[0]):
            continue
        isco = table.get(r[0][:4])
        if not isco:
            continue
        for form in dict.fromkeys(p.strip() for p in r[1].split(" / ") if p.strip()):
            out.append({"title": form, "lang": "es", "isco08": isco, "source": "cuoc", "code": r[0]})
    return out


def cpp_titles(text_path):
    line = re.compile(r"^\s*(\d{4})\.(\d)\s+([^\d|]{3,90})$")
    seen = {}
    for raw in Path(text_path).read_text(encoding="utf-8").split("\n"):
        m = line.match(raw)
        if not m:
            continue
        title = re.sub(r"\s+Profissão$", "", m.group(3)).strip()
        if m.group(1)[0] == "0" or title.startswith("Outros") or re.search(r"(\s(e|de|da|do|dos|das)|,)$", title):
            continue
        seen.setdefault(f"{m.group(1)}.{m.group(2)}", title)
    return [{"title": t, "lang": "pt", "isco08": code[:4], "source": "cpp", "code": code} for code, t in seen.items()]


def build(rows):
    groups = defaultdict(set)
    for r in rows:
        groups[(r["lang"], fold(r["title"]))].add(r["isco08"])
    out, kept = [], set()
    for r in rows:
        key = (r["lang"], fold(r["title"]))
        if len(groups[key]) != 1 or key in kept or not key[1]:
            continue
        kept.add(key)
        out.append({"id": f"{r['source']}-{len(out):05d}", **r})
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--cuoc", required=True)
    p.add_argument("--cuoc-corr", required=True)
    p.add_argument("--cpp", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    rows = build(cuoc_titles(a.cuoc, a.cuoc_corr) + cpp_titles(a.cpp))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by = defaultdict(int)
    for r in rows:
        by[r["lang"]] += 1
    print(f"{len(rows)} titles ({dict(by)}), {len({r['isco08'] for r in rows})} ISCO-08 unit groups -> {a.out}")


if __name__ == "__main__":
    main()
