"""Stage 8 prep: Screen NCBI GEO metadata ONLY (no expression matrices downloaded)
to identify human in-vitro RNA-seq series for Quercetin, EGCG, and Sulforaphane
satisfying PREREGISTRATION.md criteria:
  (a) compound is the sole perturbation in at least one contrast
  (b) applied to a human cell line in vitro
  (c) vehicle control exists
  (d) dose is stated and lies within 0.01-50 uM
  (e) processed expression/DE supplementary table exists on GEO (not SRA-only)

Usage:
  python -I scripts/12_screen_geo.py out/geo
Writes out/geo/geo_candidates.csv
"""
from __future__ import annotations

import csv
import os
import re
import sys
import time
from pathlib import Path

if sys.platform == "win32":
    _conda_dll = os.path.join(sys.base_prefix, "Library", "bin")
    if os.path.isdir(_conda_dll):
        os.add_dll_directory(_conda_dll)
        os.environ["PATH"] = _conda_dll + os.pathsep + os.environ.get("PATH", "")

import requests

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
GEO_ACC = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi"
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "CellGemma-Audit-GEO-Screener/1.0"})

QUERIES = {
    "Quercetin": {
        "term": '("quercetin"[All Fields]) AND "Homo sapiens"[Organism] AND "Expression profiling by high throughput sequencing"[Filter] AND gse[Entry Type]',
        "seed_gse": ["GSE351741"],
    },
    "EGCG": {
        "term": '("EGCG"[All Fields] OR "epigallocatechin gallate"[All Fields] OR "epigallocatechin-3-gallate"[All Fields]) AND "Homo sapiens"[Organism] AND "Expression profiling by high throughput sequencing"[Filter] AND gse[Entry Type]',
        "seed_gse": ["GSE301803"],
    },
    "Sulforaphane": {
        "term": '("sulforaphane"[All Fields]) AND "Homo sapiens"[Organism] AND "Expression profiling by high throughput sequencing"[Filter] AND gse[Entry Type]',
        "seed_gse": [],
    },
}

EXCLUDE_TITLE_WORDS = (
    "dasatinib", "senolytic", "ochratoxin", "xenograft", "mouse", "murine",
    "rat ", "rats", "patient", "biopsy", "organoid", "co-culture",
)

TABLE_EXT_RE = re.compile(r"\.(csv|tsv|txt|tab|xlsx|xls|counts|fpkm|tpm|rsem)(\.gz)?$", re.I)
DOSE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(uM|µM|μM|nM|mM|umol/L|micromolar)\b", re.I)


def get_with_retry(url: str, params: dict, as_json: bool = False):
    for attempt in range(5):
        try:
            r = SESSION.get(url, params=params, timeout=45)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json() if as_json else r.text
        except Exception as e:
            if attempt == 4:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed GET {url}")


def esearch_gds(term: str, retmax: int = 50) -> list[str]:
    data = get_with_retry(
        f"{EUTILS}/esearch.fcgi",
        {"db": "gds", "term": term, "retmax": retmax, "retmode": "json"},
        as_json=True,
    )
    time.sleep(0.4)
    return data.get("esearchresult", {}).get("idlist", [])


def esummary_gds(ids: list[str]) -> list[dict]:
    if not ids:
        return []
    data = get_with_retry(
        f"{EUTILS}/esummary.fcgi",
        {"db": "gds", "id": ",".join(ids), "retmode": "json"},
        as_json=True,
    )
    time.sleep(0.4)
    res = data.get("result", {})
    out = []
    for uid in ids:
        item = res.get(uid)
        if item:
            out.append(item)
    return out


def parse_soft_blocks(text: str, prefix: str) -> list[dict]:
    blocks = []
    cur = None
    for line in text.splitlines():
        if line.startswith(prefix):
            if cur is not None:
                blocks.append(cur)
            cur = {"_id": line.split("=", 1)[1].strip(), "_fields": {}}
        elif cur is not None and line.startswith("!"):
            if "=" in line:
                k, v = line[1:].split("=", 1)
                k, v = k.strip(), v.strip()
                cur["_fields"].setdefault(k, []).append(v)
    if cur is not None:
        blocks.append(cur)
    return blocks


def fetch_geo_metadata(gse: str) -> dict:
    self_txt = get_with_retry(GEO_ACC, {"acc": gse, "targ": "self", "form": "text", "view": "brief"})
    time.sleep(0.4)
    gsm_txt = get_with_retry(GEO_ACC, {"acc": gse, "targ": "gsm", "form": "text", "view": "brief"})
    time.sleep(0.4)

    s_blocks = parse_soft_blocks(self_txt, "^SERIES")
    sf = s_blocks[0]["_fields"] if s_blocks else {}
    g_blocks = parse_soft_blocks(gsm_txt, "^SAMPLE")

    title = " ".join(sf.get("Series_title", []))
    summary = " ".join(sf.get("Series_summary", []))
    design = " ".join(sf.get("Series_overall_design", []))
    pub_date = " ".join(sf.get("Series_status", []) or sf.get("Series_submission_date", []))
    supps = [
        s.rsplit("/", 1)[-1]
        for s in sf.get("Series_supplementary_file", [])
        if s and s.upper() != "NONE"
    ]
    tabular_supps = [s for s in supps if TABLE_EXT_RE.search(s) and not s.lower().endswith(".tar")]

    sample_snippets = []
    for gb in g_blocks[:12]:
        gf = gb["_fields"]
        stitle = " ".join(gf.get("Sample_title", []))
        src = " ".join(gf.get("Sample_source_name_ch1", []))
        chars = "; ".join(gf.get("Sample_characteristics_ch1", []))
        sample_snippets.append(f"{gb['_id']}: {stitle} [{src}] ({chars})")

    full_blob = "\n".join([title, summary, design] + sample_snippets)
    doses_found = sorted({f"{m.group(1)} {m.group(2)}" for m in DOSE_RE.finditer(full_blob)})
    has_vehicle = bool(re.search(r"\b(DMSO|vehicle|ethanol|EtOH|mock|untreated|control|PBS)\b", full_blob, re.I))

    return {
        "gse": gse,
        "title": title,
        "pub_date": pub_date,
        "n_samples": len(g_blocks),
        "summary": summary,
        "design": design,
        "all_supps": "; ".join(supps),
        "tabular_supps": "; ".join(tabular_supps),
        "has_tabular_supp": bool(tabular_supps),
        "doses_found": "; ".join(doses_found),
        "has_vehicle_cue": has_vehicle,
        "sample_preview": " || ".join(sample_snippets[:8]),
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("out/geo")
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for compound, cfg in QUERIES.items():
        print(f"\n================ {compound} ================", flush=True)
        ids = esearch_gds(cfg["term"], retmax=50)
        summaries = esummary_gds(ids)
        print(f"esearch returned {len(ids)} GDS records.", flush=True)

        candidates = list(cfg["seed_gse"])
        seen = set(candidates)
        excluded = []
        for s in summaries:
            acc = s.get("accession", "")
            title = s.get("title", "")
            n_samp = int(s.get("n_samples", 0) or 0)
            if not acc.startswith("GSE") or acc in seen:
                continue
            low = title.lower()
            bad = [w for w in EXCLUDE_TITLE_WORDS if w in low]
            if bad:
                excluded.append((acc, title[:70], bad[0]))
                continue
            seen.add(acc)
            candidates.append(acc)

        print(f"Excluded by title filter: {len(excluded)}; inspecting top {min(12, len(candidates))} candidates...", flush=True)
        for acc, ttl, reason in excluded[:5]:
            print(f"  [excluded:{reason}] {acc}: {ttl}", flush=True)

        for gse in candidates[:12]:
            try:
                meta = fetch_geo_metadata(gse)
            except Exception as e:
                print(f"  [ERROR] {gse}: {e}", flush=True)
                continue
            meta["compound"] = compound
            all_rows.append(meta)
            tab_flag = "TAB" if meta["has_tabular_supp"] else "NO_TAB"
            veh_flag = "VEH" if meta["has_vehicle_cue"] else "no_veh"
            print(
                f"  {gse:10s} n={meta['n_samples']:3d} [{tab_flag:6s}|{veh_flag:6s}] "
                f"doses=[{meta['doses_found'] or 'none_in_brief'}]\n"
                f"    Title : {meta['title'][:110]}\n"
                f"    Supps : {meta['tabular_supps'] or meta['all_supps'][:110] or 'NONE'}\n"
                f"    Samps : {meta['sample_preview'][:220]}",
                flush=True,
            )

    out_csv = out_dir / "geo_candidates.csv"
    if all_rows:
        fields = [
            "compound", "gse", "n_samples", "pub_date", "has_tabular_supp",
            "has_vehicle_cue", "doses_found", "title", "tabular_supps",
            "all_supps", "summary", "design", "sample_preview",
        ]
        with open(out_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(all_rows)
        print(f"\nWrote {len(all_rows)} screened candidates to {out_csv}")


if __name__ == "__main__":
    main()
