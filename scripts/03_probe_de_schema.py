"""Stage 2a probe: what is in pseudobulk_differential_expression, and can we
target our compounds without reading all 1026 remote parquet files?

Usage: python scripts/03_probe_de_schema.py <raw_dir>
"""
import json
import os
import sys

import duckdb

raw = sys.argv[1]
idx = json.load(open(os.path.join(raw, "parquet_index.json"), encoding="utf-8"))
files = idx["pseudobulk_differential_expression"]["train"]
print(f"pseudobulk DE parquet files: {len(files)}")

con = duckdb.connect()
con.execute("INSTALL httpfs; LOAD httpfs;")
con.execute("SET enable_progress_bar=false;")

first = files[0]
print(f"\n--- schema of {first.rsplit('/', 1)[-1]} ---")
for row in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{first}')").fetchall():
    print(f"  {row[0]:34s} {row[1]}")

print("\n--- 2 sample rows ---")
cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{first}')").fetchall()]
rows = con.execute(f"SELECT * FROM read_parquet('{first}') LIMIT 2").fetchall()
for r in rows:
    for c, v in zip(cols, r):
        s = str(v)
        print(f"  {c:34s} {s[:110]}{'...' if len(s) > 110 else ''}")
    print("  ---")

print(f"\nrows in this one file: {con.execute(f'SELECT count(*) FROM read_parquet(chr(39)||chr(39))'.replace('chr(39)||chr(39)', repr(first))).fetchone()[0]:,}")

# Is the data sorted/partitioned by drug? If each file covers few drugs we can
# target just the files we need instead of scanning all 1026.
drugcol = next((c for c in cols if "drug" in c.lower()), None)
if drugcol:
    for f in [files[0], files[len(files) // 2], files[-1]]:
        d = con.execute(
            f"SELECT min({drugcol}), max({drugcol}), count(DISTINCT {drugcol}) "
            f"FROM read_parquet('{f}')"
        ).fetchone()
        print(f"\n{f.rsplit('/', 1)[-1]:>14s}  distinct {drugcol}: {d[2]}")
        print(f"                min: {str(d[0])[:70]}")
        print(f"                max: {str(d[1])[:70]}")
else:
    print("\nNo drug-like column found; will need a different targeting strategy.")
