"""23_zenodo_deposit.py - Create, upload and publish the Zenodo deposit.

Reads the API token from ~/.zenodo/zenodo.env (ZENODO_TOKEN=...).
The token is never printed. Nothing is published unless --publish is passed, so
the default run leaves a draft you can inspect in the browser first.

Usage:
  ./.venv/Scripts/python.exe -I scripts/23_zenodo_deposit.py            # draft
  ./.venv/Scripts/python.exe -I scripts/23_zenodo_deposit.py --publish  # go live
"""
import json
import os
import sys
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARCHIVE = os.path.join(ROOT, "dist", "cellgemma-audit-v1.0.0.zip")
META = os.path.join(ROOT, "dist", "zenodo.json")
TOKEN_FILE = os.path.join(os.path.expanduser("~"), ".zenodo", "zenodo.env")
API = "https://zenodo.org/api"
PUBLISH = "--publish" in sys.argv


def token():
    if os.environ.get("ZENODO_TOKEN"):
        return os.environ["ZENODO_TOKEN"].strip()
    if not os.path.exists(TOKEN_FILE):
        sys.exit("No token. Create %s containing:\n  ZENODO_TOKEN=<your token>"
                 % TOKEN_FILE)
    for line in open(TOKEN_FILE, encoding="utf8"):
        line = line.strip()
        if line.startswith("ZENODO_TOKEN"):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    sys.exit("ZENODO_TOKEN not found in %s" % TOKEN_FILE)


TOK = token()


def call(method, url, data=None, ctype="application/json", raw=None,
         length=None):
    req = urllib.request.Request(url, method=method)
    req.add_header("Authorization", "Bearer " + TOK)
    body = raw
    if data is not None:
        body = json.dumps(data).encode()
        req.add_header("Content-Type", ctype)
    elif raw is not None:
        # urllib will not stream a file object without an explicit length,
        # and silently sends an empty body if it is missing.
        req.add_header("Content-Type", "application/octet-stream")
        if length is not None:
            req.add_header("Content-Length", str(length))
    try:
        with urllib.request.urlopen(req, body) as r:
            txt = r.read().decode()
            return json.loads(txt) if txt else {}
    except urllib.error.HTTPError as e:
        detail = e.read().decode()[:600]
        sys.exit("HTTP %s on %s %s\n%s" % (e.code, method, url.split("?")[0], detail))


meta = json.load(open(META, encoding="utf8"))

# --id <n> publishes an EXISTING draft instead of creating another deposition.
EXISTING = None
for i, a in enumerate(sys.argv):
    if a == "--id" and i + 1 < len(sys.argv):
        EXISTING = sys.argv[i + 1]

if EXISTING:
    dep = call("GET", API + "/deposit/depositions/%s" % EXISTING)
    dep_id = dep["id"]
    bucket = dep["links"]["bucket"]
    files = dep.get("files", [])
    print("using existing draft %s (state=%s, %d file(s))"
          % (dep_id, dep["state"], len(files)))
    if not files:
        sys.exit("draft has no files; re-run without --id to upload")
    SKIP_UPLOAD = True
else:
    print("creating deposition...")
    dep = call("POST", API + "/deposit/depositions", data={})
    dep_id = dep["id"]
    bucket = dep["links"]["bucket"]
    print("  deposition id %s" % dep_id)
    SKIP_UPLOAD = False

if not SKIP_UPLOAD:
    print("setting metadata...")
    call("PUT", API + "/deposit/depositions/%s" % dep_id, data=meta)

if not SKIP_UPLOAD:
    size = os.path.getsize(ARCHIVE)
    print("uploading %s (%.1f MB)... this takes a few minutes"
          % (os.path.basename(ARCHIVE), size / 1e6))
    # Read into memory: urllib does not reliably stream a file object and will
    # send an empty body, which Zenodo rejects as "Empty files are not accepted".
    with open(ARCHIVE, "rb") as fh:
        payload = fh.read()
    assert len(payload) == size, "short read: %d of %d" % (len(payload), size)
    up = call("PUT", "%s/%s" % (bucket, os.path.basename(ARCHIVE)),
              raw=payload, length=size)
    got = up.get("size", 0)
    if got != size:
        sys.exit("upload size mismatch: sent %d, Zenodo recorded %d" % (size, got))
    print("  upload complete, %.1f MB confirmed by Zenodo" % (got / 1e6))
    print("  checksum: %s" % up.get("checksum", "?"))

if PUBLISH:
    print("publishing...")
    out = call("POST", API + "/deposit/depositions/%s/actions/publish" % dep_id)
    doi = out.get("doi") or out.get("metadata", {}).get("doi", "")
    concept = out.get("conceptdoi", "")
    print("\nPUBLISHED")
    print("  version DOI : %s" % doi)
    print("  concept DOI : %s" % concept)
    print("  record      : %s" % out.get("links", {}).get("record_html", ""))
    json.dump({"doi": doi, "conceptdoi": concept, "id": dep_id},
              open(os.path.join(ROOT, "dist", "zenodo_result.json"), "w"), indent=2)
else:
    print("\nDRAFT created, NOT published.")
    print("  review: https://zenodo.org/uploads/%s" % dep_id)
    print("  publish with: scripts/23_zenodo_deposit.py --publish")
