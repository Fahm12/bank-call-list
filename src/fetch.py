"""Download the campaign data, and check it is the file the numbers were measured on.

The dataset is public under CC BY 4.0, but it is not copied into this repo:
data/manifest.json holds the URL, the SHA-256 and the row count instead.

    python -m src.fetch          # download and verify
    python -m src.fetch --check  # verify only
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "manifest.json"
TARGET = ROOT / "data" / "bank-additional" / "bank-additional-full.csv"


def main() -> None:
    entry = json.loads(MANIFEST.read_text(encoding="utf-8"))["bank-additional-full.csv"]
    if TARGET.exists():
        digest = hashlib.sha256(TARGET.read_bytes()).hexdigest()
        state = "matches" if digest == entry["sha256"] else "DOES NOT MATCH"
        print(f"{TARGET.name}: {state} the recorded hash")
        return
    if "--check" in sys.argv:
        print(f"missing: {TARGET} - run python -m src.fetch")
        return
    request = urllib.request.Request(entry["url"], headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    inner = zipfile.ZipFile(io.BytesIO(archive.read("bank-additional.zip")))
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_bytes(inner.read("bank-additional/bank-additional-full.csv"))
    digest = hashlib.sha256(TARGET.read_bytes()).hexdigest()
    print(f"fetched {TARGET.name}: "
          f"{'hash matches' if digest == entry['sha256'] else 'HASH MISMATCH - the source changed'}")


if __name__ == "__main__":
    main()
