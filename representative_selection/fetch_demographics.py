"""Merge the demographics.csv of every release zip into data/demographics_all.csv.

Each release zip carries a demographics.csv for the participants in that chunk. Only that small
member is read from each remote zip (HTTP range requests via download_subset.HttpRangeFile), so
the whole step transfers a few MB. Rows are de-duplicated by pid_hash.

Needs urls.txt (the signed URL list from the dataset landing page) in the repo root.

Usage (from anywhere): python representative_selection/fetch_demographics.py [--workers 16]
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from download_subset import CATEGORY_RE, HttpRangeFile  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", type=Path, default=REPO / "data" / "demographics_all.csv")
    args = ap.parse_args()
    url_file = REPO / "urls.txt"
    if not url_file.exists():
        sys.exit(f"{url_file} not found: get the URL list from the dataset landing page first.")
    urls = {m.group(1): ln.strip() for ln in url_file.read_text().splitlines()
            if (m := CATEGORY_RE.search(ln.strip()))}

    def get(item):
        name, url = item
        try:
            with zipfile.ZipFile(HttpRangeFile(url, block=256 * 1024)) as zf:
                return name, zf.read("demographics.csv").decode() if "demographics.csv" in zf.namelist() else ""
        except Exception as e:  # noqa: BLE001 - report and continue
            return name, f"ERROR {type(e).__name__}"

    rows, header, errors = {}, None, []
    with ThreadPoolExecutor(args.workers) as ex:
        for name, txt in ex.map(get, urls.items()):
            if txt.startswith("ERROR"):
                errors.append((name, txt))
                continue
            table = list(csv.reader(io.StringIO(txt)))
            if table:
                header = table[0]
                for row in table[1:]:
                    if row:
                        rows.setdefault(row[0], row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(sorted(rows.values()))
    print(f"{len(urls)} zips, {len(errors)} errors, {len(rows)} participants -> {args.out}")
    for name, err in errors[:10]:
        print(f"  {name}: {err}")


if __name__ == "__main__":
    main()
