"""Download the best usable scan(s) of each participant: raw files + the matching processed files.

For each participant:
  1. Candidate raw scans, in order: --scans if given, else scan_selection/scan_quality/<pid>.csv
     (best first, from rank_scans.py), else every raw scan in index order (unranked).
  2. Download the candidate's raw files (anterior, retina, both waveforms) into <out-dir>/<pid>/.
     Files already present with the right size are skipped.
  3. Find its processed partner by content (raw and processed scan_idx do not correspond):
     reconstruct B-scans 60/124/180 from the raw anterior and correlate them with each processed
     *_bscans.tif: local copies first, then streamed from the release in memory (same index first,
     then nearest indices). The first processed scan with mean correlation >= 0.9 is the partner
     (true pairs score ~1.000, other scans of the same eye <= ~0.6).
  4. Download the partner's processed files (bscans, depth_segmentation, depth_boundary, point_cloud).
     If no processed scan matches, the candidate is reported and the next one is tried (its raw files
     are kept). Stops after --top usable scans.
  5. Append the result to scan_selection/download_log.csv.

Where participant folders live: --out-dir, else the RLOCT_REPRESENTATIVES_DIR environment variable,
else <repo>/data/representatives.

Needs urls.txt in the repo root for anything that is not already local; --dry-run needs only
data/_zip_index.json.

Usage (from anywhere; paths relative to the repo root):
  python scan_selection/download_best_scan.py c3ec94f00f52 --scans 019 012 --top 2
  python scan_selection/download_best_scan.py --from-list --dry-run     # all selected representatives
  python scan_selection/download_best_scan.py --from-list               # one best scan each
  python scan_selection/download_best_scan.py aeaa3e820aa7 --top 2 --local-only   # verify local data
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import os
import re
import shutil
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent          # scan_selection/
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from reconstruct_anterior import reconstruct_bscan  # noqa: E402

RAW_TYPES = ["anterior", "retina", "waveform_anterior", "waveform_retina"]
PROC_TYPES = ["bscans", "depth_segmentation", "depth_boundary", "point_cloud"]
PAIR_FRAMES = [60, 124, 180]
MIN_CORR = 0.9
REPS_CSV = REPO / "representative_selection" / "representatives.csv"
LOG = HERE / "download_log.csv"
_URLS: dict[str, str] | None = None
LOCAL_ONLY = False


def urls() -> dict[str, str]:
    global _URLS
    if LOCAL_ONLY:
        sys.exit("--local-only: a file is not available locally, refusing to download or stream it.")
    if _URLS is None:
        from download_subset import CATEGORY_RE
        f = REPO / "urls.txt"
        if not f.exists():
            sys.exit(f"{f} is needed to download or stream files: get it from the dataset landing page.")
        _URLS = {m.group(1): ln.strip() for ln in f.read_text().splitlines() if (m := CATEGORY_RE.search(ln.strip()))}
    return _URLS


def load_index() -> dict:
    """pid -> {(scan_idx, type): (zip_name, member, size)}"""
    idx = json.loads((REPO / "data" / "_zip_index.json").read_text())
    pat = re.compile(r"([0-9a-f]{12})/\1_(\d{3})_(.+)\.(tif|npy|csv)$")
    files: dict = defaultdict(dict)
    for zname, info in idx.items():
        for member, size in info["members"]:
            if m := pat.match(member):
                files[m.group(1)][(m.group(2), m.group(3))] = (zname, member, size)
    return files


def scans_with(entries: dict, types: list[str]) -> list[str]:
    return sorted({s for s, _ in entries if all((s, t) in entries for t in types)})


def download(entry, out_dir: Path) -> str:
    from download_subset import HttpRangeFile
    zname, member, size = entry
    out = out_dir / Path(member).name
    if out.exists() and out.stat().st_size == size:
        return f"present  {out.name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    with zipfile.ZipFile(HttpRangeFile(urls()[zname])) as zf, zf.open(member) as src, open(tmp, "wb") as dst:
        shutil.copyfileobj(src, dst, 4 << 20)
    tmp.replace(out)
    return f"download {out.name} ({size / 1e6:.0f} MB)"


def processed_frames(entry, out_dir: Path) -> list[np.ndarray]:
    zname, member, size = entry
    local = out_dir / Path(member).name
    if local.exists() and local.stat().st_size == size:
        src = local
    else:
        from download_subset import HttpRangeFile
        with zipfile.ZipFile(HttpRangeFile(urls()[zname])) as zf:
            src = io.BytesIO(zf.read(member))
    with tifffile.TiffFile(src) as tf:
        return [tf.pages[i].asarray().astype(np.float64).ravel() for i in PAIR_FRAMES]


def find_partner(raw_scan: str, entries: dict, out_dir: Path, exclude: set[str]) -> tuple[str | None, float]:
    with tifffile.TiffFile(out_dir / Path(entries[(raw_scan, "anterior")][1]).name) as tf:
        rec = [reconstruct_bscan(tf.pages[i].asarray()).astype(np.float64).ravel() for i in PAIR_FRAMES]
    cands = [s for s in scans_with(entries, PROC_TYPES) if s not in exclude]
    is_local = lambda s: (out_dir / Path(entries[(s, "bscans")][1]).name).exists()  # noqa: E731
    order = sorted(cands, key=lambda s: (not is_local(s), s != raw_scan, abs(int(s) - int(raw_scan)), s))
    best = (None, -1.0)
    for s in order:
        c = float(np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(rec, processed_frames(entries[(s, "bscans")], out_dir))]))
        best = max(best, (s, c), key=lambda x: x[1])
        if c >= MIN_CORR:
            return s, c
    return None, best[1]


def candidates(pid: str, entries: dict, scans: list[str] | None) -> tuple[list[str], str]:
    raw = scans_with(entries, RAW_TYPES)
    if scans:
        return [s for s in scans if s in raw], "explicit"
    ranked = HERE / "scan_quality" / f"{pid}.csv"
    if ranked.exists():
        order = [r["scan_idx"] for r in csv.DictReader(open(ranked))]
        return [s for s in order if s in raw], "ranked"
    return raw, "unranked"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pids", nargs="*")
    ap.add_argument("--from-list", action="store_true", help=f"take pids from {REPS_CSV.relative_to(REPO)}")
    ap.add_argument("--scans", nargs="*", help="explicit raw scan indices to try, in order (single pid)")
    ap.add_argument("--top", type=int, default=1, help="usable scans per participant (default 1)")
    ap.add_argument("--out-dir", type=Path,
                    default=Path(os.environ.get("RLOCT_REPRESENTATIVES_DIR", REPO / "data" / "representatives")))
    ap.add_argument("--dry-run", action="store_true", help="show what would be downloaded, no network")
    ap.add_argument("--local-only", action="store_true", help="never download or stream; fail instead")
    args = ap.parse_args()
    global LOCAL_ONLY
    LOCAL_ONLY = args.local_only
    pids = list(args.pids)
    if args.from_list:
        pids += [r["pid_hash"] for r in csv.DictReader(open(REPS_CSV))]
    if not pids:
        sys.exit("Give pids or --from-list")
    if args.scans and len(pids) > 1:
        sys.exit("--scans applies to a single participant")
    files = load_index()

    total = 0.0
    for pid in dict.fromkeys(pids):
        entries = files.get(pid, {})
        order, source = candidates(pid, entries, args.scans)
        out_dir = args.out_dir / pid
        print(f"\n{pid}: {len(order)} candidate raw scans ({source}), "
              f"{len(scans_with(entries, PROC_TYPES))} processed scans in the release")
        if args.dry_run:
            proc = scans_with(entries, PROC_TYPES)
            proc_size = sum(np.median([entries[(s, t)][2] for s in proc]) for t in PROC_TYPES) if proc else 0
            for s in order[: args.top]:
                missing = [entries[(s, t)] for t in RAW_TYPES if not (out_dir / Path(entries[(s, t)][1]).name).exists()]
                gb = (sum(e[2] for e in missing) + (proc_size if missing else 0)) / 1e9   # raw local: assume paired already
                total += gb
                print(f"  raw {s}: {len(missing)} of 4 raw files to download + matching processed scan -> ~{gb:.2f} GB")
            continue
        got, used = 0, set()
        for s in order:
            if got >= args.top:
                break
            for t in RAW_TYPES:
                print("  " + download(entries[(s, t)], out_dir), flush=True)
            partner, corr = find_partner(s, entries, out_dir, used)
            if partner is None:
                print(f"  raw {s}: no processed partner (best corr {corr:.3f}); trying the next candidate")
                continue
            print(f"  raw {s} -> processed {partner} (corr {corr:.4f})")
            for t in PROC_TYPES:
                print("  " + download(entries[(partner, t)], out_dir), flush=True)
            used.add(partner)
            got += 1
            new = not LOG.exists()
            with open(LOG, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["pid_hash", "raw_scan", "processed_scan", "corr", "candidate_source", "date"])
                w.writerow([pid, s, partner, f"{corr:.4f}", source, dt.date.today().isoformat()])
        if got < args.top:
            print(f"  only {got} usable scan(s) found")
    if args.dry_run:
        print(f"\nDry run: ~{total:.0f} GB to download into {args.out_dir}")


if __name__ == "__main__":
    main()
