#!/usr/bin/env python3
"""
Download ALL data types (raw_data, processed_data, annotations) for a few
randomly chosen participants, without downloading whole batch zips.

How: the CDN supports HTTP Range requests, so each remote zip is opened as a
seekable file. Only its central directory (the file listing) is read to build
an index of pid_hash -> members; then only the selected participants' members
are streamed and extracted.

Usage:
    python download_subset.py --url-file urls.txt --output-dir ./data --num-people 3
    python download_subset.py --url-file urls.txt --output-dir ./data --pids abc123def456 ...

Stdlib only (no requests/tqdm needed).
"""

import argparse
import io
import json
import random
import re
import shutil
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

CATEGORY_RE = re.compile(r"/(rloct_(raw_data|processed_data|annotations)_\d{8}_batch_\d+\.zip)\?")
UA = {"User-Agent": "rloct-subset-downloader"}


class HttpRangeFile(io.RawIOBase):
    """Read-only seekable file over HTTP Range requests, with a read-ahead buffer."""

    def __init__(self, url, block=8 * 1024 * 1024, retries=5):
        self.url, self.block, self.retries = url, block, retries
        self.pos = 0
        self.buf_start, self.buf = 0, b""
        req = urllib.request.Request(url, method="HEAD", headers=UA)
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        else:
            self.pos = self.size + offset
        return self.pos

    def _fetch(self, start, end):  # inclusive end
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(self.url, headers={**UA, "Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                if len(data) != end - start + 1:
                    raise IOError(f"short read {len(data)} != {end - start + 1}")
                return data
            except Exception:
                if attempt == self.retries - 1:
                    raise
                time.sleep(2 ** attempt)

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        off = self.pos - self.buf_start
        if not (0 <= off and off + n <= len(self.buf)):
            fetch_len = max(n, self.block)
            end = min(self.pos + fetch_len, self.size) - 1
            self.buf_start, self.buf = self.pos, self._fetch(self.pos, end)
            off = 0
        out = self.buf[off:off + n]
        self.pos += len(out)
        return out

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def list_zip(url):
    # small block: only the tail (central directory) is needed
    f = HttpRangeFile(url, block=256 * 1024)
    with zipfile.ZipFile(f) as zf:
        return [(i.filename, i.file_size) for i in zf.infolist()]


def build_index(urls, index_path, workers):
    index = {}
    if index_path.exists():
        index = json.loads(index_path.read_text())
    todo = {name: (cat, url) for name, (cat, url) in urls.items() if name not in index}
    if todo:
        print(f"Indexing {len(todo)} zips (central directories only)...")
        done = 0
        with ThreadPoolExecutor(workers) as ex:
            futs = {ex.submit(list_zip, url): (name, cat) for name, (cat, url) in todo.items()}
            for fut in as_completed(futs):
                name, cat = futs[fut]
                done += 1
                try:
                    index[name] = {"category": cat, "members": fut.result()}
                except Exception as e:
                    print(f"  [WARN] {name}: {e}")
                if done % 50 == 0 or done == len(todo):
                    print(f"  {done}/{len(todo)}")
                    index_path.write_text(json.dumps(index))
        index_path.write_text(json.dumps(index))
    return index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url-file", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=Path("./data"))
    ap.add_argument("--num-people", type=int, default=2, help="raw+processed participants")
    ap.add_argument("--num-annot-people", type=int, default=1, help="annotation participants")
    ap.add_argument("--max-gb", type=float, default=40, help="total download budget")
    ap.add_argument("--pids", nargs="*", help="explicit pid_hashes instead of random choice")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--list-only", action="store_true", help="index + choose, but don't download")
    args = ap.parse_args()

    urls = {}
    for line in args.url_file.read_text().splitlines():
        m = CATEGORY_RE.search(line.strip())
        if m:
            urls[m.group(1)] = (m.group(2), line.strip())
    print(f"{len(urls)} zip URLs found")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    index = build_index(urls, args.output_dir / "_zip_index.json", args.workers)

    # pid -> category -> [(zipname, member, size)]
    by_pid = {}
    for zname, info in index.items():
        for member, size in info["members"]:
            if "/" not in member or member.endswith("/"):
                continue
            pid = member.split("/")[0]
            by_pid.setdefault(pid, {}).setdefault(info["category"], []).append((zname, member, size))

    # NOTE: annotation participants are a disjoint set from raw/processed ones,
    # so we pick raw+processed people and annotation people separately.
    def gb(p):
        return sum(s for c in by_pid[p].values() for *_, s in c) / 1e9

    rp = sorted(p for p, d in by_pid.items() if {"raw_data", "processed_data"} <= d.keys())
    an = sorted(p for p, d in by_pid.items() if "annotations" in d)
    print(f"{len(by_pid)} participants: {len(rp)} with raw+processed, {len(an)} with annotations")

    if args.pids:
        chosen = args.pids
    else:
        rng = random.Random(args.seed)
        per_person = args.max_gb / max(args.num_people + args.num_annot_people, 1)
        chosen = []
        for pool, n in ((rp, args.num_people), (an, args.num_annot_people)):
            pool = pool[:]
            rng.shuffle(pool)
            chosen += [p for p in pool if gb(p) <= per_person][:n]

    jobs = []
    for pid in chosen:
        total = sum(s for c in by_pid[pid].values() for *_, s in c)
        print(f"\n{pid}: {total / 1e9:.1f} GB")
        for cat in sorted(by_pid[pid]):
            files = by_pid[pid][cat]
            print(f"  {cat}: {len(files)} files, {sum(f[2] for f in files) / 1e9:.2f} GB")
            jobs += [(cat, *f) for f in files]
    grand = sum(j[3] for j in jobs)
    print(f"\nTotal to download: {len(jobs)} files, {grand / 1e9:.1f} GB")
    if args.list_only:
        return

    # demographics rows for the chosen pids (from any small zip that has them)
    def extract(job):
        cat, zname, member, size = job
        out = args.output_dir / member  # <pid_hash>/<pid_hash>_<idx>_<type>.<ext>
        if out.exists() and out.stat().st_size == size:
            return f"[SKIP] {cat}/{member}"
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".part")
        f = HttpRangeFile(urls[zname][1])
        with zipfile.ZipFile(f) as zf, zf.open(member) as src, open(tmp, "wb") as dst:
            shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
        tmp.replace(out)
        return f"[OK] {cat}/{member} ({size / 1e6:.1f} MB)"

    failed = 0
    with ThreadPoolExecutor(4) as ex:
        futs = [ex.submit(extract, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                print(f"({i}/{len(jobs)}) {fut.result()}", flush=True)
            except Exception as e:
                failed += 1
                print(f"({i}/{len(jobs)}) [FAIL] {e}", flush=True)

    # demographics: pull from each zip used, keep only chosen pids
    rows, header = {}, None
    for zname in sorted({j[1] for j in jobs}):
        with zipfile.ZipFile(HttpRangeFile(urls[zname][1], block=256 * 1024)) as zf:
            if "demographics.csv" not in zf.namelist():
                continue
            lines = zf.read("demographics.csv").decode().splitlines()
        header = lines[0]
        for ln in lines[1:]:
            if ln.split(",")[0] in chosen:
                rows[ln.split(",")[0]] = ln
    if header:
        (args.output_dir / "demographics.csv").write_text("\n".join([header, *rows.values()]) + "\n")

    print(f"\nDone. Participants: {', '.join(chosen)}. Failed: {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
