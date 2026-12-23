"""Rank a participant's scans by image quality (anterior + retina), to pick which scan_idx to work with.

Each raw scan_idx is one simultaneous capture of both channels, so scans are ranked jointly.
Nine evenly spaced even B-scans per scan are reconstructed:
  * anterior: the reverse-engineered recipe (a2 = -44.3), kept in unclipped dB
  * retina: same steps with N = 4096 and a per-scan dispersion a2 fitted by sharpness
    (find_dispersion.py), searched in -320 .. -220.
Only even frames are used, so the bidirectional raster doesn't matter.

Metrics (per scan, median over the sampled B-scans):
  ant_snr_db   anterior signal: per-A-line peak above the image's median floor, in dB
  ant_cover    fraction of anterior A-lines whose peak is > 10 dB above the floor
  ret_snr_db   retina signal: same as ant_snr_db, on the retina image
  ret_cover    fraction of retina A-lines with a visible retina (peak > 10 dB above the floor);
               drops when the pupil vignettes the beam or the retina is obscured
  ret_sharp    depth concentration (sharpness) at the fitted a2; drops with defocus
  ret_motion   robust residual (depth bins) of the retina surface depth after fitting a smooth
               quadratic surface over (frame, A-line); rises with eye motion between B-scans
Score = mean rank over the six metrics (rank 1 = best, ties share the average rank;
ret_motion ranked low-to-high). Equal scores are broken by lower ret_motion.

Data sources (run from anywhere; paths below are relative to the repo root):
  local:   python scan_selection/rank_scans.py data/representatives/aeaa3e820aa7
  remote:  python scan_selection/rank_scans.py --remote c3ec94f00f52 [--workers 6] [--scans 000 005 010]
           streams the raw TIFs out of the release zips (urls.txt + data/_zip_index.json)
           without writing them to disk. The zip members are deflate-compressed, so every file
           is decompressed from its start: ~2.7 GB streamed per scan. --scans limits the ranking
           to a subset of raw scan indices (a ranking is then only relative to that subset).
Writes scan_selection/scan_quality/<pid>.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent          # scan_selection/
REPO = HERE.parent                              # repo root: reconstruction modules, urls.txt, data/
sys.path.insert(0, str(REPO))
from find_dispersion import depth_amplitude, sharpness  # noqa: E402
from reconstruct_anterior import A2 as ANTERIOR_A2  # noqa: E402

FRAMES = list(range(20, 250, 26))   # 20, 46, ..., 228: nine even B-scans
N_ALINES = 500
N_K = {"anterior": 6656, "retina": 4096}
FIRST_DATA = 16                      # raw BigTIFF layout: page k data at 16 + k * (data + 296)
IFD_BYTES = 296
METRICS = ["ant_snr_db", "ant_cover", "ret_snr_db", "ret_cover", "ret_sharp", "ret_motion"]
LOWER_IS_BETTER = {"ret_motion"}


def read_frames(f, channel: str, frames=FRAMES) -> list[np.ndarray]:
    """Read raw B-scans from an open, forward-seekable file holding a raw *_<channel>.tif."""
    n = N_K[channel]
    nbytes = N_ALINES * n * 2
    stride = nbytes + IFD_BYTES
    f.seek(0)
    if f.read(4) != b"II+\x00":
        raise ValueError("not a little-endian BigTIFF")
    out = []
    for k in sorted(frames):
        f.seek(FIRST_DATA + k * stride)
        a = np.frombuffer(f.read(nbytes), dtype="<u2").reshape(N_ALINES, n)
        if np.any(a % 16):   # 12-bit digitiser data is MSB-aligned: a cheap layout check
            raise ValueError(f"frame {k}: unexpected layout")
        out.append(a)
    return out


def _peak_stats(db: np.ndarray) -> tuple[float, float, np.ndarray]:
    """(median peak-above-floor dB, fraction of A-lines > 10 dB, peak depth index) for (alines, depth) dB."""
    sm = uniform_filter(db, (5, 31))
    floor = np.median(sm)
    peak = sm.max(axis=1) - floor
    return float(np.median(peak)), float(np.mean(peak > 10)), np.where(peak > 10, sm.argmax(axis=1), -1)


def anterior_metrics(raws: list[np.ndarray]) -> dict:
    snr, cov = [], []
    for r in raws:
        x = r.astype(np.float64)
        x = (x - x.mean(axis=0, keepdims=True)) * np.hanning(x.shape[1])
        db = 20 * np.log10(depth_amplitude(x, ANTERIOR_A2)[:, 30:] + 1e-9)   # unclipped, unlike the uint8 export
        s, c, _ = _peak_stats(db)
        snr.append(s)
        cov.append(c)
    return {"ant_snr_db": float(np.median(snr)), "ant_cover": float(np.median(cov))}


def retina_metrics(raws: list[np.ndarray]) -> dict:
    xs = [(r - r.mean(axis=0, keepdims=True)) * np.hanning(r.shape[1]) for r in
          (a.astype(np.float64) for a in raws)]
    probe = xs[2:7:2]
    grid = np.arange(-320, -219, 5.0)
    a2 = grid[int(np.argmax([sharpness(probe, a) for a in grid]))]
    fine = np.arange(a2 - 5, a2 + 5.01, 1.0)
    a2 = float(fine[int(np.argmax([sharpness(probe, a) for a in fine]))])
    snr, cov, depth = [], [], []
    for x in xs:
        db = 20 * np.log10(depth_amplitude(x, a2)[:, 30:] + 1e-9)
        s, c, d = _peak_stats(db)
        snr.append(s)
        cov.append(c)
        depth.append(d)
    depth = np.array(depth, dtype=np.float64)                    # (frames, alines), -1 = not visible
    fi, ai = np.nonzero(depth >= 0)
    motion = np.nan
    if len(fi) > 50:
        u, v = fi / len(xs), ai / N_ALINES
        A = np.stack([np.ones_like(u), u, v, u * u, v * v, u * v], axis=1)
        z = depth[fi, ai]
        res = z - A @ np.linalg.lstsq(A, z, rcond=None)[0]
        motion = float(np.median(np.abs(res - np.median(res))) * 1.4826)
    return {"ret_a2": a2, "ret_snr_db": float(np.median(snr)), "ret_cover": float(np.median(cov)),
            "ret_sharp": float(sharpness(xs, a2) * 1e3), "ret_motion": motion}


# ---------------------------------------------------------------- sources

def local_sources(patient_dir: Path) -> dict[str, dict[str, Path]]:
    pid = patient_dir.name
    pat = re.compile(rf"{re.escape(pid)}_(\d{{3}})_(anterior|retina)\.tif$")
    out: dict[str, dict[str, Path]] = {}
    for f in sorted(patient_dir.iterdir()):
        if m := pat.match(f.name):
            out.setdefault(m.group(1), {})[m.group(2)] = f
    return out


def remote_sources(pid: str) -> dict[str, dict[str, tuple[str, str]]]:
    from download_subset import CATEGORY_RE
    urls = {m.group(1): ln.strip() for ln in (REPO / "urls.txt").read_text().splitlines()
            if (m := CATEGORY_RE.search(ln.strip()))}
    idx = json.loads((REPO / "data" / "_zip_index.json").read_text())
    pat = re.compile(rf"{re.escape(pid)}/{re.escape(pid)}_(\d{{3}})_(anterior|retina)\.tif$")
    out: dict[str, dict[str, tuple[str, str]]] = {}
    for zname, info in idx.items():
        for member, _ in info["members"]:
            if m := pat.match(member):
                out.setdefault(m.group(1), {})[m.group(2)] = (urls[zname], member)
    return out


def load(src, channel: str) -> list[np.ndarray]:
    if isinstance(src, Path):
        with open(src, "rb") as f:
            return read_frames(f, channel)
    from download_subset import HttpRangeFile
    url, member = src
    with zipfile.ZipFile(HttpRangeFile(url)) as zf, zf.open(member) as f:
        return read_frames(f, channel)


def evaluate(scan: str, srcs: dict) -> dict:
    row = {"scan_idx": scan}
    if "anterior" in srcs:
        row.update(anterior_metrics(load(srcs["anterior"], "anterior")))
    if "retina" in srcs:
        row.update(retina_metrics(load(srcs["retina"], "retina")))
    print(f"  {scan}: " + ", ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}"
                                   for k, v in row.items() if k != "scan_idx"), flush=True)
    return row


def rank(rows: list[dict]) -> list[dict]:
    for m in METRICS:
        vals = np.array([r.get(m, np.nan) for r in rows], dtype=np.float64)
        key = np.where(np.isnan(vals), np.inf, vals if m in LOWER_IS_BETTER else -vals)
        for r, k in zip(rows, rankdata(key)):   # ties share the average rank
            r[f"rank_{m}"] = float(k)
    for r in rows:
        r["score"] = float(np.mean([r[f"rank_{m}"] for m in METRICS]))
    return sorted(rows, key=lambda r: (r["score"], r["ret_motion"]))   # tie-break: less motion


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("patient_dir", type=Path, nargs="?")
    ap.add_argument("--remote", metavar="PID", help="stream this participant's raw scans from the release")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--scans", nargs="*", help="only rank these raw scan indices, e.g. 000 005 010")
    args = ap.parse_args()
    if args.remote:
        pid, sources = args.remote, remote_sources(args.remote)
    elif args.patient_dir:
        pid, sources = args.patient_dir.name, local_sources(args.patient_dir.resolve())
    else:
        sys.exit("Give a patient_dir or --remote PID")
    if args.scans:
        sources = {s: v for s, v in sources.items() if s in set(args.scans)}
    if not sources:
        sys.exit(f"No raw scans found for {pid}")
    rank_and_save(pid, sources, args.workers)


def rank_and_save(pid: str, sources: dict, workers: int = 4) -> list[dict]:
    """Evaluate + rank the given {scan_idx: {channel: source}} and write scan_quality/<pid>.csv."""
    print(f"{pid}: ranking {len(sources)} scans on B-scans {FRAMES}")
    with ThreadPoolExecutor(workers) as ex:
        rows = list(ex.map(lambda kv: evaluate(*kv), sorted(sources.items())))
    rows = rank(rows)
    out = HERE / "scan_quality" / f"{pid}.csv"
    out.parent.mkdir(exist_ok=True)
    cols = ["scan_idx", "score", *METRICS, "ret_a2", *[f"rank_{m}" for m in METRICS]]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"\nRanking (best first), saved {out}:")
    for r in rows:
        print(f"  {r['scan_idx']}  score {r['score']:.2f}  " + "  ".join(f"{m} {r.get(m, float('nan')):.3g}" for m in METRICS))
    return rows


if __name__ == "__main__":
    main()
