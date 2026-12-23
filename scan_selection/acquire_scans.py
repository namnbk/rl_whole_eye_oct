"""Acquire the best scan(s) of one or more participants: plan -> rank -> download + pair -> dispersion.

  1. Plan how many scans each participant gets:
       --scans-per-participant K   exactly K each (default 1)
       --expected-scans E          random count with mean E: floor(E) + Bernoulli(E - floor(E)),
                                   seeded (--seed) so it is reproducible; e.g. 1.5 -> 1 or 2 each,
                                   averaging 1.5 over the list
     A count is capped at the participant's number of processed scans (a usable scan needs a
     processed partner for its segmentation / point cloud).
  2. Rank candidate raw scans with rank_scans.py's metrics, unless scan_quality/<pid>.csv exists
     (--rerank to redo it):
       --rank-subset N   rank N evenly spaced raw scans (default 6). 0 = all; -1 = no ranking.
     Raw files already on disk are read locally; the rest are streamed from the release
     (~2.7 GB per scan, nothing stored).
  3. Walk the candidates (ranked best first, then the unranked rest in index order): download the
     raw files (anterior, retina, both waveforms), find the processed partner by speckle
     correlation, download its files (bscans, depth_segmentation, depth_boundary, point_cloud);
     stop at the planned count. Candidates without a processed partner are skipped.
  4. Fit dispersion for every acquired scan (find_dispersion.py), on B-scans 30/125/220:
       retina    a2 (and a3 with --a3) maximising depth sharpness; expected about -265 .. -275
       anterior  a2 maximising correlation with the matched processed B-scans; expected -44.3.
                 A value far from that flags a wrong pairing or a recipe mismatch.
  5. Upsert one row per acquired scan into scan_selection/acquisition_manifest.csv.
  6. Write a run report (method + results) to scan_selection/reports/acquisition_<timestamp>.md
     (or --report PATH). The agent running this should review it and add its interpretation.

Where participant folders live: --out-dir, else $RLOCT_REPRESENTATIVES_DIR, else <repo>/data/representatives.
--dry-run    plan + traffic/storage estimate from data/_zip_index.json only (no network)
--local-only never download or stream; fail instead (to verify / fit data already on disk)

Usage (from anywhere; paths relative to the repo root):
  python scan_selection/acquire_scans.py c3ec94f00f52 --scans-per-participant 2 --dry-run
  python scan_selection/acquire_scans.py --from-list --expected-scans 1.5 --seed 0 --dry-run
  python scan_selection/acquire_scans.py aeaa3e820aa7 6aa9bd739ab3 --scans-per-participant 2 --local-only
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import os
import sys
from pathlib import Path

import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
import download_best_scan as dbs  # noqa: E402
from find_dispersion import load_frames, reference_score, search, sharpness  # noqa: E402
from rank_scans import rank_and_save  # noqa: E402

MANIFEST = HERE / "acquisition_manifest.csv"
REPORTS = HERE / "reports"
DISP_FRAMES = [30, 125, 220]
GB_RAW_SCAN = (1664074016 + 1024074016) / 1e9      # anterior + retina TIFs, fixed size
MANIFEST_COLS = ["pid_hash", "raw_scan", "processed_scan", "pair_corr", "rank_position", "n_ranked",
                 "rank_score", "retina_a2", "retina_a3", "retina_sharpness", "anterior_a2",
                 "anterior_ref_corr", "data_dir", "date"]


def plan_counts(pids, files, k, expected, seed) -> dict[str, int]:
    rng = np.random.default_rng(seed)
    plan = {}
    for pid in pids:
        want = k if expected is None else math.floor(expected) + int(rng.random() < expected - math.floor(expected))
        usable = min(len(dbs.scans_with(files.get(pid, {}), dbs.PROC_TYPES)),
                     len(dbs.scans_with(files.get(pid, {}), dbs.RAW_TYPES)))
        plan[pid] = min(want, usable)
    return plan


def local_path(entry, out_dir: Path) -> Path | None:
    p = out_dir / Path(entry[1]).name
    return p if p.exists() and p.stat().st_size == entry[2] else None


def subset(raw: list[str], n: int) -> list[str]:
    if n == 0 or n >= len(raw):
        return raw
    return [raw[i] for i in sorted({int(round(x)) for x in np.linspace(0, len(raw) - 1, n)})]


def ensure_ranking(pid, entries, out_dir, n_subset, rerank, workers) -> list[str]:
    """Ranked raw scan indices (best first); ranks a subset if no ranking exists yet."""
    csv_path = HERE / "scan_quality" / f"{pid}.csv"
    if csv_path.exists() and not rerank:
        return [r["scan_idx"] for r in csv.DictReader(open(csv_path))]
    if n_subset < 0:
        return []
    raw = dbs.scans_with(entries, ["anterior", "retina"])
    sources = {}
    for s in subset(raw, n_subset):
        sources[s] = {}
        for ch in ("anterior", "retina"):
            e = entries[(s, ch)]
            sources[s][ch] = local_path(e, out_dir) or (dbs.urls()[e[0]], e[1])
    return [r["scan_idx"] for r in rank_and_save(pid, sources, workers)]


def fit_dispersion(pid, raw_scan, proc_scan, entries, out_dir, fit_a3) -> dict:
    ret = load_frames(out_dir / Path(entries[(raw_scan, "retina")][1]).name, DISP_FRAMES)
    r_a2, r_a3 = search(lambda a2, a3: sharpness(ret, a2, a3), fit_a3)
    ant = load_frames(out_dir / Path(entries[(raw_scan, "anterior")][1]).name, DISP_FRAMES)
    with tifffile.TiffFile(out_dir / Path(entries[(proc_scan, "bscans")][1]).name) as tf:
        refs = [tf.pages[i].asarray() for i in DISP_FRAMES]
    pairs = list(zip(ant, refs))
    a_a2, _ = search(lambda a2, a3: reference_score(pairs, a2, a3), False)
    return {"retina_a2": r_a2, "retina_a3": r_a3, "retina_sharpness": round(sharpness(ret, r_a2, r_a3) * 1e3, 3),
            "anterior_a2": a_a2, "anterior_ref_corr": round(reference_score(pairs, a_a2), 5)}


def upsert_manifest(rows: list[dict]) -> None:
    old = list(csv.DictReader(open(MANIFEST))) if MANIFEST.exists() else []
    keys = {(r["pid_hash"], r["raw_scan"]) for r in rows}
    merged = [r for r in old if (r["pid_hash"], r["raw_scan"]) not in keys] + rows
    with open(MANIFEST, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(merged, key=lambda r: (r["pid_hash"], r["raw_scan"])))


def write_report(path: Path, args, pids, plan, rows, warnings, mode) -> None:
    by_pid = {}
    for r in rows:
        by_pid.setdefault(r["pid_hash"], []).append(r)
    ret = np.array([float(r["retina_a2"]) for r in rows]) if rows else np.array([])
    ant = np.array([float(r["anterior_a2"]) for r in rows]) if rows else np.array([])
    cmd = "python scan_selection/acquire_scans.py " + " ".join(sys.argv[1:])
    L = [f"# Scan acquisition report ({dt.datetime.now():%Y-%m-%d %H:%M})", "",
         "## Request", "",
         f"- Participants: {len(pids)} ({', '.join(f'`{p}`' for p in pids[:10])}{' ...' if len(pids) > 10 else ''})",
         f"- Scans per participant: {mode}; planned {sum(plan.values())} scans in total",
         f"- Ranking: " + ("all raw scans" if args.rank_subset == 0 else "none (index order)" if args.rank_subset < 0
                          else f"{args.rank_subset} evenly spaced raw scans per participant") +
         " (an existing scan_quality/<pid>.csv is reused" + (", but --rerank was set)" if args.rerank else ")"),
         f"- Data directory: `{args.out_dir}`",
         f"- Command: `{cmd}`", "",
         "## Method", "",
         "1. **Count plan.** Each participant got a fixed number of scans, or with `--expected-scans E` a random count "
         "floor(E) + Bernoulli(E - floor(E)) drawn with a fixed seed, capped at the participant's number of processed scans.",
         "2. **Ranking.** Nine even B-scans (20, 46, ..., 228) of each candidate raw scan were reconstructed (anterior: "
         "a2 = -44.3; retina: per-scan a2 fitted by sharpness). Six metrics (anterior and retina signal above noise floor, "
         "anterior and retina coverage, retina sharpness, retina motion) were ranked across the participant's candidates; "
         "the score is the mean rank (ties broken by lower motion). Each raw scan_idx is one simultaneous capture of both "
         "channels, so scans are ranked jointly.",
         "3. **Download and pairing.** Candidates were taken best first, then unranked scans in index order. For each, the raw "
         "anterior and retina TIFs and both waveform CSVs were downloaded; the processed partner was identified by mean "
         "correlation of reconstructed and processed B-scans 60/124/180 (threshold 0.9; raw and processed scan_idx do not "
         "correspond), and its bscans, depth_segmentation, depth_boundary and point_cloud files were downloaded. Candidates "
         "without a processed partner were skipped.",
         "4. **Dispersion.** On B-scans 30/125/220, the quadratic coefficient a2 (phase exp(-i(a2 t^2 + a3 t^3)), "
         "t = (n-(N-1)/2)/N, after B-scan-mean subtraction and a Hann window) was found by coarse-to-fine grid search: "
         "retina by maximising depth sharpness" + (" (with a3)" if args.a3 else " (a3 = 0)") + "; anterior by maximising "
         "correlation with the matched processed B-scans (expected -44.3, which validates pairing and recipe).", "",
         "## Results", "",
         "| Participant | Planned | Acquired | Raw scan -> processed (pair corr) | Rank | Retina a2 | Anterior a2 (ref corr) |",
         "|---|---|---|---|---|---|---|"]
    for pid in pids:
        rs = by_pid.get(pid, [])
        if not rs:
            L.append(f"| `{pid}` | {plan[pid]} | 0 | - | - | - | - |")
        for i, r in enumerate(rs):
            first = i == 0
            L.append(f"| {'`' + pid + '`' if first else ''} | {plan[pid] if first else ''} | {len(rs) if first else ''} | "
                     f"{r['raw_scan']} -> {r['processed_scan']} ({r['pair_corr']}) | "
                     f"{r['rank_position'] or 'unranked'}{'/' + str(r['n_ranked']) if r['rank_position'] else ''} | "
                     f"{r['retina_a2']} | {r['anterior_a2']} ({r['anterior_ref_corr']}) |")
    L += ["", f"- Acquired {len(rows)} of {sum(plan.values())} planned scans."]
    if len(ret):
        L.append(f"- Retina a2: mean {ret.mean():.1f}, SD {ret.std():.1f}, range {ret.min():.1f} to {ret.max():.1f}.")
        L.append(f"- Anterior a2: mean {ant.mean():.1f}, range {ant.min():.1f} to {ant.max():.1f} (expected -44.3).")
    L += ["", "## Warnings", ""] + ([f"- {w}" for w in warnings] or ["- None."])
    L += ["", "## Interpretation and notes", "", "_To be completed by the person or agent who ran this: anomalies, "
          "skipped scans, deviations from the plan, and what the dispersion values imply._", "",
          "## Files", "", f"- Manifest (all acquisitions so far): `{MANIFEST.relative_to(REPO).as_posix()}`",
          "- Rankings: `scan_selection/scan_quality/<pid>.csv`", f"- Data: `{args.out_dir.as_posix()}/<pid>/`"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pids", nargs="*")
    ap.add_argument("--from-list", nargs="?", const=str(dbs.REPS_CSV), metavar="CSV",
                    help="read pid_hash column from a CSV (default: representative_selection/representatives.csv)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--scans-per-participant", type=int, default=1)
    g.add_argument("--expected-scans", type=float, help="random count per participant with this mean")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rank-subset", type=int, default=6, help="raw scans to rank per participant (0 all, -1 none)")
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--a3", action="store_true", help="also fit the cubic retina dispersion term")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-dir", type=Path,
                    default=Path(os.environ.get("RLOCT_REPRESENTATIVES_DIR", REPO / "data" / "representatives")))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--report", type=Path, help="report path (default scan_selection/reports/acquisition_<timestamp>.md)")
    args = ap.parse_args()
    dbs.LOCAL_ONLY = args.local_only

    pids = list(args.pids)
    if args.from_list:
        pids += [r["pid_hash"] for r in csv.DictReader(open(args.from_list))]
    pids = list(dict.fromkeys(pids))
    if not pids:
        sys.exit("Give pids or --from-list")
    files = dbs.load_index()
    unknown = [p for p in pids if p not in files]
    if unknown:
        sys.exit(f"Not in the release index: {unknown}")
    plan = plan_counts(pids, files, args.scans_per_participant, args.expected_scans, args.seed)
    mode = f"expected {args.expected_scans} (seed {args.seed})" if args.expected_scans is not None else f"{args.scans_per_participant} each"
    print(f"{len(pids)} participants, scans per participant: {mode} -> planned {sum(plan.values())} scans "
          f"(mean {np.mean(list(plan.values())):.2f}); data dir {args.out_dir}")

    if args.dry_run:
        rank_gb = dl_gb = 0.0
        for pid in pids:
            entries, out_dir = files[pid], args.out_dir / pid
            raw = dbs.scans_with(entries, ["anterior", "retina"])
            ranked = (HERE / "scan_quality" / f"{pid}.csv").exists() and not args.rerank
            to_rank = [] if ranked or args.rank_subset < 0 else subset(raw, args.rank_subset)
            r_gb = sum(GB_RAW_SCAN for s in to_rank if not local_path(entries[(s, "anterior")], out_dir))
            proc = dbs.scans_with(entries, dbs.PROC_TYPES)
            proc_gb = sum(np.median([entries[(s, t)][2] for s in proc]) for t in dbs.PROC_TYPES) / 1e9 if proc else 0
            local_scans = sum(1 for s in raw if local_path(entries[(s, "anterior")], out_dir))
            d_gb = max(plan[pid] - local_scans, 0) * (GB_RAW_SCAN + 0.005 + proc_gb)
            rank_gb += r_gb
            dl_gb += d_gb
            note = "ranking exists" if ranked else ("no ranking" if args.rank_subset < 0 else f"rank {len(to_rank)} of {len(raw)}")
            print(f"  {pid}: {plan[pid]} scan(s) [{len(raw)} raw, {len(proc)} processed, {local_scans} raw local] "
                  f"{note}: stream ~{r_gb:.0f} GB, download ~{d_gb:.1f} GB")
        print(f"\nDry run total: ~{rank_gb:.0f} GB streamed for ranking (not stored), ~{dl_gb:.0f} GB downloaded "
              f"(upper bound: assumes no planned scan is local yet). Pairing also streams processed B-scans "
              f"(~0.22 GB each) until a match is found.")
        return

    rows, warnings = [], []
    for pid in pids:
        if plan[pid] == 0:
            print(f"\n{pid}: nothing to acquire (no usable scans or planned count 0)")
            warnings.append(f"`{pid}`: nothing to acquire (no usable scans or planned count 0)")
            continue
        entries, out_dir = files[pid], args.out_dir / pid
        print(f"\n=== {pid}: acquiring {plan[pid]} scan(s)")
        ranked = ensure_ranking(pid, entries, out_dir, args.rank_subset, args.rerank, args.workers)
        raw_all = dbs.scans_with(entries, dbs.RAW_TYPES)
        order = [s for s in ranked if s in raw_all] + [s for s in raw_all if s not in ranked]
        scores = {r["scan_idx"]: r["score"] for r in csv.DictReader(open(HERE / "scan_quality" / f"{pid}.csv"))} \
            if ranked else {}
        got, used = 0, set()
        for s in order:
            if got >= plan[pid]:
                break
            for t in dbs.RAW_TYPES:
                print("  " + dbs.download(entries[(s, t)], out_dir), flush=True)
            partner, corr = dbs.find_partner(s, entries, out_dir, used)
            if partner is None:
                print(f"  raw {s}: no processed partner (best corr {corr:.3f}); next candidate")
                warnings.append(f"`{pid}` raw {s}: no processed partner (best corr {corr:.3f}); skipped, raw files kept")
                continue
            print(f"  raw {s} -> processed {partner} (corr {corr:.4f})")
            for t in dbs.PROC_TYPES:
                print("  " + dbs.download(entries[(partner, t)], out_dir), flush=True)
            used.add(partner)
            got += 1
            disp = fit_dispersion(pid, s, partner, entries, out_dir, args.a3)
            print(f"  dispersion: retina a2 {disp['retina_a2']} a3 {disp['retina_a3']:g} | anterior a2 {disp['anterior_a2']} "
                  f"(ref corr {disp['anterior_ref_corr']})", flush=True)
            if abs(disp["anterior_a2"] - (-44.3)) > 3:
                print("  WARNING: anterior a2 far from -44.3: check the pairing / recipe for this scan")
                warnings.append(f"`{pid}` raw {s}: anterior a2 {disp['anterior_a2']} is far from -44.3")
            rows.append({"pid_hash": pid, "raw_scan": s, "processed_scan": partner, "pair_corr": f"{corr:.4f}",
                         "rank_position": ranked.index(s) + 1 if s in ranked else "", "n_ranked": len(ranked),
                         "rank_score": scores.get(s, ""), **disp, "data_dir": str(out_dir),
                         "date": dt.date.today().isoformat()})
        if got < plan[pid]:
            print(f"  only {got} of {plan[pid]} usable scans found")
            warnings.append(f"`{pid}`: only {got} of {plan[pid]} planned scans acquired")
    report = args.report or REPORTS / f"acquisition_{dt.datetime.now():%Y%m%d_%H%M%S}.md"
    write_report(report, args, pids, plan, rows, warnings, mode)
    print(f"\nreport: {report}")
    if rows:
        upsert_manifest(rows)
        print(f"{len(rows)} scan(s) acquired; manifest: {MANIFEST}")
        for r in rows:
            print(f"  {r['pid_hash']} raw {r['raw_scan']} -> processed {r['processed_scan']} | rank {r['rank_position']}/{r['n_ranked']} "
                  f"| retina a2 {r['retina_a2']} | anterior a2 {r['anterior_a2']}")


if __name__ == "__main__":
    main()
