---
name: rloct-scan-acquisition
description: Pick, download and characterise the best OCT scans of one or more participants from the Reality Labs Whole-Eye OCT dataset (rl_whole_eye_oct repo). It ranks a participant's raw scans by image quality, downloads the raw retina + anterior TIFs and waveform CSVs plus the content-matched processed files (bscans, segmentation, boundary, point cloud), fits the dispersion compensation coefficients, and writes a method + results report. Use this whenever the user asks to get, fetch, download, pull or prepare "the best scan(s)", "one/two scans per participant", "N scans on average" or "scans for these pid_hashes / the representatives list" from this dataset, or wants dispersion coefficients for newly acquired scans, even if they don't say "skill" or name the scripts.
---

# RL Whole-Eye OCT scan acquisition

This skill turns "get me the best N scans of these participants" into a reproducible run:
**plan → rank → download + pair → dispersion → report**. One script does the work:
`scan_selection/acquire_scans.py`. It builds on `rank_scans.py`, `download_best_scan.py` and
the repo-root `find_dispersion.py`. Read the script's docstring for every option.

## Why the workflow looks like this

These dataset facts shape every step. Keep them in mind when something looks odd.

- **A raw `scan_idx` is one capture of both channels.** The anterior TIF, retina TIF and two
  waveform CSVs with the same index were recorded together. So scans are ranked and chosen
  jointly, never per channel.
- **Raw and processed `scan_idx` don't correspond.** In the release, raw 019 can pair with
  processed 025. The partner is found by speckle correlation of reconstructed vs processed
  B-scans: a true pair scores ≈ 1.000, other scans of the same eye ≤ ≈ 0.6.
- **Not every raw scan has a processed partner.** For example, `6aa9bd739ab3` has 5 raw scans
  but only 2 processed. Processed data is anterior-only; there is no processed retina.
- **Sizes are large and fixed.** One raw scan (anterior + retina) is 2.69 GB; its processed
  files add about 0.22 GB.
- **Ranking a scan streams about 2.7 GB without storing it.** The zip members are
  deflate-compressed, so each file is decompressed from its start. That's why ranking defaults
  to a subset of 6 evenly spaced scans per participant.
- **Dispersion is channel-specific.**
  - Anterior a2 = −44.3, the same everywhere. It's reverse-engineered from the released
    B-scans, so re-fitting it against the matched processed scan checks both the pairing and
    the recipe.
  - Retina a2 ≈ −265 … −275, varying a little with eye length, so fit it per scan.

## Step 1: Translate the request into arguments

| The user says | Arguments |
|---|---|
| "best scan of X" | `X --scans-per-participant 1` |
| "best two scans of X and Y" | `X Y --scans-per-participant 2` |
| "~1.5 scans per participant on average" | `--expected-scans 1.5 --seed <n>`: each participant gets floor(E) or floor(E)+1 at random. The list averages E only in expectation, so report the realised mean. |
| "the representatives" / a CSV of participants | `--from-list` (defaults to `representative_selection/representatives.csv`) or `--from-list path.csv` (needs a `pid_hash` column) |
| "rank all scans" / "don't rank" | `--rank-subset 0` / `--rank-subset -1` |
| specific scan indices | use `scan_selection/download_best_scan.py PID --scans 019 012`; then fit dispersion with `find_dispersion.py` |

If the count or the participants are unclear, ask. Don't guess, because the run is expensive.

## Step 2: Check prerequisites

- **`urls.txt` in the repo root.** It holds the signed URL list from the dataset landing page and
  is git-ignored. It's needed for any download or stream; without it only `--dry-run` and
  `--local-only` work.
- **`data/_zip_index.json`**, which lists the members of every release zip.
- **Data location.** Pass `--out-dir`, or set `RLOCT_REPRESENTATIVES_DIR`; otherwise it defaults
  to `<repo>/data/representatives`. Ask the user where data should live if it isn't obvious.
  Large data may sit on another drive; on this machine it was `E:/Nam_Dataset/representatives`.
  Check free space on that drive.
- **Python** with numpy, scipy and tifffile. Run it with `-I` because the data is untrusted. With
  a conda env on Windows, put the env's `Library/bin` on PATH or numpy's MKL DLLs fail to load.

## Step 3: Dry run, then get explicit confirmation

Always run the plan first:

```bash
python scan_selection/acquire_scans.py <pids or --from-list> <count args> --dry-run
```

It reads only the index. It prints, per participant:
- the planned count;
- how many scans would be ranked;
- the GB streamed for ranking and the GB downloaded.

Show the user the totals and the target folder, and wait for a clear go-ahead before the real
run. Runs easily reach tens to hundreds of GB of traffic and storage, and the user may have
decided not to download at all. If they only want to verify data already on disk, use
`--local-only`, which fails instead of touching the network.

## Step 4: Run and monitor

- **Run in the background.** Remote ranking and downloads take minutes to hours, and the output
  is what you'll report from.
- **What the script does:**
  - reuses an existing `scan_selection/scan_quality/<pid>.csv` ranking unless `--rerank` is given;
  - skips files already present at the right size;
  - keeps raw files of candidates that turn out to have no processed partner, and moves on to the
    next candidate.
- **Don't delete anything to "clean up" without asking.** Use absolute paths, and never run
  `rm` after a `cd` that might have failed.

## Step 5: Validate the results

Check the console output and `scan_selection/acquisition_manifest.csv`:

- **Pairing:** `pair_corr` should be ≥ 0.99. Values near 0.9 are suspicious.
- **Anterior a2:** should be −44.3 ± 1, with a reference correlation of about 0.9999. If it's off,
  the pairing or the recipe is wrong for that scan; the script warns when it's > 3 away.
- **Retina a2:** typically −265 … −275. Far outside that, look at the image before trusting it:
  it could be defocus, a blink or a weak signal.
- **Counts:** fewer acquired scans than planned means candidates lacked processed partners. It's
  listed under Warnings.

## Step 6: Document the run

The script writes `scan_selection/reports/acquisition_<timestamp>.md`, or the path given with
`--report`. It contains the request, the method, a per-participant results table, dispersion
summary statistics, warnings and file locations. It's generated from what actually ran, so
don't rewrite the numbers by hand.

Then complete it yourself. Fill in the "Interpretation and notes" section. A report is only
useful to the user (often for a paper's methods) if it explains what happened:
- **Deviations from the request:** the realised vs expected mean count; participants capped by
  too few processed scans; skipped candidates and why.
- **Anomalies and checks:** pair correlations, an anterior a2 off −44.3, retina a2 outliers, and
  what you checked about them.
- **What the dispersion values imply:** e.g. retina a2 spread across participants, consistent
  with eye-length differences.

If the user keeps a running document (e.g. `representative_selection/REPRESENTATIVE_PARTICIPANTS.md`
or a methods file), link the new report from it and add a one-line summary. Finish by telling the
user:
- what was acquired;
- where the data, manifest and report are;
- any warnings, in plain words.

## Files this skill reads and writes

| Path | Role |
|---|---|
| `scan_selection/acquire_scans.py` | the orchestrator (plan, rank, download, pair, dispersion, report) |
| `scan_selection/rank_scans.py` | quality metrics and ranking → `scan_quality/<pid>.csv` |
| `scan_selection/download_best_scan.py` | download + content pairing helpers (also usable standalone) |
| `find_dispersion.py`, `reconstruct_anterior.py` | dispersion search and the anterior reconstruction recipe |
| `scan_selection/acquisition_manifest.csv` | one row per acquired scan, updated in place |
| `scan_selection/reports/` | one report per run |
| `RECONSTRUCTION_NOTES.md`, `representative_selection/REPRESENTATIVE_PARTICIPANTS.md` | background: how the recipe and the ranking were derived |
