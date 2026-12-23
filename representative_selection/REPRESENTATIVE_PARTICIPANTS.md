# Representative participants and scan selection

This note records an earlier, exploratory choice of three participants and of which scans
(`scan_idx`) to work with for each. All three are part of the final 35-participant selection in
`METHODS.md`: `aeaa3e820aa7` and `c3ec94f00f52` are forced into the core, and `6aa9bd739ab3` is the
high-myopia edge case. The scan-level tools now live in `../scan_selection/`.

## 1. The three participants

| | `aeaa3e820aa7` | `6aa9bd739ab3` | `c3ec94f00f52` |
|---|---|---|---|
| Role | middle-aged, no correction | young, high myope | older, hyperope |
| Age | 53 | 28 | 70 |
| IPD (mm) | 62 | 60.5 | 67 |
| Visual aid | None | Contacts | Prescription glasses |
| Rx right eye (OD) / left eye (OS) | none / none (≈ emmetropic) | −8 / −8 | +2.25 / +2.25 |
| Raw / processed scans in release | 5 / 5 | 5 / 2 | 28 / 28 |
| **Scans to use: best, second (raw `scan_idx` → processed `scan_idx`)** | **004 → 004**, 003 → 003 | **001 → 000**, 000 → 001 | **019 → 025**, 012 → 023 |

The scanned eye is the right eye, so OD is the prescription that matters. The README's
"(OS)" is a mistake: OS is the left eye. Demographics for all participants are in
`data/demographics_all.csv`, merged from the `demographics.csv` inside every release zip.

### Why these three

- **Only raw + processed participants.** The 276 raw/processed participants and the 34
  annotation participants don't overlap. `fffd3d7fd73c` is local, but it's annotation-only,
  with no raw spectra or processed data, so it can't represent raw-based work. We keep it only
  as the human-labelled example.
- **Reuse local data.** `aeaa3e820aa7` and `6aa9bd739ab3` were already downloaded. Together
  they cover a near-emmetropic eye at 53 and a high myope at 28.
- **Third participant fills the gaps.** The release's prescriptions are mostly myopic: 88 of
  115 recorded prescriptions are below 0, and only 22 are hyperopic. Age goes up to 74,
  median 37. `c3ec94f00f52` adds:
  - hyperopia: +2.25, a shorter eye;
  - older age: 70, so a smaller pupil and an ageing lens;
  - glasses;
  - a wider IPD: 67 mm.

  Across the three, prescriptions span −8 to +2.25 and ages 28 to 70. Prescription is a proxy
  for eye length, which shifts the retina's depth position, the retina dispersion
  coefficient and axial-length biometry. The dataset has no sex or ethnicity fields.
- **Disk limit.** C: had 12 GB free. All 28 scans of `c3ec94f00f52` are 82 GB, and no
  participant fits whole: the smallest is 13.9 GB. So we ranked all 28 of its scans by
  streaming them from the server without storing them, then downloaded only the best two.

## 2. How the scans were chosen

**Rank by capture, not by channel.** A raw `scan_idx` is one simultaneous capture of both
channels: anterior TIF, retina TIF and the two waveforms. So each scan gets one joint score.

**Metrics.** `scan_selection/rank_scans.py` reconstructs nine even B-scans per scan (frames 20, 46, …, 228).
Using even frames only means the back-and-forth scan pattern doesn't matter.

| Metric | Channel | What it catches |
|---|---|---|
| `ant_snr_db` | anterior | weak signal (median per-A-line peak above the noise floor, unclipped dB) |
| `ant_cover` | anterior | A-lines with no visible tissue |
| `ret_snr_db` | retina | weak retina signal (same definition as `ant_snr_db`) |
| `ret_cover` | retina | retina hidden, e.g. the pupil blocking part of the scan |
| `ret_sharp` | retina | defocus or poor dispersion (depth concentration at a per-scan fitted a₂) |
| `ret_motion` | retina | eye motion: scatter of the retina's depth position around a smooth fitted surface |

**Score.** The mean of the six ranks, lower is better. Ties share their average rank, and
equal scores are broken by lower `ret_motion`.

**Rule: the scan must have a processed match.** We want the released segmentation masks,
boundaries and point cloud for the anterior work. Raw and processed `scan_idx` don't
correspond, so every pair was matched by speckle content: our reconstruction correlates 1.000
with its true processed partner and ≤ 0.36 with any other.

## 3. Results per participant

Full tables are in `scan_selection/scan_quality/<pid>.csv`.

- **`aeaa3e820aa7`.** All 5 scans are close; scores run 2.17 to 3.67. 003 and 004 tie at
  2.17, and **004** wins the tie-break on motion (9.23 vs 9.40). Both are numbered the same in
  the processed data: 004 → 004 and 003 → 003.
- **`6aa9bd739ab3`.** The full ranking is 002, 004, 001, 000, 003. Only raw 000 and 001 have
  processed data anywhere in the release, so for joint anterior + retina work the picks are
  **001** (→ processed 000) and **000** (→ processed 001). For retina-only work, 002 scores
  slightly higher. 003 is the worst on motion (15.4).
- **`c3ec94f00f52`.** **019** scores 9.75 and **012** scores 10.75 out of 28 scans, which
  range up to 23.0. 019 has the strongest retina signal of all 28 and the second-sharpest retina. 017 is the clear
  worst, with the weakest retina signal. Fitted retina a₂ = −267. The anterior recipe also
  validates on this third participant: 95–97% of pixels bit-identical, 100% within ±1 grey
  level (`reconstruct_anterior.py --validate`).

All scans passed the authors' quality filtering, so the differences within a participant are
small: about 1–2 dB of signal. The ranking picks the cleanest scans; it doesn't separate good
from bad.

## 4. What is on disk

All three participant folders are now in `E:/Nam_Dataset/representatives/<pid>/` (moved off C:).
A 5.5 GB duplicate of `c3ec94f00f52` was re-downloaded into `data/representatives/` by mistake
while testing `download_best_scan.py`; see below.

| Participant | Raw (anterior + retina + both waveforms) | Processed (bscans, seg, boundary, point cloud) |
|---|---|---|
| `aeaa3e820aa7` | 000–004 | 000–004 |
| `6aa9bd739ab3` | 000–004 | 000, 001 (the only two in the release) |
| `c3ec94f00f52` | **012, 019 only** | **023, 025 only** (the partners of 012 and 019) |

`c3ec94f00f52` holds only its two chosen scans: 16 files, 5.5 GB. To rank its 28 scans
remotely, we downloaded segmentation, boundary, point cloud and waveform files for all 28.
That was only to try pairing by masks, which didn't separate the scans. Those extra files have
been deleted.

Reproduce (from the repo root; `DATA=E:/Nam_Dataset/representatives`):

```bash
python scan_selection/rank_scans.py $DATA/aeaa3e820aa7                       # local scans
python scan_selection/rank_scans.py --remote c3ec94f00f52 --workers 6         # streams ~2.7 GB per scan; needs urls.txt
python reconstruct_anterior.py $DATA/c3ec94f00f52 --validate                  # raw <-> processed pairing + recipe check
RLOCT_REPRESENTATIVES_DIR=$DATA python scan_selection/download_best_scan.py aeaa3e820aa7 --top 2 --local-only
```

`--remote` and any real download need `urls.txt` (the signed URL list from the landing page,
git-ignored) in the repo root; all of them read `data/_zip_index.json`. The raw <-> processed
pairs found so far are logged in `scan_selection/download_log.csv`.

## 5. Caveats

- **Motion metric.** `ret_motion` uses only nine widely spaced B-scans, and part of its value
  is the depth estimate switching between retinal layers. Treat it as a relative measure
  within a participant.
- **Coverage metrics.** Both are about 1.0 for every scan here, so they didn't affect these
  rankings. They would flag scans where the pupil blocks part of the field.
- **Acquisition condition.** The capture condition (lighting, eyelid state, repeat number) isn't
  in the release, so the chosen scans may come from different conditions for each participant.
