"""Reconstruct processed anterior B-scans (``*_bscans.tif``) from raw spectra (``*_anterior.tif``).

The recipe below was reverse-engineered by matching our reconstruction against the
released processed data. It reproduces ``*_bscans.tif`` with ~98.5% of pixels
bit-identical and >99.9% within +-1 grey level (checked on two participants,
several scans and frames). It is NOT an official description of the authors' pipeline.

Per raw B-scan (500 A-lines x 6656 k-clock samples, uint16):
  1. Subtract the B-scan's mean spectrum (mean over its 500 A-lines).
  2. Multiply by a symmetric Hann window (np.hanning) over all 6656 samples.
  3. Dispersion compensation: multiply by exp(-1j * A2 * t**2), t = (n - (N-1)/2) / N,
     with A2 = -44.3 (same value for every scan we checked).
  4. FFT along the spectrum, keep |.| of bins 0..1927, reverse the depth axis.
  5. 20*log10, map linearly [67.55 dB, 109.62 dB] -> [0, 255], round, clip -> uint8.

Notes:
  * Released processed B-scans keep the bidirectional (triangular) raster: odd frames run
    in the opposite lateral direction and are offset by galvo lag (~68 A-lines here). Use
    ``correct_bidirectional`` to get a geometrically consistent volume.
  * ``scan_idx`` does NOT reliably pair raw and processed files. ``match_scans`` pairs them
    by image content.

Usage:
    # Check the recipe against the provided processed data for one participant
    python reconstruct_anterior.py <data_dir>/aeaa3e820aa7 --validate
    # Reconstruct one raw scan to a TIF (optionally direction-corrected)
    python reconstruct_anterior.py <data_dir>/6aa9bd739ab3 --scan 002 --out out/6aa9_002_bscans.tif
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import tifffile

N_K = 6656          # k-clock samples per anterior A-line
N_DEPTH = 1928      # depth pixels kept in the processed B-scans
A2 = -44.3          # quadratic dispersion coefficient (radians, t in [-0.5, 0.5])
DB_LO, DB_HI = 67.55, 109.62  # dB mapped to 0 and 255

_T = (np.arange(N_K) - (N_K - 1) / 2) / N_K
_FILTER = np.hanning(N_K) * np.exp(-1j * A2 * _T**2)


def reconstruct_bscan(raw: np.ndarray) -> np.ndarray:
    """(n_alines, 6656) uint16 raw spectra -> (n_alines, 1928) uint8 log B-scan."""
    x = raw.astype(np.float64)
    x -= x.mean(axis=0, keepdims=True)
    amp = np.abs(np.fft.fft(x * _FILTER, axis=1))[:, :N_DEPTH][:, ::-1]
    db = 20 * np.log10(np.maximum(amp, 1e-12))
    return np.clip(np.round((db - DB_LO) / (DB_HI - DB_LO) * 255), 0, 255).astype(np.uint8)


def reconstruct_volume(raw_tif: Path, frames=None, verbose=True) -> np.ndarray:
    with tifffile.TiffFile(raw_tif) as tf:
        idx = range(len(tf.pages)) if frames is None else frames
        out = []
        for k, i in enumerate(idx):
            out.append(reconstruct_bscan(tf.pages[i].asarray()))
            if verbose and k % 50 == 0:
                print(f"  {raw_tif.name}: frame {i}")
    return np.stack(out)


def estimate_bidirectional_shift(vol: np.ndarray, frames=(60, 124, 180)) -> int:
    """Lateral shift (A-lines) that aligns flipped odd frames to the even frame before them.

    Works on any (n_bscans, n_alines, depth) volume with a triangular raster.
    """
    from scipy.ndimage import uniform_filter

    def z(a):
        a = a - a.mean()
        return a / (a.std() + 1e-12)

    n = vol.shape[1]
    scores = np.zeros(2 * n // 3)
    shifts = np.arange(-n // 3, n // 3)
    for f in frames:
        f -= f % 2  # even frame, then the odd frame after it
        ev = uniform_filter(vol[f].astype(np.float32), 9)
        od = uniform_filter(vol[f + 1].astype(np.float32), 9)[::-1]
        for j, s in enumerate(shifts):  # corrected[j] = flipped[j - s]
            a, b = (od[: n - s], ev[s:]) if s >= 0 else (od[-s:], ev[: n + s])
            scores[j] += (z(a) * z(b)).mean()
    return int(shifts[np.argmax(scores)])


def correct_bidirectional(vol: np.ndarray, shift: int) -> np.ndarray:
    """Flip odd B-scans laterally and shift them by `shift` A-lines (edges zero-filled)."""
    out = vol.copy()
    odd = vol[1::2, ::-1]
    out[1::2] = 0
    if shift >= 0:
        out[1::2, shift:] = odd[:, : vol.shape[1] - shift]
    else:
        out[1::2, :shift] = odd[:, -shift:]
    return out


def _scans(patient_dir: Path, kind: str) -> dict[str, Path]:
    pid = patient_dir.name
    pat = re.compile(rf"{re.escape(pid)}_(\d{{3}})_{kind}\.tif$")
    return {m.group(1): f for f in sorted(patient_dir.iterdir()) if (m := pat.match(f.name))}


def match_scans(patient_dir: Path, frame: int = 125, min_corr: float = 0.9) -> dict[str, str]:
    """Pair raw scan_idx -> processed scan_idx by reconstructing one frame and correlating."""
    raws, procs = _scans(patient_dir, "anterior"), _scans(patient_dir, "bscans")
    proc_frames = {}
    for s, f in procs.items():
        with tifffile.TiffFile(f) as tf:
            proc_frames[s] = tf.pages[frame].asarray().astype(np.float64)
    pairs = {}
    for rs, f in raws.items():
        with tifffile.TiffFile(f) as tf:
            rec = reconstruct_bscan(tf.pages[frame].asarray()).astype(np.float64)
        scores = {ps: np.corrcoef(rec.ravel(), p.ravel())[0, 1] for ps, p in proc_frames.items()}
        if scores:
            ps, c = max(scores.items(), key=lambda kv: kv[1])
            print(f"  raw {rs} -> processed {ps if c >= min_corr else '---'} (corr {c:.4f})")
            if c >= min_corr:
                pairs[rs] = ps
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("patient_dir", type=Path)
    ap.add_argument("--validate", action="store_true",
                    help="Match raw/processed scans and report pixel agreement on a few frames")
    ap.add_argument("--scan", help="Raw scan index to reconstruct, e.g. 002")
    ap.add_argument("--out", type=Path, help="Output TIF path for --scan")
    ap.add_argument("--correct-bidirectional", action="store_true",
                    help="Also flip+shift odd frames so the volume is geometrically consistent")
    args = ap.parse_args()
    d = args.patient_dir.resolve()

    if args.validate:
        print(f"Matching raw -> processed scans in {d.name} by content:")
        pairs = match_scans(d)
        for rs, ps in pairs.items():
            frames = [0, 125, 249]
            rec = reconstruct_volume(d / f"{d.name}_{rs}_anterior.tif", frames, verbose=False).astype(int)
            with tifffile.TiffFile(d / f"{d.name}_{ps}_bscans.tif") as tf:
                ref = np.stack([tf.pages[i].asarray() for i in frames]).astype(int)
            diff = np.abs(rec - ref)
            print(f"  raw {rs} vs processed {ps}, frames {frames}: exact {np.mean(diff == 0):.2%}, "
                  f"within +-1 {np.mean(diff <= 1):.3%}, max |diff| {diff.max()}")
        return

    if not args.scan:
        sys.exit("Give --validate, or --scan (with --out).")
    raw_tif = d / f"{d.name}_{int(args.scan):03d}_anterior.tif"
    vol = reconstruct_volume(raw_tif)
    if args.correct_bidirectional:
        s = estimate_bidirectional_shift(vol)
        print(f"  bidirectional correction: flip odd frames, shift {s} A-lines")
        vol = correct_bidirectional(vol, s)
    out = args.out or raw_tif.with_name(raw_tif.name.replace("_anterior.tif", "_bscans_reconstructed.tif"))
    out.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(out, vol)
    print(f"Saved {out} {vol.shape} {vol.dtype}")


if __name__ == "__main__":
    main()
