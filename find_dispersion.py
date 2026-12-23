"""Find the numerical dispersion-compensation coefficients for the anterior or retina channel.

Dispersion phase (same convention as reconstruct_anterior.py):
    spectrum *= exp(-1j * (a2 * t**2 + a3 * t**3)),   t = (n - (N-1)/2) / N  in [-0.5, 0.5]
applied after subtracting the B-scan mean spectrum and a Hann window, before the FFT.

Two objectives:
  * reference (anterior only): maximise the correlation between our reconstructed log image and the
    released processed ``*_bscans.tif``. Raw and processed scans are paired by content
    (``match_scans``) because scan_idx does not pair them. This is how the anterior value
    A2 = -44.3 was found (see RECONSTRUCTION_NOTES.md).
  * sharpness (both channels): maximise sum(p**2) of each A-line's normalised depth power
    p = |FFT|**2 / sum|FFT|**2, i.e. how concentrated the reflections are in depth. This needs no
    reference image, so it is the only option for the retina (no processed retina data is released).

Results on the local data (3 B-scans per scan, frames 30/125/220):
  * retina, sharpness: a2 = -271.5 .. -273.5 for aeaa3e820aa7 (5 scans), -267.0 .. -268.5 for
    6aa9bd739ab3 (3 scans); a3 ~ 0 (gain < 0.05%). Default RETINA_A2 = -270.
  * anterior, reference: a2 = -44.3, a3 = 0.

Usage:
    python find_dispersion.py <data_dir>/aeaa3e820aa7 --channel retina
    python find_dispersion.py <data_dir>/aeaa3e820aa7 --channel retina --scans 000 001 --a3
    python find_dispersion.py <data_dir>/aeaa3e820aa7 --channel anterior --method reference
    python find_dispersion.py <data_dir>/aeaa3e820aa7 --channel anterior --method sharpness
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reconstruct_anterior import A2 as ANTERIOR_A2, DB_HI, DB_LO, N_DEPTH, _scans, match_scans  # noqa: E402

RETINA_A2 = -270.0   # sharpness optimum, varies ~ +-3 between participants (eye length)
DC_SKIP = 30         # depth bins near zero delay ignored by the sharpness metric


def load_frames(tif: Path, frames) -> list[np.ndarray]:
    """Mean-subtracted, Hann-windowed spectra (n_alines, N) for the given B-scan indices."""
    out = []
    with tifffile.TiffFile(tif) as tf:
        for f in frames:
            r = tf.pages[f].asarray().astype(np.float64)
            out.append((r - r.mean(axis=0, keepdims=True)) * np.hanning(r.shape[1]))
    return out


def depth_amplitude(x: np.ndarray, a2: float, a3: float = 0.0) -> np.ndarray:
    """|FFT| of dispersion-compensated spectra, positive-depth half (n_alines, N//2)."""
    n = x.shape[1]
    t = (np.arange(n) - (n - 1) / 2) / n
    return np.abs(np.fft.fft(x * np.exp(-1j * (a2 * t**2 + a3 * t**3)), axis=1))[:, : n // 2]


def sharpness(xs: list[np.ndarray], a2: float, a3: float = 0.0) -> float:
    s = 0.0
    for x in xs:
        p = depth_amplitude(x, a2, a3)[:, DC_SKIP:] ** 2
        p /= p.sum(axis=1, keepdims=True)
        s += (p**2).sum(axis=1).mean()
    return s / len(xs)


def reference_score(pairs: list[tuple[np.ndarray, np.ndarray]], a2: float, a3: float = 0.0) -> float:
    """Mean correlation of our (unclipped) grey levels with the processed B-scans, ignoring clipped pixels."""
    s = 0.0
    for x, ref in pairs:
        amp = depth_amplitude(x, a2, a3)[:, :N_DEPTH][:, ::-1]
        img = (20 * np.log10(np.maximum(amp, 1e-12)) - DB_LO) / (DB_HI - DB_LO) * 255
        m = (ref > 0) & (ref < 255)
        s += np.corrcoef(img[m], ref[m].astype(np.float64))[0, 1]
    return s / len(pairs)


def search(score, fit_a3: bool, lo: float = -400.0, hi: float = 100.0) -> tuple[float, float]:
    """Coarse-to-fine grid search: a2 (10 -> 1 -> 0.1), then optionally a3 and an a2 re-refine."""
    def best(f, grid):
        return float(grid[int(np.argmax([f(g) for g in grid]))])

    a2 = best(lambda a: score(a, 0.0), np.arange(lo, hi + 1e-9, 10.0))
    a2 = best(lambda a: score(a, 0.0), np.arange(a2 - 10, a2 + 10 + 1e-9, 1.0))
    a2 = best(lambda a: score(a, 0.0), np.arange(a2 - 1, a2 + 1 + 1e-9, 0.1))
    a3 = 0.0
    if fit_a3:
        a3 = best(lambda b: score(a2, b), np.arange(-300, 300 + 1e-9, 20.0))
        a3 = best(lambda b: score(a2, b), np.arange(a3 - 20, a3 + 20 + 1e-9, 2.0))
        a2 = best(lambda a: score(a, a3), np.arange(a2 - 2, a2 + 2 + 1e-9, 0.1))
    return round(a2, 1), a3


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("patient_dir", type=Path)
    ap.add_argument("--channel", choices=["anterior", "retina"], required=True)
    ap.add_argument("--method", choices=["sharpness", "reference"], default="sharpness",
                    help="reference = match released *_bscans.tif (anterior only)")
    ap.add_argument("--scans", nargs="*", help="raw scan indices, e.g. 000 001 (default: all)")
    ap.add_argument("--frames", nargs="*", type=int, default=[30, 125, 220], help="B-scans used per scan")
    ap.add_argument("--a3", action="store_true", help="also fit the cubic term")
    args = ap.parse_args()
    d = args.patient_dir.resolve()
    if args.method == "reference" and args.channel != "anterior":
        sys.exit("No processed retina data is released: use --method sharpness for the retina.")

    raws = _scans(d, args.channel)
    if args.scans:
        raws = {s: raws[s] for s in args.scans if s in raws}
    if not raws:
        sys.exit(f"No raw {args.channel} scans found in {d}")
    pairs = match_scans(d) if args.method == "reference" else {}

    current = ANTERIOR_A2 if args.channel == "anterior" else RETINA_A2
    results = []
    for s, tif in raws.items():
        xs = load_frames(tif, args.frames)
        if args.method == "reference":
            if s not in pairs:
                print(f"  raw {s}: no matching processed scan, skipped")
                continue
            with tifffile.TiffFile(d / f"{d.name}_{pairs[s]}_bscans.tif") as tf:
                refs = [tf.pages[f].asarray() for f in args.frames]
            data = list(zip(xs, refs))
            score = lambda a2, a3: reference_score(data, a2, a3)  # noqa: E731
        else:
            score = lambda a2, a3: sharpness(xs, a2, a3)  # noqa: E731
        a2, a3 = search(score, args.a3)
        results.append((a2, a3))
        print(f"  {tif.name}: a2 = {a2:7.1f}  a3 = {a3:5.0f} | {args.method}: a2=0 {score(0, 0):.5g}, "
              f"a2={current} {score(current, 0):.5g}, best {score(a2, a3):.5g}", flush=True)

    if results:
        a2s = np.array([r[0] for r in results])
        print(f"{args.channel} ({args.method}, {len(results)} scans): a2 median {np.median(a2s):.1f}, "
              f"range {a2s.min():.1f} .. {a2s.max():.1f}")


if __name__ == "__main__":
    main()
