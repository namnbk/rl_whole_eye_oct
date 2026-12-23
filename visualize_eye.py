"""Interactive 3D visualization of one participant's whole-eye OCT scan.

Opens up to three napari windows for a single scan (``<pid_hash>_<scan_idx>``):

1. ``pointcloud`` -- the calibrated, refraction-corrected anterior point cloud
   (``*_point_cloud.npy``), in millimetres, coloured by anatomical surface.
   This is the only geometrically accurate 3D data in the release.
2. ``anterior``  -- the processed anterior B-scan volume (``*_bscans.tif``)
   rendered in 3D, with the segmentation masks and surface boundaries overlaid.
3. ``retina``    -- the retina volume, reconstructed here from the raw spectral
   TIF (``*_retina.tif``) with a plain FFT (background subtraction + Hann
   window, no dispersion compensation).

The volumes (2, 3) are in scanner pixel space scaled by *approximate* voxel
sizes (see ANTERIOR_SPACING_MM / RETINA_SPACING_MM). The galvo->3D calibration
is not part of the release, so the retina cannot be placed in the same
coordinate frame as the anterior point cloud.

Usage:
    python visualize_eye.py <data_dir>/6aa9bd739ab3
    python visualize_eye.py <data_dir>/6aa9bd739ab3 --scan 001 --views pointcloud anterior
    python visualize_eye.py <data_dir>/6aa9bd739ab3 --screenshot out/   # save PNGs, no GUI

Requires: numpy, tifffile, napari (with a Qt backend), scipy (optional, smoothing).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for reconstruct_anterior.py

# Point-cloud label (4th column) -> (surface name, RGB colour).
# The README does not document these values; they are inferred from geometry
# (label 3 is the most anterior surface, label 6 spans the widest area, ...).
POINT_CLOUD_LABELS = {
    3: ("cornea front", (0.20, 0.55, 1.00)),
    2: ("cornea back", (0.30, 0.85, 0.95)),
    6: ("sclera", (1.00, 0.60, 0.20)),
    4: ("iris front", (0.85, 0.30, 0.85)),
    5: ("iris back", (0.55, 0.20, 0.60)),
}
# Values in *_depth_boundary.tif (pixel masks, one surface per value).
BOUNDARY_LABELS = {1: "cornea front", 2: "cornea back", 3: "sclera", 4: "iris front", 5: "iris back"}
# Values in *_depth_segmentation.tif.
SEGMENTATION_LABELS = {1: "cornea/sclera", 2: "iris"}

# Approximate voxel size in mm, ordered (depth, B-scan/slow axis, A-line/fast axis).
# Anterior: lateral spacing estimated by matching corneal extent in the boundary
# masks to the calibrated point cloud (~0.062 mm/px); depth = 50 mm / 3328 px
# (optical path length in air -- tissue is ~1.38x thinner).
ANTERIOR_SPACING_MM = (0.015, 0.062, 0.062)
# Retina: 45 deg FOV ~ 13.5 mm on the retina over 500 A-lines; depth =
# 12.2 mm / 2048 px in air. Rough -- the scan is angular, not telecentric.
RETINA_SPACING_MM = (0.006, 0.030, 0.027)


# --------------------------------------------------------------------------- io
def find_scan(patient_dir: Path, scan: str | None) -> tuple[str, str]:
    """Return (pid_hash, scan_idx); default to the first scan with a point cloud."""
    pid = patient_dir.name
    scans = sorted({m.group(1) for f in patient_dir.iterdir()
                    if (m := re.match(rf"{re.escape(pid)}_(\d{{3}})_", f.name))})
    if not scans:
        sys.exit(f"No files named {pid}_<scan_idx>_* in {patient_dir}")
    if scan is None:
        with_pc = [s for s in scans if (patient_dir / f"{pid}_{s}_point_cloud.npy").exists()]
        scan = (with_pc or scans)[0]
    scan = f"{int(scan):03d}"
    if scan not in scans:
        sys.exit(f"Scan {scan} not found. Available: {', '.join(scans)}")
    print(f"Participant {pid}, scan {scan} (available: {', '.join(scans)})")
    return pid, scan


def load_point_cloud(path: Path) -> np.ndarray:
    pc = np.load(path, allow_pickle=False)  # (N, 4): x, y, z [mm], surface label
    if pc.ndim != 2 or pc.shape[1] != 4:
        raise ValueError(f"Unexpected point cloud shape {pc.shape}")
    return pc


def crop_to_mask(volume: np.ndarray, mask: np.ndarray, margin: int = 60) -> slice:
    """Depth slice (last axis) covering everything labelled in `mask`, plus a margin."""
    depth_hits = np.nonzero(mask.any(axis=(0, 1)))[0]
    if depth_hits.size == 0:
        return slice(None)
    return slice(max(depth_hits[0] - margin, 0), min(depth_hits[-1] + margin, volume.shape[-1]))


def reconstruct_raw_volume(tif: Path, n_probe: int = 8, pad: int = 60) -> np.ndarray:
    """FFT-reconstruct a raw spectral TIF into a uint8 log-intensity volume.

    Each page is one B-scan of shape (n_alines, n_k) sampled linearly in k
    (k-clock). Returns (n_bscans, n_alines, depth) cropped to the depth band
    that contains signal, in acquisition order (bidirectional, not yet corrected).
    No dispersion compensation: the retina channel's coefficient is unknown.
    """
    with tifffile.TiffFile(tif) as tf:
        pages = tf.pages
        n = len(pages)
        n_k = pages[0].shape[1]
        window = np.hanning(n_k).astype(np.float32)

        def bscan_db(i: int) -> np.ndarray:
            raw = pages[i].asarray().astype(np.float32)
            raw -= raw.mean(axis=0, keepdims=True)  # remove DC + fixed-pattern noise
            raw *= window
            amp = np.abs(np.fft.rfft(raw, axis=1))[:, 1:]  # drop DC bin
            return 20 * np.log10(amp + 1e-3)

        # Pass 1: a few frames to pick display levels and the depth band with signal.
        probe = np.stack([bscan_db(i) for i in np.linspace(0, n - 1, n_probe).astype(int)])
        lo, hi = np.percentile(probe, (50, 99.9))
        profile = probe.mean(axis=(0, 1))
        k = 15
        profile = np.convolve(profile, np.ones(k) / k, mode="same")
        noise = np.median(profile)
        hits = np.nonzero(profile > noise + 0.2 * (profile.max() - noise))[0]
        d0, d1 = max(hits[0] - pad, 0), min(hits[-1] + pad, profile.size)
        print(f"  {tif.name}: {n} B-scans, keeping depth px {d0}-{d1} of {profile.size}")

        # Pass 2: full volume, cropped and quantised to uint8 to keep memory low.
        out = np.empty((n, pages[0].shape[0], d1 - d0), np.uint8)
        for i in range(n):
            db = bscan_db(i)[:, d0:d1]
            out[i] = (np.clip((db - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
            if i % 50 == 0:
                print(f"    reconstructed {i}/{n}")
    return out


def fix_bidirectional(volumes: list, label: str) -> list:
    """Triangular raster: odd B-scans run backwards and are offset by galvo lag.

    The shift is estimated on the first volume and applied to all (e.g. the B-scans
    and their segmentation masks, which share the same frame layout).
    """
    from reconstruct_anterior import correct_bidirectional, estimate_bidirectional_shift
    shift = estimate_bidirectional_shift(volumes[0])
    print(f"  {label}: flipping odd B-scans, lateral shift {shift} A-lines")
    return [None if v is None else correct_bidirectional(v, shift) for v in volumes]


def smooth(volume: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return volume
    try:
        from scipy.ndimage import gaussian_filter
    except ImportError:
        print("  scipy not installed; skipping speckle smoothing")
        return volume
    return gaussian_filter(volume, sigma).astype(volume.dtype)


def to_display(volume: np.ndarray) -> np.ndarray:
    """(bscan, aline, depth) -> (depth, bscan, aline) so napari's z-axis is depth."""
    return np.ascontiguousarray(volume.transpose(2, 0, 1))


# ---------------------------------------------------------------------- viewers
DEFAULT_ANGLES = (0, -30, 90)  # 3/4 view; the optical (depth) axis is napari's first axis


def _overlay(viewer, new: str, old: str):
    """napari >= 0.9 moved overlays/camera under viewer.scene / viewer.canvas."""
    obj = viewer
    try:
        for part in new.split("."):
            obj = getattr(obj, part)
        return obj
    except AttributeError:
        return getattr(viewer, old)


def finish_viewer(viewer, angles=DEFAULT_ANGLES) -> None:
    _overlay(viewer, "scene.overlays.axes", "axes").visible = True
    _overlay(viewer, "canvas.overlays.scale_bar", "scale_bar").visible = True
    camera = _overlay(viewer, "scene.camera", "camera")
    viewer.reset_view()
    camera.angles = angles
    camera.zoom *= 0.85


def _units() -> dict:
    """`units=` kwarg for layers when supported (napari >= 0.6), so the scale bar reads mm."""
    import inspect

    import napari
    ok = "units" in inspect.signature(napari.layers.Image.__init__).parameters
    return {"units": ("mm",) * 3} if ok else {}


def view_point_cloud(napari, pc: np.ndarray, title: str, point_size: float):
    viewer = napari.Viewer(title=f"{title} | anterior point cloud (mm)", ndisplay=3)
    labels = np.unique(pc[:, 3]).astype(int)
    for lab in sorted(labels, key=lambda l: list(POINT_CLOUD_LABELS).index(l)
                      if l in POINT_CLOUD_LABELS else 99):
        name, color = POINT_CLOUD_LABELS.get(lab, (f"label {lab}", (0.8, 0.8, 0.8)))
        pts = pc[pc[:, 3] == lab, :3]
        # napari uses (z, y, x) axis order; z is the optical axis here.
        viewer.add_points(pts[:, [2, 1, 0]], name=f"{name} ({len(pts)})", size=point_size,
                          face_color=[*color, 1.0], border_width=0, shading="spherical", **_units())
        print(f"  {name:13s} label {lab}: {len(pts):6d} pts")
    finish_viewer(viewer)
    return viewer


def view_anterior(napari, patient_dir: Path, prefix: str, title: str, downsample: int):
    bscans = tifffile.imread(patient_dir / f"{prefix}_bscans.tif")  # (250, 500, depth) uint8
    seg_path = patient_dir / f"{prefix}_depth_segmentation.tif"
    bnd_path = patient_dir / f"{prefix}_depth_boundary.tif"
    seg = tifffile.imread(seg_path) if seg_path.exists() else None
    bnd = tifffile.imread(bnd_path) if bnd_path.exists() else None
    # Released B-scans and masks keep the bidirectional raster; fix it for 3D display.
    bscans, seg, bnd = fix_bidirectional([bscans, seg, bnd], "anterior")

    d = crop_to_mask(bscans, seg if seg is not None else bscans > 200)
    s = (slice(None, None, downsample), slice(None, None, downsample), d)
    scale = tuple(np.array(ANTERIOR_SPACING_MM) * (1, downsample, downsample))

    viewer = napari.Viewer(title=f"{title} | anterior OCT volume (approx. mm)", ndisplay=3)
    viewer.add_image(to_display(bscans[s]), name="anterior B-scans", scale=scale,
                     colormap="gray", rendering="attenuated_mip", attenuation=0.15,
                     contrast_limits=(170, 255), **_units())  # background speckle median ~112
    if seg is not None:
        viewer.add_labels(to_display(seg[s]), name="segmentation: 1 cornea/sclera, 2 iris",
                          scale=scale, opacity=0.35, visible=False, **_units())
    if bnd is not None:
        viewer.add_labels(to_display(bnd[s]), name="boundaries: " + ", ".join(
            f"{k} {v}" for k, v in BOUNDARY_LABELS.items()), scale=scale, opacity=0.9, **_units())
    finish_viewer(viewer)
    return viewer


def view_retina(napari, patient_dir: Path, prefix: str, title: str, downsample: int, sigma: float):
    tif = patient_dir / f"{prefix}_retina.tif"
    print(f"Reconstructing retina from raw spectra ({tif.stat().st_size / 1e9:.1f} GB)...")
    vol = reconstruct_raw_volume(tif)
    vol = fix_bidirectional([vol], "retina")[0]
    vol = smooth(vol[::downsample, ::downsample], sigma)
    scale = tuple(np.array(RETINA_SPACING_MM) * (1, downsample, downsample))

    viewer = napari.Viewer(title=f"{title} | retina OCT volume (approx. mm)", ndisplay=3)
    viewer.add_image(to_display(vol), name="retina (FFT of raw spectra)", scale=scale,
                     colormap="gray", rendering="attenuated_mip", attenuation=0.1,
                     contrast_limits=tuple(np.percentile(vol[::4], (75, 99.95))), **_units())
    finish_viewer(viewer)
    return viewer


# ------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("patient_dir", type=Path, help="Folder named by pid_hash, e.g. <data_dir>/6aa9bd739ab3")
    ap.add_argument("--scan", help="Scan index, e.g. 000 (default: first scan with a point cloud)")
    ap.add_argument("--views", nargs="+", choices=["pointcloud", "anterior", "retina"],
                    default=["pointcloud", "anterior", "retina"])
    ap.add_argument("--downsample", type=int, default=1,
                    help="Lateral downsampling of the volumes (2 = 4x less memory)")
    ap.add_argument("--point-size", type=float, default=0.15, help="Point diameter in mm")
    ap.add_argument("--retina-smooth", type=float, default=1.0,
                    help="Gaussian sigma (voxels) to tame speckle in the retina volume; 0 = off")
    ap.add_argument("--screenshot", type=Path,
                    help="Save a PNG of each view to this folder and exit instead of opening the GUI")
    args = ap.parse_args()

    patient_dir = args.patient_dir.resolve()
    pid, scan = find_scan(patient_dir, args.scan)
    prefix = f"{pid}_{scan}"
    title = f"{pid} scan {scan}"

    import napari  # imported late so --help works without a GUI stack

    viewers = {}
    if "pointcloud" in args.views:
        pc_path = patient_dir / f"{prefix}_point_cloud.npy"
        if pc_path.exists():
            print("Loading point cloud...")
            viewers["pointcloud"] = view_point_cloud(napari, load_point_cloud(pc_path), title, args.point_size)
        else:
            print(f"  no point cloud for scan {scan} (processed_data not downloaded for it)")
    if "anterior" in args.views:
        if (patient_dir / f"{prefix}_bscans.tif").exists():
            print("Loading anterior B-scan volume...")
            viewers["anterior"] = view_anterior(napari, patient_dir, prefix, title, args.downsample)
        else:
            print(f"  no processed bscans for scan {scan}")
    if "retina" in args.views:
        # scan_idx is not shared between raw and processed files: find the raw scan whose
        # anterior channel reproduces this processed scan, and show *its* retina.
        raw_prefix = prefix
        if (patient_dir / f"{prefix}_bscans.tif").exists():
            from reconstruct_anterior import match_scans
            print("Matching raw scans to processed scans by content...")
            raw_for = {ps: rs for rs, ps in match_scans(patient_dir).items()}
            if scan in raw_for:
                raw_prefix = f"{pid}_{raw_for[scan]}"
                print(f"  processed scan {scan} <- raw scan {raw_for[scan]}")
            else:
                raw_prefix = None
                print(f"  no raw scan matches processed scan {scan}; skipping retina")
        if raw_prefix and (patient_dir / f"{raw_prefix}_retina.tif").exists():
            viewers["retina"] = view_retina(napari, patient_dir, raw_prefix,
                                            f"{pid} raw scan {raw_prefix[-3:]}",
                                            args.downsample, args.retina_smooth)
        elif raw_prefix:
            print(f"  no raw retina TIF for {raw_prefix}")

    if not viewers:
        sys.exit("Nothing to show.")
    if args.screenshot:
        args.screenshot.mkdir(parents=True, exist_ok=True)
        for name, v in viewers.items():
            out = args.screenshot / f"{prefix}_{name}.png"
            v.screenshot(str(out), canvas_only=True)
            print(f"Saved {out}")
            v.close()
        return
    napari.run()


if __name__ == "__main__":
    main()
