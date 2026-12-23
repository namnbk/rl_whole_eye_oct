# Reverse-engineering the anterior OCT reconstruction pipeline

How the recipe in `reconstruct_anterior.py`, which turns raw anterior spectra
(`*_anterior.tif`) into the released processed B-scans (`*_bscans.tif`), was worked out,
including what was tried and the numbers each step produced.

> This recipe is **reverse-engineered** from the released data, not taken from the authors'
> code. It reproduces their processed B-scans to within ±1 grey level on every pixel tested.

---

## 1. Data used

All of it comes from the local `data/` folder (downloaded with `download_subset.py`).

| Participant    | Raw scans (`*_anterior.tif`, `*_retina.tif`) | Processed scans (`*_bscans.tif`, ...) | Role |
|----------------|----------------------------------------------|---------------------------------------|------|
| `aeaa3e820aa7` | 000–004                                      | 000–004                               | Main development data |
| `6aa9bd739ab3` | 000–004                                      | 000–001                               | Independent check (second participant) |

- **Development pair:** raw `aeaa3e820aa7_003_anterior.tif`, frame 125, against processed
  `aeaa3e820aa7_003_bscans.tif`, frame 125.
- **Validation:** other frames (0, 7, 124, 200, 249), other scan pairs of `aeaa3e820aa7`,
  and `6aa9bd739ab3`.

File shapes:

| File | Shape per page | dtype | Pages |
|------|----------------|-------|-------|
| `*_anterior.tif` (raw) | 500 A-lines × 6656 k-clock samples | uint16 | 250 B-scans |
| `*_bscans.tif` (processed) | 500 A-lines × 1928 depth pixels | uint8 | 250 B-scans |

Pixel statistics of the processed B-scans: median 112 (background speckle), 1st percentile 0,
99th percentile 255. So the data is clipped at both ends.

---

## 2. The key idea: match the speckle, not just the anatomy

If a processed B-scan really comes from a given raw B-scan, **a correct reconstruction must
reproduce the same speckle pattern**, pixel by pixel. Speckle is fixed by the raw
interference data. It is not random from one reconstruction to the next.

That gives a sharp objective to optimise:

- **Score:** Pearson correlation between our 20·log10 image and the processed uint8 image.
- **Pixels used:** only pixels the processed image did not clip, i.e. 5 < value < 250.
  Clipped pixels carry no information about the mapping.

How to read the score:
- **≈ 0.1:** different B-scans of the same eye.
- **≈ 0.3–0.6:** the same anatomy but different speckle. A step of the pipeline is wrong.
- **→ 1.0:** the same image. Only the intensity mapping and rounding remain.

---

## 3. Step by step

### Step 0. Pair raw and processed scans (scan indices don't match)

A first, rough reconstruction (mean subtraction, Hann window, FFT, log) of frame 125 of every raw scan
was correlated against frame 125 of every processed scan of the same participant:

```
6aa9bd739ab3  rows=raw, cols=processed      aeaa3e820aa7
       000   001                                   000   001   002   003   004
  000  0.20  0.58                             000  0.34  0.35  0.55  0.31  0.30
  001  0.58  0.21                             001  0.55  0.37  0.34  0.32  0.32
  002  0.35  0.21                             002  0.36  0.55  0.34  0.31  0.31
  003  0.27  0.17                             003  0.32  0.31  0.31  0.56  0.36
  004  0.22  0.23                             004  0.32  0.31  0.30  0.36  0.56
```

Every processed scan has exactly one clear raw match, but often under a different
`scan_idx`. The matches form a reshuffle, not a constant offset:

- `aeaa3e820aa7`: raw 000→002, 001→000, 002→001, 003→003, 004→004
- `6aa9bd739ab3`: raw 000→001, 001→000. Raw 002–004 have no processed counterpart locally.

**From here on, pairs are always matched by content.** With the final recipe these matches
reach correlation 1.0000.

### Step 1. Depth axis and FFT bins

- An FFT over all 6656 samples gives 3328 usable depth bins. The processed image has 1928.
- Searching which bins line up:
  - **reversed** bins starting at **bin 0**: Hann window 0.612, no window 0.471.
  - non-reversed, any offset: correlation ≈ 0.

**Result:** processed row *j* = FFT bin (1927 − *j*). That is, keep bins 0–1927 and flip
them so the cornea is at the top. No other crop or offset.

### Step 2. Rule out smoothing, resampling, and frame or lateral mismatch

- **Speckle size** (autocorrelation at lags 0, 1, 2) matches, so there is no smoothing or
  resampling:

  | Image | Depth | Lateral |
  |-------|-------|---------|
  | Ours | 1.00, 0.61, 0.41 | 1.00, 0.29, 0.28 |
  | Processed | 1.00, 0.60, 0.39 | 1.00, 0.26, 0.25 |

- **Frame and lateral alignment:** processed frame 125 matches raw frame 125 best at **zero
  lateral shift** (0.612; shifts of ±1–2 A-lines give 0.36–0.37). Neighbouring processed
  frames 124 and 126 give only about 0.10.
- **Intensity mapping alone can't explain the gap.** A linear fit `processed ≈ a·dB + b`
  left a **residual std of 30 grey levels**, far too large. So something changes the
  speckle itself.

### Step 3. Background subtraction × window grid

Correlation on unclipped pixels, no dispersion compensation yet:

| Background \ window | rect | hann | hamming | blackman | tukey .5 | tukey .25 | gauss σ=.25N | gauss σ=.18N |
|---|---|---|---|---|---|---|---|---|
| B-scan mean   | 0.376 | 0.542 | 0.528 | **0.588** | 0.424 | 0.401 | 0.503 | 0.573 |
| B-scan median | 0.373 | 0.537 | 0.522 | 0.581 | 0.420 | 0.398 | 0.498 | 0.567 |
| Volume mean   | 0.371 | 0.533 | 0.519 | 0.577 | 0.417 | 0.396 | 0.495 | 0.564 |
| None          | 0.300 | 0.531 | 0.515 | 0.572 | 0.421 | 0.391 | 0.487 | 0.559 |

No combination got close to 1. But the pattern was telling: **narrower windows always
scored higher.** A narrower window cuts off the spectrum edges, which is where a quadratic
phase error is largest. That points to **dispersion compensation** missing from our
reconstruction.

### Step 4. How the dispersion coefficient was found

**Background.** Unequal amounts of glass, fibre and water in the reference and sample arms
add a phase error across the spectrum. To second order it is quadratic in wavenumber *k*.
The standard numerical correction multiplies the background-subtracted, windowed spectrum by
a compensating phase before the FFT:

```
S_corrected(n) = S(n) · w(n) · exp(−i · (a2·t² + a3·t³)),   t = normalised sample position
```

The raw data is sampled linearly in *k* (k-clock), so the sample index *n* stands in for *k*
directly. No k-resampling is needed.

**Search.** a₂ and a₃ were treated as unknowns and grid-searched to maximise the speckle
correlation from section 2. This used B-scan-mean subtraction, `t = (n − N/2)/N` ∈ [−0.5, 0.5]
and N = 6656:

| Search | Range | Best | Correlation |
|--------|-------|------|-------------|
| Coarse a₂ (a₃ = 0) | −400 … +400, step 25 | a₂ = −50 | 0.964 (a₂ = 0 gives 0.542) |
| Fine a₂ × a₃ | a₂ −75 … −25 step 5; a₃ −300 … +300 step 50 | a₂ = −45, **a₃ = 0** | 0.9994 |
| Refine a₂ | −48 … −42, step 0.25 | a₂ = **−44.25** | **0.99996** |
| Recheck a₃ | −20 … +20 | 0 | (no gain) |

Two notes on this search:
- **Hann vs Blackman.** With dispersion compensation, Hann beat Blackman (0.9994 vs 0.969).
  The narrow-window advantage in step 3 was just a workaround for the missing dispersion term.
- **One coefficient is enough.** Only quadratic dispersion is needed; a₃ = 0.

**Background subtraction, rechecked with dispersion compensation on:**

| Method | Correlation |
|--------|-------------|
| B-scan mean | **0.99996** |
| B-scan median | 0.977 |
| Volume mean | 0.969 |
| None | 0.864 |

So the background is the mean spectrum over the B-scan's 500 A-lines.

The exact value of a₂ depends on how *t* is defined (centre and scale). See step 7 for the
convention that matches best. In that convention a₂ = **−44.3**.

### Step 5. Intensity mapping (dB → uint8)

A linear fit on unclipped pixels gives a slope of 6.0594 per dB and an intercept of −409.26:

- **dB → 0:** 67.54 dB
- **dB → 255:** 109.62 dB
- **Displayed range:** 42.08 dB

How the value is converted to an integer matters:

| Rounding | Exact pixel match | Within ±1 |
|----------|-------------------|-----------|
| `round` | **92.9%** | 99.99% |
| `floor` | 51.1% | 99.94% |
| `trunc` | 49.6% | — |

So the conversion is round-to-nearest, then clip to [0, 255].

### Step 6. Are the parameters constant?

a₂ and the dB window were refitted independently on 16 (pair, frame) combinations: frames
0, 124, 125 and 249 of raw003→proc003, raw001→proc000 and raw000→proc002 of `aeaa3e820aa7`,
and raw000→proc001 of `6aa9bd739ab3`.

| Parameter | Range across all 16 fits |
|-----------|--------------------------|
| a₂ | **−44.25** every time |
| dB → 0 | 67.54 – 67.61 |
| dB → 255 | 109.62 – 109.63 |
| Correlation | 0.99996 every time |
| Exact pixels | 92.9 – 93.0% |

**Result:** these are fixed system constants, not per-scan fits. The dB lower bound may
shift very slightly per volume (by about 0.07 dB).

### Step 7. Fine conventions (closing 93% → ~98.5% exact)

| Variant | Exact-pixel match |
|---------|-------------------|
| Baseline: float64, `t = (n − N/2)/N` | 92.8% |
| float32 arithmetic | 92.8% (no effect) |
| Re-fit the dB bounds (67.45–67.65 / 109.52–109.72) | 92.8% (already optimal) |
| `floor(x + 0.5)` instead of `round` | same |
| **Phase centred at (N−1)/2:** `t = (n − (N−1)/2)/N` | 94.2% |

A joint search over the *t* definition (5 variants), the Hann variant (symmetric or periodic)
and a₂ (step 0.1) gave these top results on the development frame:

| *t* definition | Window | a₂ | Exact |
|----------------|--------|----|-------|
| **(n − (N−1)/2)/N** | **Hann, symmetric (`np.hanning`)** | **−44.3** | **98.28%** |
| (n − (N−1)/2)/N | Hann, periodic | −44.3 | 98.22% |
| linspace(−1, 1) | Hann, symmetric | −11.075 (= −44.3/4, same phase) | 98.05% |

On a different pair (raw001→proc000, frames 7 and 200), not used for fitting, this gave
**98.61%** exact. I stopped there. The remaining ±1 differences are most likely tiny
floating-point or constant details of the authors' implementation.

### Step 8. Final validation (`python reconstruct_anterior.py <data_dir>/<pid> --validate`)

Frames 0, 125 and 249 of each content-matched pair:

| Participant | Raw → processed | Exact pixels | Within ±1 | Max \|diff\| |
|-------------|-----------------|--------------|-----------|--------------|
| aeaa3e820aa7 | 000 → 002 | 95.87% | 100.000% | 1 |
| aeaa3e820aa7 | 001 → 000 | 98.61% | 100.000% | 1 |
| aeaa3e820aa7 | 002 → 001 | 99.25% | 100.000% | 1 |
| aeaa3e820aa7 | 003 → 003 | 98.30% | 100.000% | 1 |
| aeaa3e820aa7 | 004 → 004 | 98.97% | 100.000% | 1 |
| 6aa9bd739ab3 | 000 → 001 | 77.55% | 100.000% | 1 |
| 6aa9bd739ab3 | 001 → 000 | 74.52% | 100.000% | 1 |

**No pixel is ever off by more than 1 grey level.** The lower exact-match rate for
`6aa9bd739ab3` fits its dB window sitting about 0.06 dB higher (step 6). That suggests a
small per-volume intensity normalisation, which wasn't modelled.

---

## 4. Final recipe

Per raw B-scan `raw` (500 × 6656, uint16), with N = 6656:

```python
t      = (np.arange(N) - (N - 1) / 2) / N
x      = raw - raw.mean(axis=0, keepdims=True)                    # 1. B-scan mean background
x      = x * np.hanning(N) * np.exp(-1j * -44.3 * t**2)           # 2-3. Hann + dispersion (a2 = -44.3)
amp    = np.abs(np.fft.fft(x, axis=1))[:, :1928][:, ::-1]          # 4. FFT, bins 0..1927, reversed
db     = 20 * np.log10(amp)                                        # 5. log
bscan  = np.clip(np.round((db - 67.55) / (109.62 - 67.55) * 255), 0, 255).astype(np.uint8)
```

---

## 5. Side finding: the processed volumes keep the bidirectional raster

The processed frames match raw frames **without** a lateral flip, even the odd frames, whose
galvo sweep runs backwards. (The waveform CSV for frame 124 runs x from −1.32 to +1.31; for
frame 125 it runs from +1.32 to −1.32.) So the released `bscans.tif` (and presumably the
segmentation masks) are **not direction-corrected**.

Evidence from the processed `aeaa3e820aa7_003_bscans.tif`, smoothed 9×9:

| Comparison | Correlation |
|------------|-------------|
| Frame *i* vs *i+2* (same direction) | 0.89 – 0.95 |
| Frame *i* vs *i+1* as stored | 0.31 – 0.47 |
| Frame *i* vs *i+1*, shift only (best: +33 to +39 A-lines) | 0.54 – 0.66 |
| Frame *i* vs *i+1*, **flipped + shifted 68 A-lines** | **0.93 – 0.955** |

The corneal apex also jumps between A-line ~265 (even frames) and ~299 (odd frames).

**Correction:** flip odd frames left-right, then shift them by the galvo lag (68 A-lines for the
anterior channel; about 43 estimated for the retina channel of `6aa9bd739ab3`).
`estimate_bidirectional_shift` and `correct_bidirectional` in `reconstruct_anterior.py`
implement this. `visualize_eye.py` now applies it.

---

## 6. Caveats and open questions

- **Not official.** Reverse-engineered on 2 participants, 7 scan pairs and a handful of frames
  each. Run `--validate` on other participants before relying on it.
- **±1 grey level residual.** The dB window may vary slightly per volume (67.54–67.61 dB),
  so a fixed window can't be bit-exact everywhere.
- **Retina channel: dispersion estimated, not validated.** See section 7. There's no
  processed retina reference, so only a sharpness objective is possible. The retina view in
  `visualize_eye.py` still uses a plain FFT.
- **Raw ↔ processed pairing** must be done by content (`match_scans`); `scan_idx` is unreliable
  across the two categories. Pairing within the raw category (retina ↔ anterior ↔ waveform of
  the same `scan_idx`) is assumed but not verified.
- **Galvo-lag shift** is estimated from image content. I haven't checked it against the authors'
  own calibration, which presumably uses the waveform CSVs.

---

## 7. Retina channel dispersion (sharpness-based, no reference)

The paper, README and GitHub repo give no retina reconstruction details, and no processed retina
data is released (all of `processed_data` is anterior-only). So the retina can't be fitted
against a reference the way the anterior was. Instead, a₂ was chosen to make the depth
reflections as concentrated as possible.

**Objective.** For each A-line, take the normalised depth power p = |FFT|² / Σ|FFT|². Ignore the
first 30 bins near zero delay, and maximise Σp² averaged over A-lines. The rest of the pipeline
is the same as for the anterior: B-scan-mean subtraction, `np.hanning`, and
`t = (n − (N−1)/2)/N`, here with N = 4096.

**Search.** Coarse-to-fine grid with `find_dispersion.py`:
- a₂ from −400 to +100 in steps of 10, then 1;
- a₃ from −300 to +300;
- refine both.

Each scan uses frames 30, 125 and 220.

| Participant | Raw retina scans | Best a₂ | Best a₃ |
|---|---|---|---|
| `aeaa3e820aa7` | 000–004 | −271.5, −272.5, −273.0, −272.0, −273.5 | 0 … 4 |
| `6aa9bd739ab3` | 000–002 | −267.0, −268.0, −268.5 | 2 … 6 |

- **Sharpness gain.** About 2.8× over no compensation. The anterior value a₂ = −44.3 gives only
  about 1.12×, so the channels need different coefficients.
- **a₃ is negligible.** The gain is under 0.05%.
- **Varies by participant.** Spread is about ±1 within a participant and about 5 between them.
  Most of the retina-channel dispersion comes from the ~24 mm of ocular media, so it plausibly
  depends on eye length. A shared a₂ ≈ **−270** is close for everyone; per-scan fitting is
  better.
- **Visual result.** The blurred double band resolves into distinct retinal layers, and the
  optic-nerve head becomes sharp. See `figures/retina_dispersion_aeaa3e820aa7_000.png`
  (a₂ = −44.3) and `figures/retina_dispersion_fitted_aeaa3e820aa7_000.png` (a₂ = −272).
- **Depth orientation.** With the plain FFT the retina appears depth-reversed: the vitreous is
  at the bottom, and the optic-disc cup points up. As for the anterior, reverse the depth axis
  for display.
- **Still our own choices.** The dB display window and the bidirectional shift (~43–47 A-lines)
  have no reference.

**Reproduce:**

```bash
python find_dispersion.py <data_dir>/aeaa3e820aa7 --channel retina            # sharpness, all raw retina scans
python find_dispersion.py <data_dir>/aeaa3e820aa7 --channel retina --a3       # also fit the cubic term
python find_dispersion.py <data_dir>/aeaa3e820aa7 --channel anterior --method reference   # anterior, vs released bscans
```

`--method reference` repeats the anterior fit of step 4 against the released `*_bscans.tif`. It
uses correlation with the processed grey levels, ignoring clipped pixels.
