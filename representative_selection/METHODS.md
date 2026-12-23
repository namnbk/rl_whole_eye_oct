# Selection of a representative participant subset

## Data and eligibility

The Reality Labs Whole-Eye OCT release (Qian et al., arXiv:2605.19191) contains 310 participants:
- 276 with raw and processed volumes;
- 34 with manual annotations only.

The two groups don't overlap. We selected from the 276 raw/processed participants, because only
they have raw spectra, processed B-scans, segmentations and point clouds.

**Demographics.** Each release zip includes a `demographics.csv`. We merged these across all 722
zips into one table (`fetch_demographics.py` → `data/demographics_all.csv`). It covers 308 of
the 310 participants and 275 of the 276 eligible ones.

**Variables.** The release provides four:
- age;
- inter-pupillary distance (IPD);
- visual aid (none, glasses, contacts);
- prescription of the scanned right eye (OD).

Sex, ethnicity and ocular history are not released.

**Exclusions.** From the 275, we excluded:
- 1 participant with missing age or visual aid;
- 2 participants with implausible prescription entries (|Rx| > 15 D, i.e. −150 and +425, data-entry errors).

That leaves **272 candidates**. Every candidate has at least one scan with complete processed data.

**Derived groups.**
- **Age group:** 18–29, 30–39, 40–49, 50–59, 60+.
- **Refraction group:**
  - *none*: no visual aid and no prescription; assumed approximately emmetropic.
  - *myope*: −6 D < Rx < 0.
  - *high myope*: Rx ≤ −6 D.
  - *hyperope*: Rx > 0.
  - *other*: Rx 0 or unknown.

## Choice of subset size

**Simulation.** We compared candidate subset sizes against the full population
(`sample_size_analysis.py`; Fig. S1). For n = 5–120 we drew 1,000 samples per size, either at
random or stratified proportionally over age group × refraction. We measured four things:
- **SMD:** the standardised mean difference |mean_sample − mean_population| / SD_population,
  for age and IPD;
- **KS distance:** the two-sample Kolmogorov–Smirnov distance, for age and IPD;
- **Share error:** the largest absolute error in the shares of visual aid and refraction groups;
- **Coverage:** the fraction of age × refraction strata represented at least once.

**Thresholds.** We used SMD < 0.1, the conventional balance criterion, and KS distance < 0.1.
Share errors were required to be < 5 percentage points (pp).

**Chance selection needs large samples.** Neither random nor stratified sampling met all
thresholds reliably below 100–120 participants:
- **Random, n = 30:** 90th-percentile SMD 0.29, share error 16 pp.
- **Stratified, n = 30:** IPD SMD 0.27 (IPD is not a stratification variable), share error 10 pp.

**Optimised selection reaches balance with far fewer** (method below; `--size-curve`, Fig. S2):

| n | 10 | 15 | 20 | 30 | 50 |
|---|---|---|---|---|---|
| max KS distance (age, IPD) | 0.099 | 0.080 | 0.066 | 0.045 | 0.030 |
| largest share error (pp) | 4.1 | 4.1 | 3.3 | 2.0 | 1.2 |

All thresholds are met from n = 10. Distributional agreement improves until about n = 30 and
changes little after that.

**Chosen size: a core of 30.** Reasons:
- **Agreement:** at 30, KS distances are about half those at n = 10–15, and share errors are
  ≤ 2 pp.
- **Coverage:** 12 of the 14 strata with ≥ 5 participants are represented.
- **Literature:** it matches the per-group sizes typical of OCT software validation studies
  (≈ 25–60 eyes).

**Analytic check.** At 95% confidence with a finite-population correction (N = 275):
- estimating a group share to ±15 pp needs 38 participants;
- estimating mean age to ±5 years needs 25.

So the subset is suitable for describing and demonstrating the data, not for precise prevalence
estimates.

**Rare subgroups.** A proportional subset of 30 includes rare subgroups by chance only. For a 95%
chance of including at least one, a random sample would need about:
- 136 participants for age ≥ 70;
- 205 for teenagers;
- 91 for high myopia.

So rare extremes were added explicitly as edge cases, outside the core.

## Selection procedure

`select_representatives.py`; seed 0.

1. **Edge cases (5 participants, chosen first and excluded from the core).** One per rule:
   - **High myopia (Rx ≤ −6 D):** `6aa9bd739ab3` (−8 D), chosen because it was already available locally.
   - **Oldest participant.**
   - **Youngest participant.**
   - **Strongest hyperope.**
   - **IPD range:** chosen after step 2, as the participant whose IPD extends the core's IPD
     range the most.

   Ties are broken by fewer raw scans, then by ID.
2. **Core (30 participants).** Two previously examined, locally available participants were
   forced in: `aeaa3e820aa7` and `c3ec94f00f52`.
   - **Objective:** the remaining 28 were chosen to minimise
     J = max(*t*) + 0.01·Σ*t*, where
     *t* = {SMD_age/0.1, SMD_IPD/0.1, KS_age/0.1, KS_IPD/0.1, share error/5 pp}.
     Share errors are taken over visual aid, refraction group and age group, and all terms are
     measured against the 272 candidates.
   - **Search:** 40 restarts from stratified random subsets. Each restart runs 4,000 iterations
     of swap local search: replace one non-forced member at random, and accept the swap if J
     doesn't increase.
3. **Reproducibility and sensitivity.**
   - **Reproducible:** with a fixed seed, the selection is identical on every run.
   - **Not unique:** seeds 0–5 gave equally balanced cores (J = 0.36–0.41; max KS 0.033–0.040;
     share error 1.4–2.0 pp) that share only 3–7 of 30 members.
   - We report seed 0. The membership is one of many equivalent solutions; the balance is what
     the procedure guarantees.

## Result

**35 participants: 30 core + 5 edge cases** (`representatives.csv`, Fig. S3).

| | Population (n = 272) | Core (n = 30) | Core + edges (n = 35) |
|---|---|---|---|
| Age, mean ± SD (range) | 39.5 ± 13.3 (18–74) | 39.3 ± 12.9 (20–70) | 40.1 ± 14.2 (18–74) |
| IPD, mean ± SD (mm) | 63.56 ± 3.48 | 63.57 ± 3.26 | 63.87 ± 3.58 |
| Age 18–29 / 30–39 / 40–49 / 50–59 / 60+ (%) | 28 / 27 / 22 / 14 / 9 | 27 / 27 / 23 / 13 / 10 | 29 / 23 / 23 / 14 / 11 |
| Visual aid none / glasses / contacts (%) | 56 / 33 / 11 | 57 / 33 / 10 | 51 / 31 / 17 |
| Refraction none / myope / high myope / hyperope / other (%) | 56 / 29 / 3 / 8 / 4 | 57 / 30 / 3 / 7 / 3 | 51 / 29 / 6 / 9 / 6 |

**Core balance.** SMD 0.016 for age and 0.002 for IPD; KS distance 0.036 for both; largest
share error 1.4 pp. The core covers 13 of 23 age × refraction strata, including 12 of the 14
with ≥ 5 participants.

**Edge cases.** They widen the ranges to:
- age 18–74;
- IPD 57.5–73.5 mm;
- prescription −8 to +6.25 D.

**How to report statistics.** Use the core for population-level descriptions. Report the edge
cases separately, because adding them shifts the visual-aid and refraction shares by up to
7 pp (contacts: 10% → 17%).

## Limitations

- **Only four variables.** Balance is shown for age, IPD, visual aid and refraction. Other
  characteristics (sex, ethnicity, biometry, image quality) are balanced only to the extent
  that they correlate with these.
- **Assumed emmetropia.** A blank prescription with no visual aid is treated as emmetropic.
- **Not a sample for inference.** The subset serves description and demonstration; the
  population is itself a convenience sample of healthy volunteers.
- **Repeat scans don't add representativeness.** Participants have 5–46 repeat scans each.
  These add images, not independent subjects.

## Files

| File | Content |
|---|---|
| `fetch_demographics.py` | Builds `data/demographics_all.csv` from all release zips (needs `urls.txt`) |
| `sample_size_analysis.py` | Random vs stratified simulation → `figures/representative_sample_size.png` (Fig. S1) |
| `select_representatives.py` | Selection → `representatives.csv`, `balance_table.csv`, `figures/representatives_balance.png` (Fig. S3) |
| `select_representatives.py --size-curve` | Optimised balance vs size → `size_curve.csv`, `figures/optimised_size_curve.png` (Fig. S2) |
| `REPRESENTATIVE_PARTICIPANTS.md` | Earlier exploratory choice of 3 participants (all three are in the final set) |

Run each script from the repo root, e.g. `python representative_selection/select_representatives.py`.
It needs `data/_zip_index.json` and `data/demographics_all.csv`.
