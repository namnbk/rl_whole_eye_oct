"""How many participants make a representative subset of the 276 raw/processed participants?

Population: participants in raw_data with a row in data/demographics_all.csv (275 of 276).
Variables (all the release provides): age, IPD, visual aid, prescription of the scanned (right) eye.

Derived groups
  age_group   18-29 / 30-39 / 40-49 / 50-59 / 60+
  refraction  none (no visual aid, Rx blank: assumed ~emmetropic), myope (-6 < Rx < 0),
              high myope (Rx <= -6), hyperope (Rx > 0), other (Rx 0 / unknown / typo)

For n = 5..120, two ways of choosing n participants are simulated (1000 draws each):
  random      simple random sample
  stratified  proportional allocation over age_group x refraction (largest remainder),
              then random within each stratum
and each sample is compared with the full population:
  SMD         |sample mean - population mean| / population SD, for age and IPD (balance if < 0.1)
  KS D        Kolmogorov-Smirnov distance between sample and population distributions (age, IPD)
  prop. error largest absolute error (percentage points) over visual-aid and refraction shares
  coverage    fraction of non-empty age_group x refraction strata with at least one participant
Reported: the 90th percentile over draws (i.e. "9 times out of 10 the sample is at least this good").

Also printed: analytic sample sizes (with finite-population correction) for estimating a share
to +-10 pp, or mean age to +-3 years, at 95% confidence; and how many random picks are needed to
include each rare subgroup with 95% probability.

Usage (from anywhere): python representative_selection/sample_size_analysis.py
Writes representative_selection/figures/representative_sample_size.png.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent          # representative_selection/
REPO = HERE.parent                              # repo root (data/ lives here)
NS = [5, 6, 8, 10, 12, 15, 20, 25, 30, 35, 40, 50, 60, 70, 80, 100, 120]
DRAWS = 1000
AGE_GROUPS = ["18-29", "30-39", "40-49", "50-59", "60+"]
REFRACTION = ["none", "myope", "high myope", "hyperope", "other"]


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def load_population() -> list[dict]:
    idx = json.loads((REPO / "data" / "_zip_index.json").read_text())
    cats, scans = defaultdict(set), defaultdict(lambda: defaultdict(set))
    for info in idx.values():
        for member, _ in info["members"]:
            if "/" in member:
                pid = member.split("/")[0]
                cats[pid].add(info["category"])
                if len(parts := member.split("/")[1].split("_")) > 2:
                    scans[pid][info["category"]].add(parts[1])
    pop = []
    for r in csv.DictReader(open(REPO / "data" / "demographics_all.csv")):
        if "raw_data" not in cats[r["pid_hash"]]:
            continue
        age, ipd, rx = num(r["age"]), num(r["ipd"]), num(r["prescription_od"])
        rx_typo = rx is not None and abs(rx) > 15   # obvious data-entry typos (-150, +425)
        if rx_typo:
            rx = None
        if r["visual_aid"] == "None" and r["prescription_od"] == "":
            refr = "none"
        elif rx is None or rx == 0:
            refr = "other"
        elif rx <= -6:
            refr = "high myope"
        elif rx < 0:
            refr = "myope"
        else:
            refr = "hyperope"
        ag = None if age is None else AGE_GROUPS[0 if age < 30 else min(int(age) // 10 - 2, 4)]
        pop.append({"pid": r["pid_hash"], "age": age, "ipd": ipd, "aid": r["visual_aid"] or "(blank)",
                    "rx_od": rx, "rx_typo": rx_typo, "refr": refr, "age_group": ag or "?", "stratum": f"{ag}|{refr}",
                    "n_raw": len(scans[r["pid_hash"]]["raw_data"]),
                    "n_processed": len(scans[r["pid_hash"]]["processed_data"])})
    return pop


def stratified(pop, n, rng):
    strata = defaultdict(list)
    for i, p in enumerate(pop):
        strata[p["stratum"]].append(i)
    keys = list(strata)
    quota = np.array([len(strata[k]) for k in keys]) * n / len(pop)
    alloc = np.floor(quota).astype(int)
    for j in np.argsort(-(quota - alloc))[: n - alloc.sum()]:   # largest remainder
        alloc[j] += 1
    pick = []
    for k, a in zip(keys, alloc):
        pick += list(rng.choice(strata[k], size=min(a, len(strata[k])), replace=False))
    return pick


def ks(a, b):
    grid = np.union1d(a, b)
    fa = np.searchsorted(np.sort(a), grid, side="right") / len(a)
    fb = np.searchsorted(np.sort(b), grid, side="right") / len(b)
    return float(np.max(np.abs(fa - fb)))


def metrics(pop, pick):
    s = [pop[i] for i in pick]
    out = {}
    for v in ("age", "ipd"):
        P = np.array([p[v] for p in pop if p[v] is not None])
        S = np.array([p[v] for p in s if p[v] is not None])
        out[f"smd_{v}"] = abs(S.mean() - P.mean()) / P.std()
        out[f"ks_{v}"] = ks(S, P)
    err = 0.0
    for v in ("aid", "refr"):
        cp, cs = Counter(p[v] for p in pop), Counter(p[v] for p in s)
        err = max(err, max(abs(cs[k] / len(s) - cp[k] / len(pop)) for k in cp) * 100)
    out["prop_err_pp"] = err
    strata = {p["stratum"] for p in pop}
    out["coverage"] = len({p["stratum"] for p in s}) / len(strata)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "figures" / "representative_sample_size.png")
    args = ap.parse_args()
    pop = load_population()
    N = len(pop)
    rng = np.random.default_rng(0)
    print(f"population: {N} participants")
    for v in ("aid", "refr", "age_group"):
        print(f"  {v}: " + ", ".join(f"{k} {c} ({c / N:.0%})" for k, c in Counter(p[v] for p in pop).most_common()))
    st = Counter(p["stratum"] for p in pop)
    print(f"  age_group x refraction: {len(st)} non-empty strata, sizes {sorted(st.values(), reverse=True)}")

    res = {m: defaultdict(list) for m in ("random", "stratified")}
    for n in NS:
        for _ in range(DRAWS):
            for m in res:
                pick = rng.choice(N, n, replace=False) if m == "random" else stratified(pop, n, rng)
                for k, v in metrics(pop, pick).items():
                    res[m][(n, k)].append(v)
    keys = ["smd_age", "smd_ipd", "ks_age", "ks_ipd", "prop_err_pp", "coverage"]
    q = {m: {k: [np.percentile(res[m][(n, k)], 10 if k == "coverage" else 90) for n in NS] for k in keys} for m in res}
    print("\n90%-worst-case over 1000 draws (coverage: 10th percentile)")
    for m in res:
        print(f"  {m}")
        print("    n     " + "  ".join(f"{k:>11s}" for k in keys))
        for j, n in enumerate(NS):
            print(f"    {n:<5d} " + "  ".join(f"{q[m][k][j]:11.3f}" for k in keys))

    print(f"\nAnalytic (95% confidence, finite-population correction, N = {N}):")
    fpc = lambda n0: n0 / (1 + (n0 - 1) / N)  # noqa: E731
    for e in (0.15, 0.10, 0.05):
        print(f"  share to +-{e * 100:.0f} pp (worst case p = 0.5): n = {np.ceil(fpc(1.96**2 * 0.25 / e**2)):.0f}")
    sd_age = np.std([p["age"] for p in pop if p["age"] is not None])
    for e in (5, 3, 2):
        print(f"  mean age to +-{e} years (SD {sd_age:.1f}): n = {np.ceil(fpc((1.96 * sd_age / e) ** 2)):.0f}")
    print("\nRandom picks needed to include a subgroup with 95% probability (with replacement approx.):")
    groups = {"60+": lambda p: p["age_group"] == "60+", "70+": lambda p: (p["age"] or 0) >= 70,
              "teens": lambda p: (p["age"] or 99) < 20, "hyperope": lambda p: p["refr"] == "hyperope",
              "high myope": lambda p: p["refr"] == "high myope", "contacts": lambda p: p["aid"] == "Contacts"}
    for g, fn in groups.items():
        k = sum(fn(p) for p in pop)
        print(f"  {g:10s} {k:3d} ({k / N:5.1%}): n = {np.ceil(np.log(0.05) / np.log(1 - k / N)):.0f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    panels = [("SMD (age, IPD), 90th pct", ["smd_age", "smd_ipd"], 0.1, "balance threshold 0.1"),
              ("KS distance (age, IPD), 90th pct", ["ks_age", "ks_ipd"], None, None),
              ("Largest share error, visual aid & refraction (pp), 90th pct", ["prop_err_pp"], 5, "5 pp"),
              ("Strata covered (age group x refraction), 10th pct", ["coverage"], None, None)]
    styles = {"random": "--", "stratified": "-"}
    for a, (title, ks_, thr, lab) in zip(ax.ravel(), panels):
        for m in res:
            for k in ks_:
                a.plot(NS, q[m][k], styles[m], marker="o", ms=3, label=f"{m}: {k}" if len(ks_) > 1 else m)
        if thr:
            a.axhline(thr, color="grey", lw=1, ls=":", label=lab)
        for v in (30, 60):
            a.axvline(v, color="0.85", lw=1, zorder=0)
        a.set_title(title, fontsize=10)
        a.set_xlabel("participants in subset (n)")
        a.legend(fontsize=7)
    fig.suptitle(f"Representativeness vs subset size ({N} participants, {DRAWS} draws per n)")
    args.out.parent.mkdir(exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print(f"\nfigure: {args.out}")


if __name__ == "__main__":
    main()
