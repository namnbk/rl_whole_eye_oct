"""Select a representative subset of the raw/processed participants: a balanced core + edge cases.

Protocol (see METHODS.md):
  1. Candidates: raw/processed participants with known age, IPD and visual aid, excluding the
     two with implausible prescription entries (|Rx| > 15 D, e.g. -150 / +425: data-entry typos).
  2. Edge cases (outside the core), one per rule:
       high myope         Rx <= -6 D   -> 6aa9bd739ab3 (locally available, Rx -8 D)
       oldest             maximum age
       youngest           minimum age
       strongest hyperope maximum Rx > 0
       (chosen before the core, so they are excluded from it)
       IPD range          chosen after the core: the participant whose IPD extends the core's
                          IPD range the most (furthest below its minimum or above its maximum)
     Ties: fewer raw scans (smaller download), then pid_hash.
  3. Core of N_CORE participants that best matches the population, with the locally available
     aeaa3e820aa7 and c3ec94f00f52 forced in. Objective (lower is better):
         J = max(terms) + 0.01 * sum(terms)
         terms = SMD_age/0.1, SMD_IPD/0.1, KS_age/0.1, KS_IPD/0.1,
                 max share error (pp) over visual aid, refraction and age group / 5
     minimised by swap local search (random swap of one non-fixed member; accept if J does not
     increase), RESTARTS random stratified starts x ITERS swaps, fixed seed -> reproducible.
Outputs (in representative_selection/):
  representatives.csv       one row per selected participant (role, reason, demographics, scans)
  balance_table.csv         population vs core vs core+edges summary statistics
  figures/representatives_balance.png

Usage (from anywhere):
  python representative_selection/select_representatives.py [--n-core 30] [--seed 0]
  python representative_selection/select_representatives.py --size-curve   # size_curve.csv + figure
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sample_size_analysis import AGE_GROUPS, REFRACTION, ks, load_population, stratified  # noqa: E402

FORCED_CORE = ["aeaa3e820aa7", "c3ec94f00f52"]   # locally available, previously examined
LOCAL = {"aeaa3e820aa7", "c3ec94f00f52", "6aa9bd739ab3"}
AIDS = ["None", "Prescription Glasses", "Contacts"]
RESTARTS, ITERS = 40, 4000
GB_PER_PARTICIPANT = 2.915   # one raw scan (anterior+retina+2 waveforms) + its 4 processed files


def tie(p):
    return (p["n_raw"], p["pid"])


def edge_cases(cands: list[dict]) -> list[tuple[dict, str]]:
    """Edge cases chosen before the core (all rules except the IPD one)."""
    by_pid = {p["pid"]: p for p in cands}
    chosen = [(by_pid["6aa9bd739ab3"], "high myope (Rx <= -6 D); locally available")]
    rules = [
        ("oldest participant", lambda p: True, lambda p: -p["age"]),
        ("youngest participant", lambda p: True, lambda p: p["age"]),
        ("strongest hyperope", lambda p: p["rx_od"] is not None and p["rx_od"] > 0, lambda p: -p["rx_od"]),
    ]
    taken = {"6aa9bd739ab3", *FORCED_CORE}
    for reason, ok, key in rules:
        pool = [p for p in cands if ok(p) and p["pid"] not in taken]
        best = min(pool, key=lambda p: (key(p), *tie(p)))
        chosen.append((best, reason))
        taken.add(best["pid"])
    return chosen


def ipd_edge(cands: list[dict], selected: list[dict]) -> tuple[dict, str]:
    """Participant (not yet selected) whose IPD extends the selected IPD range the most."""
    lo, hi = min(p["ipd"] for p in selected), max(p["ipd"] for p in selected)
    taken = {p["pid"] for p in selected}
    pool = [p for p in cands if p["pid"] not in taken]
    best = min(pool, key=lambda p: (-max(lo - p["ipd"], p["ipd"] - hi), *tie(p)))
    side = "below" if best["ipd"] < lo else "above"
    return best, f"extends IPD range ({side} core range {lo:g}-{hi:g} mm)"


def terms(pop: list[dict], sel: list[dict]) -> dict:
    out = {}
    for v in ("age", "ipd"):
        P = np.array([p[v] for p in pop])
        S = np.array([p[v] for p in sel])
        out[f"smd_{v}"] = abs(S.mean() - P.mean()) / P.std()
        out[f"ks_{v}"] = ks(S, P)
    err = 0.0
    for v in ("aid", "refr", "age_group"):
        cp, cs = Counter(p[v] for p in pop), Counter(p[v] for p in sel)
        err = max(err, max(abs(cs[k] / len(sel) - cp[k] / len(pop)) for k in cp) * 100)
    out["share_err_pp"] = err
    return out


def objective(t: dict) -> float:
    x = [t["smd_age"] / 0.1, t["smd_ipd"] / 0.1, t["ks_age"] / 0.1, t["ks_ipd"] / 0.1, t["share_err_pp"] / 5]
    return max(x) + 0.01 * sum(x)


def select_core(pop, pool, forced, n, seed, restarts=RESTARTS, iters=ITERS):
    rng = np.random.default_rng(seed)
    free = [i for i, p in enumerate(pool) if p["pid"] not in forced]
    fixed = [i for i, p in enumerate(pool) if p["pid"] in forced]
    best = None
    for _ in range(restarts):
        start = [i for i in stratified(pool, n, rng) if i not in fixed]
        rng.shuffle(start)
        cur = fixed + start[: n - len(fixed)]
        cur += [i for i in rng.permutation(free) if i not in cur][: n - len(cur)]
        j_cur = objective(terms(pop, [pool[i] for i in cur]))
        for _ in range(iters):
            k = rng.integers(len(fixed), n)             # never swap out a forced member
            new = free[rng.integers(len(free))]
            if new in cur:
                continue
            cand = cur.copy()
            cand[k] = new
            j = objective(terms(pop, [pool[i] for i in cand]))
            if j <= j_cur:
                cur, j_cur = cand, j
        if best is None or j_cur < best[0]:
            best = (j_cur, cur)
    return [pool[i] for i in best[1]]


SIZE_CURVE_NS = [6, 8, 10, 12, 15, 20, 25, 30, 40, 50]


def size_curve(cands, seed):
    """Best balance the optimiser reaches at each subset size (no forced members, no edge cases)."""
    rows = []
    for n in SIZE_CURVE_NS:
        sel = select_core(cands, cands, set(), n, seed, restarts=8, iters=3000)
        t = terms(cands, sel)
        ok = t["smd_age"] < 0.1 and t["smd_ipd"] < 0.1 and t["ks_age"] < 0.1 and t["ks_ipd"] < 0.1 and t["share_err_pp"] < 5
        rows.append({"n": n, **{k: round(v, 4) for k, v in t.items()}, "all_within_thresholds": ok})
        print(f"  n={n:3d}: " + ", ".join(f"{k} {v:.3f}" for k, v in t.items()) + f"  all within thresholds: {ok}", flush=True)
    with open(HERE / "size_curve.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    ns = [r["n"] for r in rows]
    for k, lab in (("smd_age", "SMD age"), ("smd_ipd", "SMD IPD"), ("ks_age", "KS age"), ("ks_ipd", "KS IPD")):
        ax[0].plot(ns, [r[k] for r in rows], marker="o", ms=3, label=lab)
    ax[0].axhline(0.1, color="grey", ls=":", label="threshold 0.1")
    ax[1].plot(ns, [r["share_err_pp"] for r in rows], marker="o", ms=3, color="tab:purple", label="largest share error")
    ax[1].axhline(5, color="grey", ls=":", label="threshold 5 pp")
    for a, yl in ((ax[0], "SMD / KS distance"), (ax[1], "percentage points")):
        a.set_xlabel("subset size (n)")
        a.set_ylabel(yl)
        a.legend(fontsize=8)
    fig.suptitle("Best balance reached by the optimised selection at each subset size")
    fig.savefig(HERE / "figures" / "optimised_size_curve.png", dpi=120)


def summary(pop, name):
    a = np.array([p["age"] for p in pop])
    d = np.array([p["ipd"] for p in pop])
    row = {"set": name, "n": len(pop), "age_mean": a.mean(), "age_sd": a.std(), "age_min": a.min(),
           "age_max": a.max(), "ipd_mean": d.mean(), "ipd_sd": d.std()}
    for v, levels in (("aid", AIDS), ("refr", REFRACTION), ("age_group", AGE_GROUPS)):
        c = Counter(p[v] for p in pop)
        for k in levels:
            row[f"{v}:{k}"] = c[k] / len(pop) * 100
    return row


def plot(pop, core, edges, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    for a, v, lab in ((ax[0, 0], "age", "age (years)"), (ax[0, 1], "ipd", "IPD (mm)")):
        for s, name, st in ((pop, f"population (n={len(pop)})", "-"), (core, f"core (n={len(core)})", "--")):
            x = np.sort([p[v] for p in s])
            a.step(x, np.arange(1, len(x) + 1) / len(x), st, where="post", label=name)
        a.set_xlabel(lab)
        a.set_ylabel("cumulative fraction")
        a.legend(fontsize=8)
        a.set_title(f"{lab}: KS = {ks(np.array([p[v] for p in core]), np.array([p[v] for p in pop])):.3f}")
    a = ax[0, 2]
    a.scatter([p["age"] for p in pop], [p["ipd"] for p in pop], s=10, c="0.8", label="population")
    a.scatter([p["age"] for p in core], [p["ipd"] for p in core], s=28, c="tab:blue", label="core")
    a.scatter([p["age"] for p, _ in edges], [p["ipd"] for p, _ in edges], s=60, marker="^", c="tab:red", label="edge cases")
    loc = [p for p in core + [e for e, _ in edges] if p["pid"] in LOCAL]
    a.scatter([p["age"] for p in loc], [p["ipd"] for p in loc], s=140, facecolors="none", edgecolors="k", label="locally available")
    a.set_xlabel("age (years)")
    a.set_ylabel("IPD (mm)")
    a.legend(fontsize=8, loc="lower right")
    a.set_title("selected participants")
    for a, v, levels in ((ax[1, 0], "age_group", AGE_GROUPS), (ax[1, 1], "aid", AIDS), (ax[1, 2], "refr", REFRACTION)):
        x = np.arange(len(levels))
        for off, s, name in ((-0.2, pop, "population"), (0.2, core, "core")):
            c = Counter(p[v] for p in s)
            a.bar(x + off, [c[k] / len(s) * 100 for k in levels], 0.4, label=name)
        a.set_xticks(x, [k.replace("Prescription ", "") for k in levels], fontsize=8)
        a.set_ylabel("% of set")
        a.set_title({"age_group": "age group", "aid": "visual aid", "refr": "refraction (right eye)"}[v])
        a.legend(fontsize=8)
    fig.suptitle("Representative core vs full population")
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=120)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-core", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size-curve", action="store_true",
                    help="instead: best achievable balance per subset size -> size_curve.csv + figure")
    args = ap.parse_args()

    allpop = load_population()
    complete = [p for p in allpop if p["age"] is not None and p["ipd"] is not None and p["aid"] in AIDS]
    cands = [p for p in complete if not p["rx_typo"]]
    print(f"population {len(allpop)}, complete demographics {len(complete)}, "
          f"candidates after excluding Rx typos {len(cands)}")
    if args.size_curve:
        size_curve(cands, args.seed)
        return
    edges = edge_cases(cands)
    pool = [p for p in cands if p["pid"] not in {e["pid"] for e, _ in edges}]
    core = select_core(cands, pool, set(FORCED_CORE), args.n_core, args.seed)
    edges.append(ipd_edge(cands, core + [e for e, _ in edges]))
    t = terms(cands, core)
    print("core balance: " + ", ".join(f"{k} {v:.3f}" for k, v in t.items()) + f"  objective {objective(t):.3f}")

    rows = []
    for p in sorted(core, key=lambda p: (p["pid"] not in FORCED_CORE, p["age"])):
        rows.append((p, "core", "forced (locally available)" if p["pid"] in FORCED_CORE else "optimised balance"))
    rows += [(p, "edge", reason) for p, reason in edges]
    cols = ["pid_hash", "role", "reason", "age", "ipd", "visual_aid", "rx_od", "refraction", "age_group",
            "n_raw_scans", "n_processed_scans", "locally_available"]
    with open(HERE / "representatives.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for p, role, reason in rows:
            w.writerow([p["pid"], role, reason, int(p["age"]), p["ipd"], p["aid"],
                        "" if p["rx_od"] is None else p["rx_od"], p["refr"], p["age_group"],
                        p["n_raw"], p["n_processed"], "yes" if p["pid"] in LOCAL else "no"])

    table = [summary(cands, "population"), summary(core, "core"), summary(core + [e for e, _ in edges], "core+edges")]
    with open(HERE / "balance_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        for r in table:
            w.writerow({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
    plot(cands, core, edges, HERE / "figures" / "representatives_balance.png")

    new = [p for p, _, _ in rows if p["pid"] not in LOCAL]
    print(f"\n{len(rows)} selected ({len(core)} core + {len(edges)} edge); {len(new)} not available locally "
          f"(~{len(new) * GB_PER_PARTICIPANT:.0f} GB if one scan each were downloaded)")
    for p, role, reason in rows:
        rx = "" if p["rx_od"] is None else f"{p['rx_od']:+g}"
        print(f"  {p['pid']}  {role:4s}  age {p['age']:4.0f}  ipd {p['ipd']:5.1f}  {p['aid']:20s} {rx:>6s} {p['refr']:10s}  "
              f"raw {p['n_raw']:2d}  {reason}")
    for r in table:
        print(f"  {r['set']:11s} n={r['n']:3d} age {r['age_mean']:.1f}±{r['age_sd']:.1f} ipd {r['ipd_mean']:.2f}±{r['ipd_sd']:.2f}  "
              + " ".join(f"{k.split(':')[1]} {r[k]:.0f}%" for k in r if k.startswith(("aid:", "refr:"))))


if __name__ == "__main__":
    main()
