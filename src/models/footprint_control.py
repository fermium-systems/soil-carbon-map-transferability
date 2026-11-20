#!/usr/bin/env python3
"""Sampling-footprint control for the cross-system contrast.

Coastal core compilations cluster at a few sites inside each 250 km region, whereas
soil-survey profiles spread across it. A near-zero within-region correlation could then
reflect a narrow covariate range inside coastal regions rather than the soil system.
This script tests that from the existing training tables (no covariate lake needed):

  spread   per region: spatial footprint, distinct sites, and the within-region spread
           of the 28 covariates (SD of each covariate inside the region divided by its
           global SD over well-drained mineral profiles, averaged over covariates)
  matched  well-drained mineral regions cut to coastal-like footprints and rerun under
           the same leave-one-region-out protocol:
             radius  - profiles within R km of a random seed profile in each region
             spread  - per region, the radius whose covariate spread matches the
                       coastal median spread
  dose     within mineral soils, within-region r against within-region covariate spread
  noNAm    salt marsh with North American cores removed from the benchmark

Outputs data/processed/footprint_control.json (and _regions.csv).
Usage: python3 src/models/footprint_control.py [--draws 5]
"""
import argparse, json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
for sub in ("models", "features", "labels", ""):
    sys.path.insert(0, str(ROOT / "src" / sub))
import soc_lodo as S
from noise_ceiling import variance_components, MIN_REP_SITES

PROC = ROOT / "data/processed"
SYSTEMS = {"mineral": "wosis_classed_d30_well_drained_soc", "mangrove": "mangrove_d100",
           "marsh": "marsh_d30", "seagrass": "seagrass_d30", "permafrost": "permafrost_d100"}
COASTAL = ("mangrove", "marsh", "seagrass")
MIN_REGION = 12
R_EARTH = 6371.0


def feat_cols():
    mang = pd.read_parquet(PROC / "soc_training.parquet")
    return [c for c in mang.columns if c.startswith(("chelsa_", "sg_", "gsoc_", "lulc_", "dist_", "tidal_"))]


def hav_km(lat0, lon0, lat, lon):
    p0, p = np.radians(lat0), np.radians(lat)
    d = np.sin((p - p0) / 2) ** 2 + np.cos(p0) * np.cos(p) * np.sin(np.radians(lon - lon0) / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(np.clip(d, 0, 1)))


def region_spread(g, F, gsd):
    """Footprint and covariate spread of one region."""
    lat0, lon0 = g.lat.median(), g.lon.median()
    dist = hav_km(lat0, lon0, g.lat.to_numpy(), g.lon.to_numpy())
    sd = g[F].std(ddof=0) / gsd
    return dict(n=len(g), n_sites=int(pd.Series(S.site_groups(g)).nunique()),
                footprint_km=float(np.median(dist)), extent90_km=float(np.quantile(dist, 0.9)),
                cov_spread=float(np.nanmean(sd.to_numpy())),
                n_distinct_cov=int(g[F].round(6).drop_duplicates().shape[0]))


def loro(df, F, model="histgb"):
    """Leave-one-region-out within-region Pearson r and replicate ceiling, as biome_transfer."""
    X, y, rid = df[F].to_numpy(), df.y.to_numpy(), df.region_id.to_numpy()
    site = S.site_groups(df); rows = []
    for r in sorted(set(rid)):
        te = rid == r; tr = ~te
        m = S.models()[model]; m.fit(X[tr], y[tr]); yp = m.predict(X[te]); yt = y[te]
        pe = float(np.corrcoef(yt, yp)[0, 1]) if yt.std() > 0 and yp.std() > 0 else np.nan
        s2b, s2w, k, n = variance_components(yt, site[te])
        n_rep = int((pd.Series(site[te]).value_counts() >= 2).sum())
        icc = (s2b / (s2b + s2w)) if (n_rep >= MIN_REP_SITES and np.isfinite(s2w) and (s2b + s2w) > 0) else np.nan
        rows.append(dict(region=r, n=int(te.sum()), pearson=pe, r_max=float(np.sqrt(icc)) if icc == icc else np.nan))
    return pd.DataFrame(rows)


def loro_test_only(full, cut, F, model="histgb"):
    """Train on every other region at full extent, test on the cut version of the held-out region."""
    rows = []
    for r, g in cut.groupby("region_id"):
        tr = full[full.region_id != r]
        m = S.models()[model]; m.fit(tr[F].to_numpy(), tr.y.to_numpy())
        yp, yt = m.predict(g[F].to_numpy()), g.y.to_numpy()
        pe = float(np.corrcoef(yt, yp)[0, 1]) if yt.std() > 0 and yp.std() > 0 else np.nan
        rows.append(dict(region=r, n=len(g), pearson=pe, r_max=np.nan))
    return pd.DataFrame(rows)


def level(df, F):
    """Held-out R2 of the regional mean (nested penalty), as variance_partition.level_r2."""
    import variance_partition as V
    m = df.groupby("region_id")[F + ["y"]].mean()
    Xm = m[F].to_numpy(); Xm = np.where(np.isnan(Xm), np.nanmedian(Xm, 0), Xm)
    return V.level_r2(Xm, m.y.to_numpy())[0]


def boot_ci(a, B=2000, seed=0):
    a = np.asarray([v for v in a if v == v]); rng = np.random.default_rng(seed)
    meds = [np.median(rng.choice(a, len(a))) for _ in range(B)]
    return [round(float(np.quantile(meds, q)), 3) for q in (0.025, 0.975)]


def summarise(R):
    return dict(n_regions=int(R.pearson.notna().sum()), n_cores=int(R.n.sum()),
                median_r=round(float(R.pearson.median()), 3), ci=boot_ci(R.pearson),
                median_r_max=(round(float(R.r_max.median()), 3) if R.r_max.notna().any() else None))


def cut_radius(df, R_km, rng):
    """Keep, in each region, the profiles within R_km of a random seed profile."""
    keep = []
    for r, g in df.groupby("region_id"):
        s = g.iloc[rng.integers(len(g))]
        d = hav_km(s.lat, s.lon, g.lat.to_numpy(), g.lon.to_numpy())
        sub = g[d <= R_km]
        if len(sub) >= MIN_REGION:
            keep.append(sub)
    return pd.concat(keep, ignore_index=True)


def cut_spread(df, F, gsd, target, rng, radii=(2, 5, 10, 20, 35, 50, 75, 100, 150, 250)):
    """Per region, the smallest radius around a random seed whose covariate spread reaches
    the coastal target (or the full region if it never does)."""
    keep = []
    for r, g in df.groupby("region_id"):
        s = g.iloc[rng.integers(len(g))]
        d = hav_km(s.lat, s.lon, g.lat.to_numpy(), g.lon.to_numpy())
        for R_km in radii:
            sub = g[d <= R_km]
            if len(sub) >= MIN_REGION and region_spread(sub, F, gsd)["cov_spread"] >= target:
                break
        if len(sub) >= MIN_REGION:
            keep.append(sub)
    return pd.concat(keep, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=5)
    a = ap.parse_args()
    F = feat_cols()
    tabs = {k: pd.read_parquet(PROC / f"biome_{v}_training.parquet").dropna(subset=["region_id"])
            for k, v in SYSTEMS.items()}
    for k, d in tabs.items():          # biome_transfer keeps the 40 largest regions (numbered by size)
        keep = sorted(d.region_id.unique())[:40]
        tabs[k] = d[d.region_id.isin(keep)].reset_index(drop=True)
    gsd = tabs["mineral"][F].std(ddof=0).replace(0, np.nan)

    # 1. footprint and covariate spread per region
    rows = []
    for k, d in tabs.items():
        res = json.loads((PROC / f"biome_{SYSTEMS[k]}_results.json").read_text())["per_region"]
        pr = {x["region"]: x["pearson"] for x in res}
        for r, g in d.groupby("region_id"):
            rows.append(dict(system=k, region=r, continent=g.continent.mode().iloc[0],
                             pearson=pr.get(r, np.nan), **region_spread(g, F, gsd)))
    REG = pd.DataFrame(rows)
    REG.to_csv(PROC / "footprint_control_regions.csv", index=False)
    spread = {k: {c: round(float(REG[REG.system == k][c].median()), 3)
                  for c in ("n", "n_sites", "footprint_km", "extent90_km", "cov_spread", "n_distinct_cov")}
              for k in SYSTEMS}
    target = float(REG[REG.system.isin(COASTAL)].cov_spread.median())
    coastal_fp = float(REG[REG.system.isin(COASTAL)].footprint_km.median())
    print(pd.DataFrame(spread).T.to_string(), f"\ncoastal median spread {target:.3f}, footprint {coastal_fp:.1f} km", flush=True)

    # 2. dose-response inside mineral soils
    M = REG[REG.system == "mineral"].dropna(subset=["pearson"])
    rho, p = spearmanr(M.cov_spread, M.pearson)
    dose = dict(spearman_rho=round(float(rho), 3), p=round(float(p), 4), n_regions=len(M))
    for k in COASTAL + ("permafrost",):
        C = REG[REG.system == k].dropna(subset=["pearson"])
        if len(C) >= 5:
            rr, pp = spearmanr(C.cov_spread, C.pearson)
            dose[f"{k}_rho"] = round(float(rr), 3); dose[f"{k}_p"] = round(float(pp), 4)
    print("dose:", dose, flush=True)

    # 3. footprint-matched mineral reruns
    mineral = tabs["mineral"]
    out = dict(full=summarise(loro(mineral, F)))
    out["full"]["level_r2"] = round(level(mineral, F), 3)
    print("mineral full", out["full"], flush=True)

    def size_matched(cut, rng):
        """Same number of profiles per region as the cut, drawn at random over the whole region."""
        k = cut.region_id.value_counts()
        return pd.concat([mineral[mineral.region_id == r].sample(int(n), random_state=int(rng.integers(1e9)))
                          for r, n in k.items()], ignore_index=True)

    variants = [("radius_coastal_footprint", lambda rng: cut_radius(mineral, 2 * coastal_fp, rng), "both"),
                ("spread_matched", lambda rng: cut_spread(mineral, F, gsd, target, rng), "both"),
                ("spread_matched_test_only", lambda rng: cut_spread(mineral, F, gsd, target, rng), "test"),
                ("size_matched_random", lambda rng: size_matched(cut_spread(mineral, F, gsd, target, rng), rng), "both")]
    for name, fn, mode in variants:
        draws = []
        for i in range(a.draws):
            sub = fn(np.random.default_rng(100 + i))
            R = loro(sub, F) if mode == "both" else loro_test_only(mineral, sub, F)
            sp = [region_spread(g, F, gsd) for _, g in sub.groupby("region_id")]
            s = summarise(R)
            s.update(median_cov_spread=round(float(np.median([x["cov_spread"] for x in sp])), 3),
                     median_footprint_km=round(float(np.median([x["footprint_km"] for x in sp])), 1))
            if mode == "both" and sub.region_id.nunique() >= 10:
                s["level_r2"] = round(level(sub, F), 3)
            draws.append(s); print(name, i, s, flush=True)
        D = pd.DataFrame(draws)
        out[name] = dict(draws=draws, median_r=round(float(D.median_r.median()), 3),
                         range=[round(float(D.median_r.min()), 3), round(float(D.median_r.max()), 3)],
                         n_draws_ci_above_zero=int(sum(x["ci"][0] > 0 for x in draws)),
                         median_level_r2=(round(float(D.level_r2.median()), 3) if "level_r2" in D else None))

    # 4. salt marsh without North America
    marsh = tabs["marsh"]
    res = json.loads((PROC / f"biome_{SYSTEMS['marsh']}_results.json").read_text())["per_region"]
    non = [x["pearson"] for x in res if x["continent"] != "N.America" and x["pearson"] is not None
           and x["pearson"] == x["pearson"]]
    noNAm = dict(full_model_nonNAm_regions=dict(n_regions=len(non), median_r=round(float(np.median(non)), 3),
                                                ci=boot_ci(non)))
    sub = marsh[marsh.continent != "N.America"].reset_index(drop=True)
    noNAm["retrained_without_NAm"] = summarise(loro(sub, F))
    noNAm["retrained_without_NAm"]["level_r2"] = round(level(sub, F), 3)
    noNAm["all_regions_level_r2_same_code"] = round(level(marsh, F), 3)
    print("marsh noNAm", noNAm, flush=True)

    (PROC / "footprint_control.json").write_text(json.dumps(dict(
        spread_by_system=spread, coastal_target_spread=round(target, 3), coastal_footprint_km=round(coastal_fp, 1),
        dose_response=dose, mineral_matched=out, marsh_without_north_america=noNAm), indent=1))
    print(f"wrote {PROC}/footprint_control.json")


if __name__ == "__main__":
    main()
