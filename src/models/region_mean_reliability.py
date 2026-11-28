#!/usr/bin/env python3
"""Is the regional level of the carbon-dense systems unpredictable only because their region
means are noisy?

A region mean estimated from few sites and few cores carries sampling error, and that error
caps the held-out R2 any covariate model can reach on observed means. Two checks:

reliability  For each region, the share of the variance of its observed mean that is true
             between-region variance, lambda_r = vR / (vR + vS/n_eff + vC/n_cores), from the
             nested components of variance_partition. Region means average cores, as in
             variance_partition, so n_eff = n_cores^2 / sum(cores per site^2) is the effective
             number of sites behind the mean. The mean of lambda_r over regions is the
             R2 a perfect predictor of the true region level would reach on observed means; the
             observed level R2 divided by it is the disattenuated level R2.
thinned      Well-drained mineral regions thinned to the site count of each carbon-dense system
             (its median sites per region, one profile kept per site, at least four sites), ten
             draws, regional level recomputed with the same nested-penalty ridge.

Output data/processed/region_mean_reliability.json
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data/processed"
sys.path.insert(0, str(ROOT / "src" / "models"))
import soc_lodo as S
from variance_partition import level_r2

TABLES = {"mineral": "biome_wosis_classed_d30_well_drained_soc_training.parquet",
          "mangrove": "soc_training.parquet",
          "marsh": "biome_marsh_d30_training.parquet",
          "seagrass": "biome_seagrass_d30_training.parquet",
          "permafrost": "biome_permafrost_d100_training.parquet"}
FEAT_PREFIX = ("chelsa_", "sg_", "gsoc_", "lulc_", "dist_", "tidal_")


def load(fn):
    df = pd.read_parquet(PROC / fn).dropna(subset=["region_id"]).reset_index(drop=True)
    if "y" not in df:
        df["y"] = np.log1p(df.soc_0_100_Mgha)
    df["site"] = S.site_groups(df)
    return df


def components(df):
    """Raw nested variance components (not shares), as in variance_partition.nested_components."""
    d = df[["y", "region_id", "site"]].rename(columns={"region_id": "r", "site": "s"})
    v_core = float(((d.y - d.groupby("s").y.transform("mean")) ** 2).sum() / max(len(d) - d.s.nunique(), 1))
    sm = d.groupby(["r", "s"]).y.mean().reset_index()
    v_site = max(float(((sm.y - sm.groupby("r").y.transform("mean")) ** 2).sum() / max(len(sm) - sm.r.nunique(), 1))
                 - v_core / d.groupby("s").size().mean(), 0.0)
    rm = sm.groupby("r").y.mean()
    v_region = max(float(rm.var(ddof=1)) - v_site / sm.groupby("r").size().mean(), 0.0)
    return v_region, v_site, v_core


def region_level(df, feats):
    """Core means of y per region and region-mean covariates, as variance_partition uses."""
    sm = df.groupby("region_id").y.mean()
    Xm = df.groupby("region_id")[feats].mean().loc[sm.index].to_numpy(float)
    Xm = np.where(np.isnan(Xm), np.nanmean(Xm, 0), Xm)
    return level_r2(Xm, sm.to_numpy())[0]


def main():
    feats = [c for c in pd.read_parquet(PROC / "soc_training.parquet").columns if c.startswith(FEAT_PREFIX)]
    out = {}
    tabs = {k: load(v) for k, v in TABLES.items()}
    for k, df in tabs.items():
        vR, vS, vC = components(df)
        g = df.groupby("region_id")
        n_sites, n_cores = g.site.nunique(), g.size()
        n_eff = n_cores ** 2 / df.groupby(["region_id", "site"]).size().pow(2).groupby("region_id").sum()
        lam = vR / (vR + vS / n_eff + vC / n_cores)
        f = [c for c in feats if c in df.columns]
        r2 = region_level(df, f)
        out[k] = dict(n_regions=int(len(lam)), median_sites=float(n_sites.median()), median_eff_sites=round(float(n_eff.median()), 1),
                      reliability_mean=round(float(lam.mean()), 3), reliability_min=round(float(lam.min()), 3),
                      level_r2=round(r2, 3), level_r2_disattenuated=round(r2 / float(lam.mean()), 3))
        print(k, out[k], flush=True)

    M = tabs["mineral"]; f = [c for c in feats if c in M.columns]
    thin = {}
    for k in ("mangrove", "marsh", "seagrass", "permafrost"):
        n_s = max(int(round(out[k]["median_sites"])), 4)
        vals = []
        for draw in range(10):
            rng = np.random.default_rng(draw)
            one = M.groupby("site", group_keys=False).apply(lambda g: g.sample(1, random_state=int(rng.integers(1e9))))
            keep = one.groupby("region_id", group_keys=False).apply(
                lambda g: g.sample(min(len(g), n_s), random_state=int(rng.integers(1e9))))
            keep = keep[keep.groupby("region_id").site.transform("nunique") >= 4]
            vals.append(region_level(keep.reset_index(drop=True), f))
        thin[k] = dict(sites_per_region=n_s, median_level_r2=round(float(np.median(vals)), 3),
                       range=[round(float(min(vals)), 3), round(float(max(vals)), 3)])
        print("thinned to", k, thin[k], flush=True)
    out["mineral_thinned"] = thin
    (PROC / "region_mean_reliability.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {PROC}/region_mean_reliability.json")


if __name__ == "__main__":
    main()
