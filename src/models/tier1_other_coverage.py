#!/usr/bin/env python3
"""Two extensions of the inventory and coverage results.

tier1    National median 0-100 cm soil carbon stock of salt-marsh and seagrass cores
         against the IPCC Tier 1 defaults of the 2013 Wetlands Supplement (Table 4.11:
         tidal marsh 255, seagrass 108 t C ha-1), for countries with >= 12 cores, with a
         5,000-draw bootstrap interval on each national median. No national extents are
         applied (open global extents for these systems are not used here), so the result
         is a ratio to the default, not a mass.
coverage Share of global extent lying within the region radius (250 km) of a core in a
         tested region: mangroves on Global Mangrove Watch v3 (2020) polygon area, well-
         drained mineral soils on Natural Earth land area (0.25 deg grid, Antarctica and
         Greenland excluded).

Output data/processed/tier1_other_coverage.json
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.neighbors import BallTree

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data/processed"
TIER1 = {"marsh": 255.0, "seagrass": 108.0, "mangrove": 386.0}
MIN_CORES = 12
RADIUS_KM = 250.0


def national(habitat):
    d = pd.read_parquet(PROC / f"biome_{habitat}_d100_training.parquet")
    rng = np.random.default_rng(0); rows = []
    for c, g in d.groupby("country"):
        if len(g) < MIN_CORES:
            continue
        v = g.soc_0_100_Mgha.to_numpy()
        bs = [np.median(rng.choice(v, len(v))) for _ in range(5000)]
        med = float(np.median(v))
        rows.append(dict(country=c, n=len(v), n_sites=int(g[["lat", "lon"]].round(3).drop_duplicates().shape[0]),
                         median=round(med, 1), ci=[round(float(np.quantile(bs, q)), 1) for q in (0.025, 0.975)],
                         ratio=round(med / TIER1[habitat], 2)))
    v = d.soc_0_100_Mgha.to_numpy()
    return dict(default=TIER1[habitat], n_cores=len(d), countries=rows,
                all_cores_median=round(float(np.median(v)), 1),
                all_cores_ratio=round(float(np.median(v)) / TIER1[habitat], 2),
                n_countries_below=sum(r["ratio"] < 1 for r in rows),
                ratio_range=[min(r["ratio"] for r in rows), max(r["ratio"] for r in rows)] if rows else None)


def tested_tree(table):
    d = pd.read_parquet(PROC / table).dropna(subset=["region_id"])
    return BallTree(np.radians(d[["lat", "lon"]].to_numpy()), metric="haversine")


def share_within(tree, lat, lon, w):
    dist, _ = tree.query(np.radians(np.c_[lat, lon]), k=1)
    inside = dist[:, 0] * 6371.0 <= RADIUS_KM
    return float(w[inside].sum() / w.sum())


def main():
    import geopandas as gpd
    out = dict(tier1={h: national(h) for h in ("marsh", "seagrass")})
    print(json.dumps(out["tier1"], indent=1))

    cov = {}
    shp = next((ROOT / "data/raw/gmw_v3").rglob("gmw_v3_2020_vec*.shp"))
    gmw = gpd.read_file(shp)
    area = gmw.to_crs("ESRI:54009").area.to_numpy() / 1e6
    rp = gmw.geometry.representative_point()
    cov["mangrove"] = round(share_within(tested_tree("biome_mangrove_d100_training.parquet"),
                                         rp.y.to_numpy(), rp.x.to_numpy(), area), 3)

    land_shp = next((ROOT / "data/raw/naturalearth").rglob("*land*.shp"), None)
    if land_shp is None:
        adm = next((ROOT / "data/raw/naturalearth").rglob("*admin_0_countries*.shp"))
        land = gpd.read_file(adm)
    else:
        land = gpd.read_file(land_shp)
    lat, lon = np.meshgrid(np.arange(-59.875, 84, 0.25), np.arange(-179.875, 180, 0.25), indexing="ij")
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon.ravel(), lat.ravel()), crs="EPSG:4326")
    on = gpd.sjoin(pts, land[["geometry"]].to_crs("EPSG:4326"), predicate="within", how="inner").index.unique()
    P = pts.loc[on]
    green = (P.geometry.y > 59) & (P.geometry.x > -74) & (P.geometry.x < -10)
    P = P[~green]
    w = np.cos(np.radians(P.geometry.y.to_numpy()))
    cov["well_drained_mineral_land"] = round(share_within(
        tested_tree("biome_wosis_classed_d30_well_drained_soc_training.parquet"),
        P.geometry.y.to_numpy(), P.geometry.x.to_numpy(), w), 3)
    out["coverage_within_250km"] = cov
    print(cov)
    (PROC / "tier1_other_coverage.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {PROC}/tier1_other_coverage.json")


if __name__ == "__main__":
    main()
