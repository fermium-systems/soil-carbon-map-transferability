#!/usr/bin/env python3
"""Direct test of the published global tidal-marsh soil-carbon map against the salt-marsh cores.

The map of Maxwell et al. (2024, Nature Communications; Zenodo 17631101, version 2) predicts
the 0-30 cm soil organic carbon stock (Mg C ha-1) at 30 m in 10-degree tiles (pred0.zip).
It is sampled at every salt-marsh core of the benchmark (0-30 cm stocks, biome_marsh_d30)
and compared region by region, in the same 250 km regions used for the transfer test:
within-region Pearson correlation of map and cores, region bias and median levels.

The map was trained on the MarSOC compilation (Maxwell et al. 2023, Zenodo 8414110) AND on the
Coastal Carbon Library (Holmquist et al. 2024), per its Zenodo record. The benchmark salt-marsh
cores are drawn from that same library, so this comparison is an IN-SAMPLE check of the map,
not a test of transfer. Distance to the nearest MarSOC location is still reported, but cores
far from MarSOC are not independent, because the library itself was training data.
The archive is read by HTTP range request (src/acquire/remote_zip.py): only tiles that hold
cores are fetched, one at a time, and nothing is written to disk.
Output: data/processed/published_marsh_map_test.json, published_marsh_map_cores.csv
"""
import glob, json, math, sys
from pathlib import Path
import numpy as np, pandas as pd
from rasterio.io import MemoryFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "acquire"))
import remote_zip

ZIP = "https://zenodo.org/records/17631101/files/pred0.zip"
MARSOC = glob.glob(str(ROOT / "data/external/maxwell2024_marsh/marsoc/x/*/Maxwell_MarSOC_dataset.csv"))
INDEP_KM = 1.0
SEARCH_PX = 2          # cores off the 30 m marsh mask take the nearest valid pixel within 2 px (~60 m)
MIN_CORES = 5          # cores with a map value needed to score a region


def tile(lon, lat):
    """10-degree tile named by its south-west corner, e.g. pred0_80W_50S spans 80-70W, 50-40S."""
    lo, la = int(math.floor(lon / 10) * 10), int(math.floor(lat / 10) * 10)
    return f"pred0/pred0_{abs(lo)}{'E' if lo >= 0 else 'W'}_{abs(la)}{'N' if la >= 0 else 'S'}.tif"


def _nearest_valid(ds, lon, lat):
    """Value at the point, else the nearest valid pixel within SEARCH_PX; (value, moved).
    Reads only a (2*SEARCH_PX+1)^2 window around the core."""
    from rasterio.windows import Window
    r0, c0 = ds.index(lon, lat)
    if not (0 <= r0 < ds.height and 0 <= c0 < ds.width):
        return np.nan, False
    top, left = max(r0 - SEARCH_PX, 0), max(c0 - SEARCH_PX, 0)
    arr = ds.read(1, window=Window(left, top, min(c0 + SEARCH_PX + 1, ds.width) - left,
                                   min(r0 + SEARCH_PX + 1, ds.height) - top)).astype("float64")
    r, c = r0 - top, c0 - left
    ok = lambda v: np.isfinite(v) and v > 0 and (ds.nodata is None or v != ds.nodata)
    if ok(arr[r, c]):
        return float(arr[r, c]), False
    best = None
    for dr in range(-SEARCH_PX, SEARCH_PX + 1):
        for dc in range(-SEARCH_PX, SEARCH_PX + 1):
            rr, cc = r + dr, c + dc
            if 0 <= rr < arr.shape[0] and 0 <= cc < arr.shape[1] and ok(arr[rr, cc]):
                d = dr * dr + dc * dc
                if best is None or d < best[0]:
                    best = (d, float(arr[rr, cc]))
    return (best[1], True) if best else (np.nan, False)


def sample(lons, lats):
    z = remote_zip.open_zip(ZIP); have = {i.filename for i in z.infolist()}
    out = np.full(len(lons), np.nan); moved = np.zeros(len(lons), bool)
    t = pd.Series([tile(x, y) for x, y in zip(lons, lats)])
    for name, idx in t.groupby(t).groups.items():
        if name not in have:
            print(f"  {name}: not in archive ({len(idx)} cores)", flush=True); continue
        with MemoryFile(z.read(name)) as mf, mf.open() as ds:
            for i in idx:
                out[i], moved[i] = _nearest_valid(ds, lons[i], lats[i])
        print(f"  {name}: {len(idx)} cores, {int(np.isfinite(out[idx]).sum())} with a value "
              f"({int(moved[idx].sum())} from a neighbouring pixel)", flush=True)
    return out, moved


def training_km(lats, lons):
    from sklearn.neighbors import BallTree
    m = pd.read_csv(MARSOC[0], usecols=["Latitude", "Longitude"], low_memory=False)
    m = m.apply(pd.to_numeric, errors="coerce").dropna().round(5).drop_duplicates()
    tree = BallTree(np.radians(m[["Latitude", "Longitude"]].to_numpy()), metric="haversine")
    d, _ = tree.query(np.radians(np.c_[lats, lons]), k=1)
    return d[:, 0] * 6371.0


def stats(g):
    o, p = g.soc_0_100_Mgha.to_numpy(), g.map_soc.to_numpy()
    lo, lp = np.log1p(o), np.log1p(p)
    r = float(np.corrcoef(lo, lp)[0, 1]) if len(g) > 2 and lo.std() > 0 and lp.std() > 0 else np.nan
    return pd.Series(dict(n=len(g), obs_med=round(float(np.median(o)), 1), map_med=round(float(np.median(p)), 1),
                          bias=round(float(np.mean(p - o)), 1), pearson_log=round(r, 3)))


def main():
    df = pd.read_parquet(ROOT / "data/processed/biome_marsh_d30_training.parquet").dropna(subset=["region_id"])
    df = df[["core_id", "lat", "lon", "region_id", "soc_0_100_Mgha"]].reset_index(drop=True)
    print(f"sampling Maxwell et al. 2024 marsh map at {len(df)} cores in {df.region_id.nunique()} regions")
    df["map_soc"], df["moved"] = sample(df.lon.to_numpy(), df.lat.to_numpy())
    df["train_km"] = training_km(df.lat.to_numpy(), df.lon.to_numpy())
    df.to_csv(ROOT / "data/processed/published_marsh_map_cores.csv", index=False)
    m = df.dropna(subset=["map_soc"])
    per = m.groupby("region_id")[["soc_0_100_Mgha", "map_soc"]].apply(stats).reset_index(); per = per[per.n >= MIN_CORES]
    ind = m[m.train_km > INDEP_KM]
    per_i = ind.groupby("region_id")[["soc_0_100_Mgha", "map_soc"]].apply(stats).reset_index(); per_i = per_i[per_i.n >= MIN_CORES]
    reg = m.groupby("region_id").agg(o=("soc_0_100_Mgha", "median"), p=("map_soc", "median"))
    out = dict(map="Maxwell et al. 2024 tidal-marsh SOC, 0-30 cm, pred0, Zenodo 17631101 v2",
               in_sample=True,
               note="map trained on MarSOC and the Coastal Carbon Library, the source of these cores",
               n_cores=int(len(df)), n_with_value=int(len(m)), n_from_neighbour=int(m.moved.sum()),
               search_px=SEARCH_PX, n_regions_scored=int(len(per)),
               pooled_pearson_log=round(float(np.corrcoef(np.log1p(m.soc_0_100_Mgha), np.log1p(m.map_soc))[0, 1]), 3),
               median_within_region_pearson_log=round(float(per.pearson_log.median()), 3),
               median_abs_region_bias=round(float(per.bias.abs().median()), 1),
               max_abs_region_bias=round(float(per.bias.abs().max()), 1),
               region_median_spearman=round(float(reg.o.corr(reg.p, method="spearman")), 3),
               share_within_indep_km=round(float((m.train_km <= INDEP_KM).mean()), 3),
               n_far_from_marsoc=int(len(ind)), n_regions_far_from_marsoc=int(len(per_i)),
               median_within_region_pearson_log_far_from_marsoc=(round(float(per_i.pearson_log.median()), 3)
                                                             if len(per_i) else None),
               per_region=per.to_dict("records"), per_region_far_from_marsoc=per_i.to_dict("records"))
    (ROOT / "data/processed/published_marsh_map_test.json").write_text(json.dumps(out, indent=1))
    print(per.to_string(index=False))
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("per_region")}, indent=1))


if __name__ == "__main__":
    main()
