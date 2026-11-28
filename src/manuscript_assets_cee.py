#!/usr/bin/env python3
"""Supplementary tables added for the Communications Earth & Environment build (RewriteCEE).

Reads result JSONs only and writes LaTeX fragments to RewriteCEE/tables/:
  tab_gradient.tex          WoSIS drainage strata: transfer of carbon and pH, ceilings, size-matched draws
  tab_variance_cee.tex      nested variance partition for the WoSIS strata and the carbon-dense systems
  tab_sensitivity_cee.tex   cross-biome sensitivity with the well-drained stratum and its pH and clay
  tab_publishedmap_cee.tex  published map per delta, with the share of cores near its training points
  tab_tier1_soiltype.tex    national-inventory difference under the IPCC soil-type defaults
"""
import json
from pathlib import Path
import statistics as st

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
import os
OUT = ROOT / os.environ.get("MDBC_BUILD", "RewriteCEE") / "tables"   # RewriteGCB for the GCB build


def load(name):
    return json.loads((PROC / name).read_text())


def f2(v):
    return "n/a" if v is None or v != v else f"{v:+.2f}".replace("-", "$-$")


def ci(c):
    return f"[{f2(c[0])}, {f2(c[1])}]"


def foot(ncol, lines):
    """All note lines as one paragraph, so LaTeX wraps them instead of breaking at the source lines."""
    text = " ".join(l.strip() for l in lines)
    return f"\\multicolumn{{{ncol}}}{{@{{}}p{{0.97\\linewidth}}@{{}}}}{{\\footnotesize {text}}}\\\\\n"


def wrap(cols, head, rows, ncol, notes):
    return (f"\\begin{{adjustbox}}{{max width=\\linewidth}}\\begin{{tabular}}{{{cols}}}\n\\toprule\n{head}\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n" + foot(ncol, notes) + "\\end{tabular}\\end{adjustbox}\n")


def summary(tag):
    p = PROC / f"biome_wosis_classed_d30{tag}_results.json"
    return json.loads(p.read_text())["summary"] if p.exists() else None


def tab_gradient():
    wg = load("wetness_gradient.json")
    rows = []
    name = dict(well_drained="Well-drained", hydromorphic="Hydromorphic", fluvic="Fluvic", organic="Organic")
    base = [r for r in wg["strata"] if r["size_matched_to"] != r["size_matched_to"] or r["size_matched_to"] is None]
    for s in ("well_drained", "hydromorphic", "fluvic", "organic"):
        for t in ("soc", "ph"):
            r = next((x for x in base if x["stratum"] == s and x["target"] == t), None)
            if r is None:
                continue
            rows.append(f"{name[s]} & {'carbon' if t == 'soc' else 'pH'} & {r['n']:,} & {r['n_regions']} & "
                        f"{r['random_cv_r2']:.2f} & {f2(r['loro_median_r'])} {ci(r['loro_median_r_ci'])} & "
                        f"{r['r_max']:.2f} \\\\")
    rows.append("\\midrule")
    for size, s in (("5426", "hydromorphic"), ("1613", "fluvic")):
        rs = [summary(f"_well_drained_soc_n{size}_s{k}") for k in range(10)]
        med = [x["loro_median_pearson"] for x in rs if x]
        rows.append(f"Well-drained, size of {name[s].lower()} & carbon & {int(size):,} & & & "
                    f"{f2(st.median(med))} [{f2(min(med))}, {f2(max(med))}] & \\\\")
    head = ("Stratum & Target & Profiles & Regions & Random-CV & Within-region $r$, held-out & Replicate \\\\\n"
            " & & & & $R^2$ & region (95\\% CI) & ceiling \\\\")
    return wrap("llrrrlr", head, rows, 7, [
        "WoSIS profiles split by field drainage class, never by measured carbon; 0--30\\,cm, the identical protocol of the cross-biome benchmark.",
        "Size-matched rows: well-drained profiles subsampled to the size of the wetter stratum, median and range over ten draws.",
        "Organic profiles populate two regions and are reported but not interpreted."])


def tab_variance_cee():
    vp = {r["biome"]: r for f in ("variance_partition.json", "variance_partition_wetness.json",
                                  "variance_partition_fluvic_ph.json") for r in load(f)["rows"]}
    order = [("well_drained", "Well-drained, carbon"), ("well_drained_ph", "Well-drained, pH"),
             ("hydromorphic", "Hydromorphic, carbon"), ("hydromorphic_ph", "Hydromorphic, pH"),
             ("fluvic", "Fluvic, carbon"), ("fluvic_ph", "Fluvic, pH"),
             ("terrestrial_conc", "Random WoSIS subsample, carbon"), ("mangrove", "Mangrove"),
             ("marsh", "Salt marsh"), ("seagrass", "Seagrass"), ("permafrost", "Permafrost")]
    try:
        for r in load("variance_partition_well_drained_extra.json")["rows"]:
            vp[r["biome"]] = r
        order.insert(2, ("well_drained_clay", "Well-drained, clay"))
    except FileNotFoundError:
        pass
    fixed = {}
    for f in ("variance_partition_alpha10.json", "variance_partition_wetness_alpha10.json"):
        try:
            fixed.update({r["biome"]: r["r2_between_regions"] for r in load(f)["rows"]})
        except FileNotFoundError:
            pass
    rows = []
    for k, lab in order:
        r = vp[k]
        pv = r.get("r2_between_p")
        rows.append(f"{lab} & {r['n_regions']} & {100 * r['between_regions']:.0f} & {100 * r['between_sites_within']:.0f} & "
                    f"{100 * r['replicate']:.0f} & {f2(r['r2_between_regions'])} & {'n/a' if pv is None else f'{pv:.3f}'} & {f2(fixed.get(k))} \\\\")
        if k == "fluvic_ph" or k == "terrestrial_conc":
            rows.append("\\midrule")
    head = ("System & Regions & \\multicolumn{3}{c}{Share of variance (\\%)} & $R^2$ of region mean & $P$ & $R^2$, penalty \\\\\n"
            " & & regions & sites & replicates & (held-out region) & & fixed at 10 \\\\")
    return wrap("lrrrrrrr", head, rows, 8, [
        "Nested variance components of the log target. Region means predicted from region-mean covariates by leave-one-region-out",
        "ridge regression with the penalty chosen inside each training fold; $P$ from 199 permutations of the region means.",
        "The random WoSIS subsample (all drainage classes) is the mineral-soil set of Supplementary Table 1."])


def tab_sensitivity_cee():
    def row(lab, base, variants):
        cells = []
        for t in [base] + variants:
            s = summary(t)
            cells.append("n/a" if s is None else f"{f2(s['loro_median_pearson'])} ({s['n_regions']})")
        return f"{lab} & " + " & ".join(cells) + " \\\\"
    wd = "_well_drained_soc"
    rows = [row("Well-drained, carbon", wd, [wd + "_e150", wd + "_e500", wd + "_climate", wd + "_ridge"])]
    old = (OUT / "tab_sensitivity.tex").read_text().splitlines()
    body = [l for l in old if "&" in l and not l.lstrip().startswith(("Biome", "\\multicolumn"))]
    rows += [l.replace("Terr. mineral, conc.", "Random WoSIS subsample, carbon")
              .replace("Terr. mineral, stock", "Random WoSIS subsample, stock") for l in body]
    head = "System & 250 km (base) & 150 km & 500 km & climate only & ridge \\\\"
    return wrap("lrrrrr", head, rows, 6, [
        "Median held-out within-region $r$ (number of regions). Variants change the region radius, restrict covariates to the",
        "nineteen CHELSA bioclimate layers, or replace gradient boosting with ridge regression."])


def tab_publishedmap_cee():
    pm = load("published_map_test.json")
    names = {d["id"]: d["name"] for d in load("figure_data.json")["deltas"]}
    ov = pm["training_overlap"]
    ind = {d["delta_id"]: d for d in ov["per_delta_independent"]}
    rows = []
    for d in pm["per_delta"]:
        i = ind.get(d["delta_id"])
        rows.append(f"{names.get(d['delta_id'], d['delta_id'])} & {d['n']:.0f} & {d['obs_med']:.0f} & {d['map_med']:.0f} & "
                    f"{('%+.0f' % d['bias']).replace('-', '$-$')} & {f2(d['pearson'])} & {100 * ov['per_delta_share_within_indep_km'].get(d['delta_id'], 0):.0f}\\% & "
                    f"{(i['n'] if i else 0):.0f} & {f2(i['pearson']) if i else 'n/a'} \\\\")
    g = pm["global"]
    rows.append("\\midrule")
    rows.append(f"\\textbf{{All deltas}} & {g['n']} & & & {g['median_abs_bias']:.0f}$^{{*}}$ & {f2(g['median_within_delta_pearson'])} & "
                f"{100 * ov['share_within_indep_km']:.0f}\\% & {ov['n_independent']} & {f2(ov['median_within_delta_pearson_independent'])} \\\\")
    head = ("Delta & $n$ & Obs. & Map & Bias & $r$ & Within 1\\,km & \\multicolumn{2}{c}{Cores $>$1\\,km} \\\\\n"
            " & & \\multicolumn{3}{c}{(Mg\\,ha$^{-1}$)} & within & of training & $n$ & $r$ \\\\")
    return wrap("lrrrrrrrr", head, rows, 9, [
        "Mean layer of the v1.2 map (Zenodo 7727569, 2000--2002 epoch) at the benchmark cores. Within 1\\,km of training: share of cores",
        f"within 1\\,km of a point of the map's own training compilation ({100 * ov['share_within_100m']:.0f}\\% lie within 100\\,m). $^{{*}}$median of $|$per-delta bias$|$."])


def tab_concentration():
    """Concentration control: the carbon-dense systems on carbon concentration of the same cores."""
    vs = {r["biome"]: r for r in load("variance_partition.json")["rows"]}
    vc = {r["biome"].replace("_conc", ""): r for r in load("variance_partition_conc.json")["rows"]}
    rows = []
    for k, lab, d in (("mangrove", "Mangrove", 100), ("marsh", "Salt marsh", 30), ("seagrass", "Seagrass", 30)):
        for kind, tag, v in (("stock", "", vs[k]), ("concentration", "_conc", vc[k])):
            sm = load(f"biome_{k}_d{d}{tag}_results.json")["summary"]
            rows.append(f"{lab if kind == 'stock' else ''} & {kind} & {sm['n_cores']:,} & {sm['n_regions']} & "
                        f"{sm['t1_random_r2']:.2f} & {f2(sm['loro_median_pearson'])} {ci(sm['loro_median_pearson_ci'])} & "
                        f"{f2(v['r2_between_regions'])} ({v['r2_between_p']:.3f}) \\\\")
    head = ("System & Target & Cores & Regions & Random-CV & Within-region $r$, held-out & $R^2$ of region mean \\\\\n"
            " & & & & $R^2$ & region (95\\% CI) & ($P$) \\\\")
    return wrap("llrrrlr", head, rows, 7, [
        "Concentration is the thickness-weighted organic-carbon concentration (g\\,kg$^{-1}$) over the depth of the stock (0--100\\,cm mangrove,",
        "0--30\\,cm salt marsh and seagrass), from the same cleaned layers and cores, so bulk density is removed from the target. Mineral soils",
        "are evaluated on concentration throughout. Region-mean $R^2$ as in Supplementary Table~\\ref{stab:variance}."])


def tab_publishedmap23():
    """The 2020 mangrove map of Maxwell et al. (2023) beside the v1.2 update, per delta."""
    a, b = load("published_map_test.json"), load("published_map_test_maxwell2023.json")
    names = {d["id"]: d["name"] for d in load("figure_data.json")["deltas"]}
    B = {d["delta_id"]: d for d in b["per_delta"]}
    rows = []
    for d in a["per_delta"]:
        e = B.get(d["delta_id"])
        rows.append(f"{names.get(d['delta_id'], d['delta_id'])} & {d['n']:.0f} & {d['obs_med']:.0f} & "
                    f"{d['map_med']:.0f} & {('%+.0f' % d['bias']).replace('-', '$-$')} & {f2(d['pearson'])} & "
                    f"{e['map_med']:.0f} & {('%+.0f' % e['bias']).replace('-', '$-$')} & {f2(e['pearson'])} \\\\")
    ga, gb = a["global"], b["global"]
    rows.append("\\midrule")
    rows.append(f"\\textbf{{All deltas}} & {ga['n']} & & & {ga['median_abs_bias']:.0f}$^{{*}}$ & {f2(ga['median_within_delta_pearson'])} & & "
                f"{gb['median_abs_bias']:.0f}$^{{*}}$ & {f2(gb['median_within_delta_pearson'])} \\\\")
    rows.append(f"Cores $>$1\\,km from training & {a['training_overlap']['n_independent']} & & & & "
                f"{f2(a['training_overlap']['median_within_delta_pearson_independent'])} & & & "
                f"{f2(b['training_overlap']['median_within_delta_pearson_independent'])} \\\\")
    head = ("Delta & $n$ & Cores & \\multicolumn{3}{c}{v1.2 update, 2000--2002} & \\multicolumn{3}{c}{Maxwell et al. 2023, 2020} \\\\\n"
            " & & (Mg\\,ha$^{-1}$) & map & bias & $r$ & map & bias & $r$ \\\\")
    return wrap("lrrrrrrrr", head, rows, 9, [
        "Median stocks and mean bias in Mg\\,C\\,ha$^{-1}$ (0--100\\,cm); $r$ is the within-delta correlation. v1.2: Zenodo 7727569, mean layer; 2020 map:",
        "Zenodo 7729492, soc.tha mean layer, read tile by tile. The 2020 map releases no training points, so distance to training uses the",
        "compilation released with v1.2 as a proxy. $^{*}$median of $|$per-delta bias$|$."])


def tab_marshmap():
    """The global tidal-marsh map of Maxwell et al. (2024) against the salt-marsh cores, per region."""
    m = load("published_marsh_map_test.json")
    rows = [f"{r['region_id'].replace('region_', 'Region ')} & {r['n']:.0f} & {r['obs_med']:.0f} & {r['map_med']:.0f} & "
            f"{('%+.0f' % r['bias']).replace('-', '$-$')} & {f2(r['pearson_log'])} \\\\" for r in m["per_region"]]
    rows.append("\\midrule")
    rows.append(f"\\textbf{{All regions}} & {m['n_with_value']} & & & {m['median_abs_region_bias']:.0f}$^{{*}}$ & "
                f"{f2(m['median_within_region_pearson_log'])} \\\\")

    head = ("Region & $n$ & Cores & Map & Bias & $r$ within \\\\\n & & \\multicolumn{3}{c}{(Mg\\,C\\,ha$^{-1}$, 0--30\\,cm)} & region \\\\")
    return wrap("lrrrrr", head, rows, 6, [
        f"Predicted 0--30\\,cm layer (pred0) of Zenodo 17631101 version 2 at the salt-marsh cores of the 250\\,km regions; {m['n_from_neighbour']} cores off the",
        f"30\\,m marsh mask take the nearest valid pixel within {m['search_px']} pixels. $r$ on log stocks, regions with at least five cores. The map was",
        "trained on the MarSOC compilation and the Coastal Carbon Library, the source of these cores, so the comparison is in sample and does",
        f"not test transfer. Spearman correlation of region medians, map against cores: {f2(m['region_median_spearman'])}. $^{{*}}$median of $|$per-region bias$|$."])


def tab_tier1_soiltype():
    s = load("tier1_inventory.json")["summary"]
    rows = [f"Aggregated default, 386 t\\,C\\,ha$^{{-1}}$ (as reported) & {s['sum_tier1_TgC'] / 1000:.2f} & {s['sum_observed_TgC'] / 1000:.2f} & "
            f"{-s['net_diff_TgCO2e'] / 1000:.1f} \\\\"]
    lab = {"default split by soil type (estuarine mineral 286, other organic 471)": "Soil-type defaults, estuarine share from the setting map",
           "every country on the mineral default 286": "Mineral-soil default, 286, everywhere",
           "every country on the organic default 471": "Organic-soil default, 471, everywhere"}
    for k, v in s["tier1_soil_type"].items():
        rows.append(f"{lab[k]} & {v['sum_tier1_TgC'] / 1000:.2f} & {v['sum_observed_TgC'] / 1000:.2f} & {-v['net_diff_TgCO2e'] / 1000:.1f} \\\\")
    head = "Tier 1 default applied & Tier 1 (Pg C) & Cores (Pg C) & Difference (Pg CO$_2$e) \\\\"
    return wrap("lrrr", head, rows, 4, [
        "IPCC 2013 Wetlands Supplement, Table 4.11: 471 (organic), 286 (mineral) and 386 t\\,C\\,ha$^{-1}$ (aggregated, for soils that cannot be",
        "disaggregated). The soil-type split assigns each country's estuarine share of mangrove extent (Zhang et al. 2024) to the mineral default."])


def tab_footprint():
    """Sampling-footprint control: coastal-like sampling imposed on well-drained mineral regions."""
    p = PROC / "footprint_control.json"
    if not p.exists():
        return "% footprint_control.json not built\n"
    d = load("footprint_control.json"); sp = d["spread_by_system"]
    lab = {"mineral": "Well-drained mineral", "mangrove": "Mangrove", "marsh": "Salt marsh",
           "seagrass": "Seagrass", "permafrost": "Permafrost"}
    rows = [f"{lab[k]} & {v['n']:.0f} & {v['n_sites']:.0f} & {v['footprint_km']:.0f} & {v['cov_spread']:.2f} \\\\"
            for k, v in sp.items()]
    part1 = wrap("lrrrr", "System & Cores per region & Sites per region & Footprint (km) & Covariate spread \\\\", rows, 5, [
        "Medians over held-out regions. Footprint, median distance of a region's cores from its median coordinate. Covariate spread,",
        "standard deviation of each of the 28 covariates within a region divided by its standard deviation over all well-drained",
        "mineral profiles, averaged over covariates."])
    m = d["mineral_matched"]
    nm = {"full": "All profiles, uncut",
          "spread_matched": "Train and test regions cut to coastal spread",
          "spread_matched_test_only": "Test region cut, training regions complete",
          "size_matched_random": "Same profile counts, drawn over whole regions",
          "radius_coastal_footprint": "Regions cut to twice the coastal footprint"}
    rows = []
    for k in ("full", "spread_matched", "spread_matched_test_only", "size_matched_random", "radius_coastal_footprint"):
        v = m[k]
        if k == "full":
            rows.append(f"{nm[k]} & {v['n_regions']} & {f2(v['median_r'])} {ci(v['ci'])} & -- & {f2(v.get('level_r2'))} \\\\")
        else:
            nreg = sorted(x["n_regions"] for x in v["draws"]); nr = f"{nreg[0]}--{nreg[-1]}"
            rows.append(f"{nm[k]} & {nr} & {f2(v['median_r'])} [{f2(v['range'][0])}, {f2(v['range'][1])}] & "
                        f"{v['n_draws_ci_above_zero']}/{len(v['draws'])} & {'n/a' if nreg[-1] < 10 else f2(v['median_level_r2'])} \\\\")
    s = d["marsh_without_north_america"]["retrained_without_NAm"]
    rows.append("\\midrule")
    rows.append(f"Salt marsh without North American cores & {s['n_regions']} & {f2(s['median_r'])} {ci(s['ci'])} & -- & {f2(s['level_r2'])} \\\\")
    dose = d["dose_response"]
    part2 = wrap("lrlrr", "Benchmark & Regions & Within-region $r$ & Draws with CI $>0$ & Level $R^2$ \\\\", rows, 5, [
        f"Ten random draws per cut; within-region $r$ is the median over draws with the range of draw medians in brackets",
        f"(bootstrap interval for single runs). Cut regions keep the profiles within the smallest radius (2 to 250\\,km) around a random",
        f"seed profile whose covariate spread reaches the coastal median ({d['coastal_target_spread']:.2f}); regions with fewer than 12 profiles drop out.",
        f"The twice-footprint cut leaves 3 to 9 regions and is not interpreted. Level $R^2$, held-out $R^2$ of the regional mean with the",
        f"penalty chosen inside each training fold, for benchmarks with at least ten regions. Uncut values come from the same code as the cuts. Their level differs from the main analysis (0.78) because the cut runs use the 40 regions of the within-region benchmark; with all 41 regions the same code gives 0.77. Across the 40 mineral regions the",
        f"within-region $r$ was unrelated to covariate spread (Spearman $\\rho$ = {dose['spearman_rho']:.2f}, $P$ = {dose['p']:.2f})."])
    return part1 + "\\par\\vspace{6pt}\n" + part2


def tab_reliability():
    d = load("region_mean_reliability.json")
    nm = dict(mineral="Well-drained mineral", mangrove="Mangrove", marsh="Salt marsh", seagrass="Seagrass",
              permafrost="Permafrost")
    rows = []
    for k in ("mineral", "mangrove", "marsh", "seagrass", "permafrost"):
        v = d[k]; t = d["mineral_thinned"].get(k)
        th = f"{f2(t['median_level_r2'])} [{f2(t['range'][0])}, {f2(t['range'][1])}]" if t else "--"
        rows.append(f"{nm[k]} & {v['n_regions']} & {v['median_sites']:.0f} & {v['median_eff_sites']:.1f} & "
                    f"{v['reliability_mean']:.2f} ({v['reliability_min']:.2f}) & {f2(v['level_r2'])} & "
                    f"{f2(v['level_r2_disattenuated'])} & {th} \\\\")
    return wrap("lrrrrrrr", "System & Regions & Sites & Effective sites & Reliability (min) & Level $R^2$ & Disattenuated & "
                "Mineral thinned \\\\", rows, 8, [
        "Medians over regions for sites. Region means average cores, so effective sites are $n^2/\\sum n_k^2$ for $n$ cores in",
        "sites holding $n_k$ cores each. Reliability, share of the variance of an observed region mean that is between-region",
        "variance, $\\sigma^2_R/(\\sigma^2_R+\\sigma^2_S/n_\\mathrm{eff}+\\sigma^2_C/n)$, from the nested components of",
        "Supplementary Table~\\ref{stab:variance}; mean over regions with the minimum in brackets. Disattenuated, level $R^2$",
        "divided by mean reliability. Mineral thinned, level $R^2$ of well-drained mineral regions thinned to one profile per",
        "site and to the median site count of that system, regions with fewer than four sites dropped; median and range",
        "over ten draws."])


def tab_tier1_other():
    """Salt-marsh and seagrass national medians against their IPCC Tier 1 defaults, with coverage by area."""
    d = load("tier1_other_coverage.json")
    rows = []
    for h, name in (("marsh", "Tidal marsh"), ("seagrass", "Seagrass")):
        t = d["tier1"][h]
        for r in t["countries"]:
            rows.append(f"{name} & {r['country']} & {r['n']} & {r['median']:.0f} [{r['ci'][0]:.0f}, {r['ci'][1]:.0f}] & "
                        f"{t['default']:.0f} & {r['ratio']:.2f} \\\\")
        rows.append(f"{name} & All cores & {t['n_cores']} & {t['all_cores_median']:.0f} & {t['default']:.0f} & {t['all_cores_ratio']:.2f} \\\\")
        rows.append("\\midrule")
    rows = rows[:-1]
    c = d["coverage_within_250km"]
    return wrap("llrrrr", "System & Country & Cores & Median stock [95\\% CI] & Tier 1 & Ratio \\\\", rows, 6, [
        "0--100\\,cm stocks of cores reaching at least 80\\,cm, countries with at least twelve cores; 95\\% bootstrap interval of the median.",
        "Tier 1 defaults from the IPCC 2013 Wetlands Supplement, Table 4.11: tidal marsh aggregated over soil types 255, seagrass (mineral",
        "soils) 108~t\\,C\\,ha$^{-1}$. No national extents are applied, so ratios are not converted to masses. Coverage of the tested regions",
        f"(share of extent within 250\\,km of a core in a held-out region): {100 * c['mangrove']:.0f}\\% of global mangrove area (Global Mangrove",
        f"Watch v3, 2020) and {100 * c['well_drained_mineral_land']:.0f}\\% of ice-free land outside Greenland for well-drained mineral soils."])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in [("tab_concentration", tab_concentration), ("tab_publishedmap23", tab_publishedmap23),
                     ("tab_marshmap", tab_marshmap), ("tab_footprint", tab_footprint), ("tab_reliability", tab_reliability),
                     ("tab_tier1_other", tab_tier1_other),
                     ("tab_gradient", tab_gradient), ("tab_variance_cee", tab_variance_cee),
                     ("tab_sensitivity_cee", tab_sensitivity_cee), ("tab_publishedmap_cee", tab_publishedmap_cee),
                     ("tab_tier1_soiltype", tab_tier1_soiltype)]:
        (OUT / f"{name}.tex").write_text(fn())
        print("wrote", OUT / f"{name}.tex")


if __name__ == "__main__":
    main()
