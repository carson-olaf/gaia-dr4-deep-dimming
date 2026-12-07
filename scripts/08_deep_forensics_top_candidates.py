from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import astropy.units as u
from astropy.coordinates import SkyCoord

from src.archive_clients import query_irsa_votable, query_vizier_catalog, query_ztf_irsa_lc
from src.gaia_cdn import REPO_ROOT, query_sources_from_table

TOP_ARM1_SIDS = [
    5266565932888683904,  # South -71.1, dG=1.38, 126d, skew=+3.18, WD*, VSX=''
    5411745104625657344,  # South -45.7, dG=0.71, 239d, skew=+2.54, WD*, VSX=''
    4646377710523903104,  # South -69.1, dG=1.08, 1813d, W1-W2=0.48, GALEX WD?
    6775432066175912448,  # South -37.2, dG=0.36, 25d, W1-W2=0.63, GALEX WD?
    4773800555448004992,  # South -48.6, dG=0.33, 194d, Abbe=0.18, GALEX WD?
    207188917421015808,   # North +42.2, dG=1.55, 376d, skew=+4.07, WD?, VSX=''
    2998557775919008384,  # Equat -12.5, dG=0.57, 182d, Abbe=0.15, skew=+4.35, WD*, VSX=''
    1211746751082986880,  # North +18.7, dG=0.69, 52d, skew=+2.19, W1-W2=0.42, WD*, VSX=''
    2212797391765189760,  # North +66.9, dG=0.40, 158d, Abbe=0.13, skew=+1.91, GALEX WD?
]

TOP_ARM2_SIDS = [
    5353424194707211520,  # G=15.98, Dec=-54.2, dG=1.88, Abbe=0.015, W1-W2=1.07, IRAS 10492-5357
    5312193917416564224,  # G=13.78, Dec=-52.8, dG=0.94, Abbe=0.021, W1-W2=0.65, SIMBAD='', VSX=''
    5252400619673721088,  # G=12.56, Dec=-64.3, dG=0.66, Abbe=0.126, W1-W2=0.56, SIMBAD='', VSX=''
    5311058843461824000,  # G=15.40, Dec=-54.3, dG=0.98, Abbe=0.385, W1-W2=0.64, SIMBAD='', VSX=''
    5328409068213559936,  # G=15.79, Dec=-48.8, dG=1.04, skew=+1.73, W1-W2=0.57, SIMBAD='', VSX=''
    5255137613358280576,  # G=15.60, Dec=-59.0, dG=0.75, skew=+1.81, W1-W2=0.54, SIMBAD='', VSX=''
]


def icrs_to_galactic_lb(ra: float, dec: float) -> tuple[float, float]:
    gal = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs").galactic
    return float(gal.l.deg), float(gal.b.deg)


def check_erass1_and_galex_and_catwise(ra: float, dec: float) -> dict:
    # eROSITA eRASS1 main catalog (J/A+A/682/A34/erass1-m), ROSAT 2RXS (J/A+A/588/A103/cat2rxs),
    # CatWISE2020 (II/365/catwise), GALEX GR6+7 (II/335/galex_ais), GF21 WD (J/MNRAS/508/3877/maincat)
    gal_l, _ = icrs_to_galactic_lb(ra, dec)
    res = {}
    for key, cat, rad in [
        ("erass1", "J/A+A/682/A34/erass1-m", 15.0),
        ("rosat_2rxs", "J/A+A/588/A103/cat2rxs", 25.0),
        ("catwise", "II/365/catwise", 3.5),
        ("galex", "II/335/galex_ais", 5.0),
        ("gf21", "J/MNRAS/508/3877/maincat", 3.0),
        ("asassn_var", "II/366/catalog", 5.0),
    ]:
        if key == "erass1" and gal_l <= 180.0:
            res[key] = "outside_footprint"
            continue
        try:
            hits = query_vizier_catalog(cat, ra, dec, radius_arcsec=rad, max_rows=2)
            res[key] = hits[0] if hits else None
        except Exception as exc:
            res[key] = f"ERR:{type(exc).__name__}"
    return res


def check_neowise_tap_fast(ra: float, dec: float) -> dict:
    try:
        rows = query_irsa_votable(
            "neowiser_p1bs_psd",
            "mjd,w1mpro,w1sigmpro,w2mpro,w2sigmpro,qual_frame",
            ra,
            dec,
            radius_arcsec=3.0,
            top_n=1000,
        )
        if not rows:
            return {"n": 0}
        df = pd.DataFrame(rows)
        for c in ["mjd", "w1mpro", "w1sigmpro", "w2mpro", "w2sigmpro", "qual_frame"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        good = df[(df["qual_frame"] > 0) & df["w1mpro"].notna() & df["w1sigmpro"].notna()].copy()
        if len(good) < 4:
            return {"n": len(good)}
        w1_med = float(good["w1mpro"].median())
        w1_min = float(good["w1mpro"].min())
        w1_max = float(good["w1mpro"].max())
        w2_med = float(good["w2mpro"].median()) if good["w2mpro"].notna().any() else np.nan
        sig_min = float(good.loc[good["w1mpro"].idxmin(), "w1sigmpro"])
        mjd_bright = float(good.loc[good["w1mpro"].idxmin(), "mjd"])
        mjd_last = float(good["mjd"].max())
        return {
            "n": len(good),
            "w1_med": round(w1_med, 3),
            "w2_med": round(w2_med, 3) if np.isfinite(w2_med) else None,
            "w1_minus_w2_neo": round(w1_med - w2_med, 3) if np.isfinite(w2_med) else None,
            "w1_range": round(w1_max - w1_min, 3),
            "w1_bright_mag": round(w1_med - w1_min, 3),
            "w1_bright_sigma": round((w1_med - w1_min) / max(0.03, sig_min), 2),
            "mjd_bright": round(mjd_bright, 1),
            "mjd_last": round(mjd_last, 1),
        }
    except Exception as exc:
        return {"n": -1, "err": str(exc)[:100]}


def main() -> None:
    cdf = pd.read_csv(REPO_ROOT / "verify/corroborated_survivors.csv", dtype={"source_id": "int64"})
    all_sids = TOP_ARM1_SIDS + TOP_ARM2_SIDS
    sub_meta = cdf[cdf["source_id"].isin(all_sids)].copy()

    # Load raw EpochPhotometry from cached parquet files
    ep_frames = []
    for p in list((REPO_ROOT / "data/arm1").glob("wd_epoch_phot_*.parquet")) + [REPO_ROOT / "data/arm2/arm2_epoch_phot.parquet"]:
        if p.exists():
            d = pd.read_parquet(p)
            d["source_id"] = d["source_id"].astype("int64")
            ep_frames.append(d[d["source_id"].isin(all_sids)])
    ep_all = pd.concat(ep_frames, ignore_index=True).drop_duplicates(["source_id", "transit_id"])

    # Also pull GaiaSource full astrometry & phot_bp_rp_excess_factor + transit_proc_flags for these 15 stars!
    gs_df = query_sources_from_table(
        "GaiaSource",
        all_sids,
        columns=(
            "source_id, ra, dec, parallax, parallax_error, tentative_parallax_bias, "
            "pmra, pmdec, phot_g_mean_mag, bp_rp, phot_g_mean_flux, phot_bp_mean_flux, phot_rp_mean_flux, "
            "ruwe, ipd_gof_harmonic_amplitude, ipd_frac_multi_peak, blended, astrometric_excess_noise"
        ),
        max_workers=6,
        verbose=False,
    )
    gs_df["source_id"] = gs_df["source_id"].astype("int64")
    gs_map = {int(r["source_id"]): r for r in gs_df.to_dict("records")}

    dossier = []
    for sid in all_sids:
        row_df = sub_meta[sub_meta["source_id"] == sid]
        if row_df.empty:
            continue
        r = row_df.to_dict("records")[0]
        gs = gs_map.get(sid, {})
        ra, dec = float(r["ra"]), float(r["dec"])
        lc = ep_all[ep_all["source_id"] == sid].sort_values("g_obs_time").copy()
        lc["year"] = 2010.0 + lc["g_obs_time"].to_numpy(float) / 365.25
        g = lc["g_mag"].to_numpy(float)
        q10, q25, q50, q75, q90 = [round(float(np.nanpercentile(g, q)), 3) for q in (10, 25, 50, 75, 90)]

        # Deepest 5 transits
        dip_pts = lc.sort_values("g_mag", ascending=False).head(6)[["year", "g_obs_time", "g_mag", "bp_mag", "rp_mag"]].round(3).to_dict("records")

        # External X-ray / IR / GF21 / ASAS-SN / ZTF checks
        ext = check_erass1_and_galex_and_catwise(ra, dec)
        neo = check_neowise_tap_fast(ra, dec)
        ztf_info = {"n": 0}
        if dec > -30.5:
            try:
                zdf = query_ztf_irsa_lc(ra, dec, radius_arcsec=2.5)
                if not zdf.empty and "mag" in zdf.columns:
                    if "catflags" in zdf.columns:
                        zdf = zdf[zdf["catflags"] == 0]
                    if len(zdf) >= 3:
                        by_f = {}
                        for fcode, fg in zdf.groupby("filtercode") if "filtercode" in zdf.columns else [("all", zdf)]:
                            med = float(fg["mag"].median())
                            by_f[str(fcode)] = {
                                "n": len(fg),
                                "med": round(med, 3),
                                "max_dip": round(float(fg["mag"].max() - med), 3),
                                "max_bright": round(float(med - fg["mag"].min()), 3),
                                "mjd_min": round(float(fg["mjd"].min()), 1),
                                "mjd_max": round(float(fg["mjd"].max()), 1),
                                "last5_delta": round(float(fg.sort_values("mjd").tail(5)["mag"].median() - med), 3),
                            }
                        ztf_info = {"n": len(zdf), "by_filter": by_f}
            except Exception as exc:
                ztf_info = {"n": -1, "err": str(exc)[:80]}

        plx = float(gs.get("parallax", np.nan))
        perr = float(gs.get("parallax_error", np.nan))
        bias = float(gs.get("tentative_parallax_bias", 0.0)) if pd.notna(gs.get("tentative_parallax_bias")) else 0.0
        plx_c = plx - bias
        dist_pc_zp = round(1000.0 / plx_c, 1) if plx_c > 0 else np.nan
        dist_pc_raw = round(1000.0 / plx, 1) if plx > 0 else np.nan

        gf_hit = ext.get("gf21") if isinstance(ext.get("gf21"), dict) else {}
        cw_hit = ext.get("catwise") if isinstance(ext.get("catwise"), dict) else {}
        er_raw = ext.get("erass1")
        er_hit = er_raw if isinstance(er_raw, dict) else None
        er_status = "outside_footprint" if er_raw == "outside_footprint" else bool(er_hit)
        rx_hit = ext.get("rosat_2rxs") if isinstance(ext.get("rosat_2rxs"), dict) else None
        gal_hit = ext.get("galex") if isinstance(ext.get("galex"), dict) else {}
        as_hit = ext.get("asassn_var") if isinstance(ext.get("asassn_var"), dict) else {}
        gal_l, gal_b = icrs_to_galactic_lb(ra, dec)

        rec = {
            "source_id": sid,
            "arm": r["arm_label"],
            "frozen_rank": int(r["frozen_dr4_rank"]),
            "ref_epoch": 2017.5,
            "ra": round(ra, 6),
            "dec": round(dec, 6),
            "gal_l_deg": round(gal_l, 4),
            "gal_b_deg": round(gal_b, 4),
            "pmra": round(float(gs.get("pmra", np.nan)), 3) if pd.notna(gs.get("pmra")) else np.nan,
            "pmdec": round(float(gs.get("pmdec", np.nan)), 3) if pd.notna(gs.get("pmdec")) else np.nan,
            "G": round(float(r["phot_g_mean_mag"]), 3),
            "bp_rp": round(float(r["bp_rp"]), 3),
            "M_G_corr": round(float(r["m_g_corr"]), 3),
            "dist_pc_zp": dist_pc_zp,
            "dist_pc_raw": dist_pc_raw,
            "plx_snr_zp": round(plx_c / perr, 2) if perr > 0 else np.nan,
            "plx_snr_raw": round(plx / perr, 2) if perr > 0 else np.nan,
            "ruwe": round(float(gs.get("ruwe", np.nan)), 3) if pd.notna(gs.get("ruwe")) else np.nan,
            "bp_rp_excess_factor": round(float((gs.get("phot_bp_mean_flux", np.nan) + gs.get("phot_rp_mean_flux", np.nan)) / gs.get("phot_g_mean_flux", np.nan)), 3) if pd.notna(gs.get("phot_g_mean_flux")) and gs.get("phot_g_mean_flux", 0) > 0 else np.nan,
            "ipd_harm_amp": round(float(gs.get("ipd_gof_harmonic_amplitude", np.nan)), 4) if pd.notna(gs.get("ipd_gof_harmonic_amplitude")) else np.nan,
            "blended": gs.get("blended"),
            "g_quantiles_10_25_50_75_90": [q10, q25, q50, q75, q90],
            "max_delta_g": r["max_delta_g_med"],
            "n_dip_scans": int(r["n_dip_scans_a"]),
            "dip_span_days": r["dip_span_days_a"],
            "med_dBP": r["med_delta_bp_dip_a"],
            "med_dRP": r["med_delta_rp_dip_a"],
            "abbe_g": r["abbe_g"],
            "skew_g_mag": r["skew_g_mag"],
            "kuiper_p": r["kuiper_p_2samp"],
            "pre_ztf_dip": bool(r["pre_ztf_dip_a"]),
            "late_dr4_dip": bool(r["late_dr4_dip_a"]),
            "simbad_id": r["simbad_main_id"],
            "simbad_otype": r["simbad_otype"],
            "vsx_type": r["vsx_type"],
            "asassn_var_class": as_hit.get("Type", "") if as_hit else "",
            "gf21_Pwd": gf_hit.get("Pwd", ""),
            "gf21_TeffH": gf_hit.get("TeffH", ""),
            "gf21_loggH": gf_hit.get("loggH", ""),
            "erass1_xray_match": er_status,
            "rosat_xray_match": bool(rx_hit),
            "galex_fuv_nuv": [gal_hit.get("FUVmag", ""), gal_hit.get("NUVmag", "")] if gal_hit else None,
            "allwise_W1_W2": r["W1_minus_W2"],
            "catwise_W1_W2": [cw_hit.get("W1mproPM", ""), cw_hit.get("W2mproPM", "")] if cw_hit else None,
            "neowise": neo,
            "spherex_obs_count": int(r["spherex_obs_count"]),
            "ztf_irsa": ztf_info,
            "deepest_6_transits": dip_pts,
        }
        dossier.append(rec)
        print(
            f"  [{rec['arm']:22s}] {sid} (Dec={dec:+6.2f}, G={rec['G']:5.2f}, d={dist_pc_zp}pc, RUWE={rec['ruwe']}, exF={rec['bp_rp_excess_factor']}) "
            f"| Q=[{q10},{q25},{q50},{q75},{q90}] skew={rec['skew_g_mag']:+.2f} | Xray(eRASS1={rec['erass1_xray_match']},2RXS={rec['rosat_xray_match']}) "
            f"| GF21(Pwd={rec['gf21_Pwd']},Teff={rec['gf21_TeffH']}) | NEO={neo.get('n')} (dW1={neo.get('w1_bright_mag')}) | ZTF={ztf_info.get('n')}",
            flush=True,
        )

    out_json = REPO_ROOT / "verify/top15_forensic_dossier.json"
    out_json.write_text(json.dumps(dossier, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Saved {out_json}", flush=True)

    for fig_name, sids_plot, title, nrows, ncols in [
        ("top_wd_candidates.png", TOP_ARM1_SIDS, "Gaia DR4 — Top 9 Uncataloged White-Dwarf Deep Dimming Candidates", 3, 3),
        ("top_arm2_candidates.png", TOP_ARM2_SIDS, "Gaia DR4 — Top 6 Uncataloged Bright (G < 16, RA 1h–11h) Disk-Dipper Candidates", 2, 3),
    ]:
        fig, axes = plt.subplots(nrows, ncols, figsize=(13.5, 3.2 * nrows), dpi=150)
        dmap = {d["source_id"]: d for d in dossier}
        for ax, sid in zip(axes.flat, sids_plot):
            d = dmap.get(sid)
            if not d:
                ax.set_visible(False)
                continue
            lc = ep_all[ep_all["source_id"] == sid].sort_values("g_obs_time")
            yr = 2010.0 + lc["g_obs_time"].to_numpy(float) / 365.25
            g = lc["g_mag"].to_numpy(float)
            bp = lc["bp_mag"].to_numpy(float)
            rp = lc["rp_mag"].to_numpy(float)
            g25 = float(np.nanpercentile(g, 25))
            ax.scatter(yr, g - g25, s=16, color="#111827", label="G", zorder=3)
            ok_b = np.isfinite(bp)
            ok_r = np.isfinite(rp)
            if np.any(ok_b):
                ax.scatter(yr[ok_b], bp[ok_b] - float(np.nanpercentile(bp[ok_b], 25)), s=10, alpha=0.55, color="#2563eb", label="BP")
            if np.any(ok_r):
                ax.scatter(yr[ok_r], rp[ok_r] - float(np.nanpercentile(rp[ok_r], 25)), s=10, alpha=0.55, color="#dc2626", label="RP")
            ax.axhline(0.0, color="#9ca3af", lw=0.8, ls="--")
            ax.axhline(0.30, color="#f59e0b", lw=0.8, ls=":")
            ax.invert_yaxis()
            ax.set_title(
                f"DR4 {sid}\nDec={d['dec']:+.1f}°, G={d['G']:.2f}, dG={d['max_delta_g']:.2f}, skew={d['skew_g_mag']:+.2f}, Kp={d['kuiper_p']:.2f}",
                fontsize=8.2,
                fontweight="bold",
            )
            ax.set_xlabel("Year", fontsize=7.5)
            ax.set_ylabel("Delta mag", fontsize=7.5)
            ax.tick_params(labelsize=7)
        axes.flat[0].legend(fontsize=7.5, loc="lower left")
        fig.suptitle(title, fontsize=11.5, fontweight="bold")
        fig.tight_layout()
        out_p = REPO_ROOT / "figures" / fig_name
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p)
        plt.close(fig)
        print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
