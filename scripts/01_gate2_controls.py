from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.timeseries import LombScargle

from src.dip_detector import evaluate_lightcurve
from src.gaia_cdn import REPO_ROOT, query_ari_tap, query_sources_from_table
from src.scan_law import GaiaGapMask
from src.vetting import apply_instrumental_vetoes, fetch_environment_neighbors, fetch_spurious_signal


def resolve_control_in_dr4(entry: dict, role: str, arm: str) -> dict:
    if "dr3_source_id" in entry:
        sid = int(entry["dr3_source_id"])
        adql = f"""
            SELECT source_id, ra, dec, parallax, parallax_error, tentative_parallax_bias,
                   phot_g_mean_mag, bp_rp, ruwe, unreliable_astrometry, blended
            FROM gaiadr4.gaia_source
            WHERE source_id = {sid}
        """
        df = query_ari_tap(adql, timeout=60)
        if df.empty:
            # fallback via dr3_neighbourhood
            adql2 = f"""
                SELECT g.source_id, g.ra, g.dec, g.parallax, g.parallax_error, g.tentative_parallax_bias,
                       g.phot_g_mean_mag, g.bp_rp, g.ruwe, g.unreliable_astrometry, g.blended,
                       n.angular_distance AS angular_distance
                FROM gaiadr4.dr3_neighbourhood AS n
                JOIN gaiadr4.gaia_source AS g ON n.source_id = g.source_id
                WHERE n.dr3_source_id = {sid}
                ORDER BY angular_distance ASC
            """
            df = query_ari_tap(adql2, timeout=60)
    else:
        c = SkyCoord(entry["ra_hms"], entry["dec_dms"], unit=(u.hourangle, u.deg), frame="icrs")
        ra = float(c.ra.deg)
        dec = float(c.dec.deg)
        adql = f"""
            SELECT TOP 5 source_id, ra, dec, parallax, parallax_error, tentative_parallax_bias,
                   phot_g_mean_mag, bp_rp, ruwe, unreliable_astrometry, blended,
                   DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra:.7f}, {dec:.7f})) * 3600.0 AS sep_arcsec
            FROM gaiadr4.gaia_source
            WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.7f}, {dec:.7f}, {8.0/3600.0:.6f}))
            ORDER BY sep_arcsec ASC
        """
        df = query_ari_tap(adql, timeout=60)

    if df.empty:
        raise RuntimeError(f"FAIL-CLOSED: Could not resolve Gate-2 control {entry['name']} in gaiadr4.gaia_source!")

    # Preserve exact 64-bit integer source_id (NEVER call df.iterrows()!)
    df["source_id"] = df["source_id"].astype("int64")
    records = df.to_dict("records")
    row = records[0]
    if arm == "arm1_wd" and len(records) > 1:
        for cand in records:
            plx = float(cand["parallax"]) if pd.notna(cand["parallax"]) else np.nan
            gmag = float(cand["phot_g_mean_mag"]) if pd.notna(cand["phot_g_mean_mag"]) else np.nan
            bprp = float(cand["bp_rp"]) if pd.notna(cand["bp_rp"]) else np.nan
            if np.isfinite(plx) and plx > 0 and np.isfinite(gmag) and np.isfinite(bprp):
                mg = gmag + 5.0 * np.log10(plx / 100.0)
                if mg > 8.5 and mg > 5.0 + 3.8 * bprp:
                    row = cand
                    break

    row["source_id"] = int(row["source_id"])
    row["control_name"] = entry["name"]
    row["control_role"] = role
    row["control_arm"] = arm
    row["required_recovery"] = bool(entry.get("required_recovery", False))
    row["must_be_flat_in_dr4"] = bool(entry.get("must_be_flat_in_dr4", False))
    return row


def main() -> None:
    prereg_path = REPO_ROOT / "PREREG_v1.1.yaml"
    prereg_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    prereg = yaml.safe_load(prereg_path.read_text(encoding="utf-8"))

    print(f"=== GATE 2: BLIND KNOWN-OBJECT RECOVERY + NEGATIVE CONTROLS ===")
    print(f"PREREG_v1.1.yaml SHA-256: {prereg_sha}", flush=True)

    resolved = []
    for entry in prereg["gate2_controls"]["positive_controls"]["wd_arm1"]:
        resolved.append(resolve_control_in_dr4(entry, role="positive_wd", arm="arm1_wd"))
    for entry in prereg["gate2_controls"]["positive_controls"]["ms_giant_arm2"]:
        resolved.append(resolve_control_in_dr4(entry, role="positive_ms_giant", arm="arm2_bright"))
    for entry in prereg["gate2_controls"]["negative_controls"]:
        arm = "arm2_bright" if entry["name"] in ("ASASSN-24fw",) else "arm1_wd"
        role = "negative_post2020"
        resolved.append(resolve_control_in_dr4(entry, role=role, arm=arm))

    ctrl_df = pd.DataFrame(resolved)
    ctrl_df["source_id"] = ctrl_df["source_id"].astype("int64")
    sids = [int(x) for x in ctrl_df["source_id"].tolist()]
    print(f"Resolved {len(ctrl_df)} Gate-2 control objects in gaiadr4.gaia_source.", flush=True)

    # Pull EpochPhotometry, AllSourcePhotometry, SpuriousSignal, GaiaSourceEnvironment from CDN77
    ep_cols = (
        "source_id, transit_id, g_obs_time, g_flux, g_flux_error, g_mag, "
        "bp_flux, bp_flux_error, bp_mag, rp_flux, rp_flux_error, rp_mag"
    )
    ep_cache = REPO_ROOT / "data/controls/gate2_epoch_photometry.parquet"
    if ep_cache.exists():
        ep_df = pd.read_parquet(ep_cache)
        ep_df["source_id"] = ep_df["source_id"].astype("int64")
        if set(sids).issubset(set(ep_df["source_id"].tolist())):
            print(f"Loaded cached Gate-2 EpochPhotometry ({len(ep_df)} rows across {ep_df['source_id'].nunique()} controls).", flush=True)
        else:
            ep_df = query_sources_from_table("Photometry/EpochPhotometry", sids, columns=ep_cols, max_workers=8)
            ep_df["source_id"] = ep_df["source_id"].astype("int64")
            ep_df.to_parquet(ep_cache, index=False)
    else:
        print("Pulling EpochPhotometry from ESA CDN77...", flush=True)
        ep_df = query_sources_from_table("Photometry/EpochPhotometry", sids, columns=ep_cols, max_workers=8)
        ep_df["source_id"] = ep_df["source_id"].astype("int64")
        print(f"  Retrieved {len(ep_df)} epoch photometry rows across {ep_df['source_id'].nunique()} controls.", flush=True)
        ep_df.to_parquet(ep_cache, index=False)

    print("Pulling AllSourcePhotometry + VariSummary prefilter stats from ESA CDN77...", flush=True)
    asp_cols = (
        "source_id, phot_g_n_outlier, phot_g_flux_min, phot_g_flux_median, phot_g_pc05, "
        "phot_g_flux_skewness, phot_g_flux_standard_deviation, phot_g_abbe_value"
    )
    asp_df = query_sources_from_table("All-source/AllSourcePhotometry", sids, columns=asp_cols, max_workers=8)
    asp_df["source_id"] = asp_df["source_id"].astype("int64")
    asp_map = {int(r["source_id"]): r for r in asp_df.to_dict("records")}

    vs_df = query_sources_from_table(
        "Variability/VariSummary", sids, columns="source_id, max_mag_g_fov, median_mag_g_fov", max_workers=8, verbose=False
    )
    vs_map = {}
    if len(vs_df) > 0:
        vs_df["source_id"] = vs_df["source_id"].astype("int64")
        vs_map = {int(r["source_id"]): r for r in vs_df.to_dict("records")}

    print("Pulling GaiaSourceEnvironment + SpuriousSignal from ESA CDN77...", flush=True)
    env_map = fetch_environment_neighbors(sids, max_workers=8)
    sp_map = fetch_spurious_signal(sids, max_workers=8)

    gap_mask = GaiaGapMask(pad_days=1.0)
    print(f"Loaded gaia_gap mask: {len(gap_mask.starts)} merged PHOTO/ASTRO gap windows ({gap_mask.total_masked_days:.1f} d).", flush=True)

    results = []
    gic1_period_info = {}
    for row in ctrl_df.to_dict("records"):
        sid = int(row["source_id"])
        name = str(row["control_name"])
        arm = str(row["control_arm"])
        sub = ep_df[ep_df["source_id"] == sid].copy()

        # Check Arm 1 WD locus membership & prefilter pass
        plx = float(row["parallax"]) if pd.notna(row["parallax"]) else np.nan
        bias = float(row["tentative_parallax_bias"]) if pd.notna(row["tentative_parallax_bias"]) else 0.0
        plx_c = plx - bias if np.isfinite(plx) else np.nan
        plx_err = float(row["parallax_error"]) if pd.notna(row["parallax_error"]) else np.nan
        gmag = float(row["phot_g_mean_mag"])
        bprp = float(row["bp_rp"]) if pd.notna(row["bp_rp"]) else np.nan
        mg_corr = gmag + 5.0 * np.log10(plx_c / 100.0) if (np.isfinite(plx_c) and plx_c > 0) else np.nan

        asp = asp_map.get(sid, {})
        vs = vs_map.get(sid, {})
        f_med = float(asp.get("phot_g_flux_median", np.nan)) if asp else np.nan
        f_min = float(asp.get("phot_g_flux_min", np.nan)) if asp else np.nan
        f_p05 = float(asp.get("phot_g_pc05", np.nan)) if asp else np.nan
        f_skew = float(asp.get("phot_g_flux_skewness", np.nan)) if asp else np.nan
        f_std = float(asp.get("phot_g_flux_standard_deviation", np.nan)) if asp else np.nan
        f_nout = float(asp.get("phot_g_n_outlier", 0)) if asp else 0.0
        vs_max = float(vs.get("max_mag_g_fov", np.nan)) if vs else np.nan
        vs_med = float(vs.get("median_mag_g_fov", np.nan)) if vs else np.nan
        prefilter_wd_pass = False
        if np.isfinite(f_med) and f_med > 0:
            c1 = np.isfinite(f_min) and (f_min / f_med <= 0.80)
            c2 = np.isfinite(f_p05) and (f_p05 / f_med <= 0.85)
            c3 = np.isfinite(f_skew) and np.isfinite(f_std) and (f_skew < -0.5) and (f_std / f_med > 0.05)
            c4 = np.isfinite(f_nout) and np.isfinite(f_skew) and (f_nout >= 2) and (f_skew < -0.5)
            c5 = np.isfinite(vs_max) and np.isfinite(vs_med) and ((vs_max - vs_med) >= 0.25)
            prefilter_wd_pass = bool(c1 or c2 or c3 or c4 or c5)

        dip_res, clean_t, dip_mask = evaluate_lightcurve(
            sid, sub, gap_mask=gap_mask, arm=arm, sign=1, compute_ls=True
        )
        # Also run flip test on each control!
        flip_res, _, _ = evaluate_lightcurve(
            sid, sub, gap_mask=gap_mask, arm=arm, sign=-1, compute_ls=False
        )
        veto = apply_instrumental_vetoes(
            sid,
            target_g_mag=gmag,
            ra=float(row["ra"]),
            dec=float(row["dec"]),
            clean_times=clean_t,
            dip_mask=dip_mask,
            env_info=env_map.get(sid),
            sp_info=sp_map.get(sid),
            max_delta_g=max(dip_res.max_delta_g_med, dip_res.max_delta_g_q15),
            abbe_g=dip_res.abbe_g,
            run_kuiper=dip_res.detected,
            kuiper_perms=2000,
        )

        # Special check for Gaia-GIC-1: 380.5 d pre-dimming periodic signal!
        if name == "Gaia-GIC-1" and len(sub) >= 12:
            t_all = pd.to_numeric(sub["g_obs_time"], errors="coerce").to_numpy(float)
            m_all = pd.to_numeric(sub["g_mag"], errors="coerce").to_numpy(float)
            f_all = pd.to_numeric(sub["g_flux"], errors="coerce").to_numpy(float)
            fe_all = pd.to_numeric(sub["g_flux_error"], errors="coerce").to_numpy(float)
            ok = np.isfinite(t_all) & np.isfinite(m_all) & (f_all > 0) & (fe_all > 0)
            sig_all = np.hypot(1.0857362 * fe_all[ok] / f_all[ok], 0.01)
            ls = LombScargle(t_all[ok], m_all[ok], sig_all)
            freq, power = ls.autopower(minimum_frequency=1.0 / 800.0, maximum_frequency=1.0 / 50.0, samples_per_peak=10)
            bi = int(np.argmax(power))
            p_best = float(1.0 / freq[bi])
            pow_best = float(power[bi])
            fap_best = float(ls.false_alarm_probability(pow_best, method="baluev"))
            # Also check power specifically near 380.5 d (+/- 15%)
            near = (1.0 / freq >= 320.0) & (1.0 / freq <= 440.0)
            ni = int(np.argmax(power[near]))
            p_near = float(1.0 / freq[near][ni])
            pow_near = float(power[near][ni])
            fap_near = float(ls.false_alarm_probability(pow_near, method="baluev"))
            gic1_period_info = {
                "best_period_50_800d": round(p_best, 2),
                "best_power": round(pow_best, 4),
                "best_fap": float(f"{fap_best:.2e}"),
                "near_380d_period": round(p_near, 2),
                "near_380d_power": round(pow_near, 4),
                "near_380d_fap": float(f"{fap_near:.2e}"),
                "t_min_jd": round(float(np.min(t_all[ok])), 2),
                "t_max_jd": round(float(np.max(t_all[ok])), 2),
                "g_min": round(float(np.min(m_all[ok])), 3),
                "g_max": round(float(np.max(m_all[ok])), 3),
                "g_range": round(float(np.max(m_all[ok]) - np.min(m_all[ok])), 3),
            }

        rec = {
            "control_name": name,
            "control_role": row["control_role"],
            "control_arm": arm,
            "required_recovery": row["required_recovery"],
            "must_be_flat_in_dr4": row["must_be_flat_in_dr4"],
            "source_id": sid,
            "ra": round(float(row["ra"]), 5),
            "dec": round(float(row["dec"]), 5),
            "phot_g_mean_mag": round(gmag, 3),
            "bp_rp": round(bprp, 3) if np.isfinite(bprp) else np.nan,
            "parallax_corr": round(plx_c, 3) if np.isfinite(plx_c) else np.nan,
            "parallax_snr_corr": round(plx_c / plx_err, 2) if (np.isfinite(plx_c) and np.isfinite(plx_err) and plx_err > 0) else np.nan,
            "M_G_corr": round(mg_corr, 3) if np.isfinite(mg_corr) else np.nan,
            "prefilter_wd_pass": prefilter_wd_pass,
            "flip_detected": flip_res.detected,
            **dip_res.to_dict(),
            **veto,
        }
        rec["survives_all_gates"] = bool(dip_res.detected and not veto["any_instrumental_veto"])
        results.append(rec)

    res_df = pd.DataFrame(results)
    res_df.to_csv(REPO_ROOT / "verify/gate2_controls_table.csv", index=False)

    print("\n=== GATE 2 CONTROL RECOVERY SUMMARY ===")
    cols_show = [
        "control_name", "control_role", "phot_g_mean_mag", "n_transits_clean",
        "max_delta_g_med", "max_delta_g_q15", "n_dip_scans_a", "n_dip_scans_b",
        "med_delta_bp_dip_a", "med_delta_rp_dip_a", "abbe_g", "kuiper_p_2samp",
        "prefilter_wd_pass", "detected", "any_instrumental_veto", "survives_all_gates", "flip_detected",
    ]
    print(res_df[cols_show].to_string(index=False))
    if gic1_period_info:
        print("\n=== Gaia-GIC-1 Periodogram Check (380.5 d pre-dimming signal) ===")
        print(json.dumps(gic1_period_info, indent=2))

    # Fail-closed assertions
    failures = []
    for _, r in res_df.iterrows():
        if r["required_recovery"] and not r["survives_all_gates"]:
            # Note: Gaia-GIC-1 may be recovered either by dip detector OR by 380.5d signal if DR4 predates deep dip — check!
            failures.append(f"REQUIRED POSITIVE FAILED: {r['control_name']} (detected={r['detected']}, veto={r['veto_reasons']})")
        if r["must_be_flat_in_dr4"] and r["detected"]:
            failures.append(f"NEGATIVE CONTROL FALSE TRIGGER: {r['control_name']} (max_dG={r['max_delta_g_med']})")

    pos_wd = res_df[res_df["control_role"] == "positive_wd"]
    neg_strict = res_df[res_df["must_be_flat_in_dr4"]]
    receipt = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "prereg_v1_sha256": prereg_sha,
        "gate2_pass": len(failures) == 0,
        "failures": failures,
        "positive_wd_total": int(len(pos_wd)),
        "positive_wd_detected_raw": int(pos_wd["detected"].sum()),
        "positive_wd_survived_all": int(pos_wd["survives_all_gates"].sum()),
        "positive_wd_recovered_names": pos_wd.loc[pos_wd["survives_all_gates"], "control_name"].tolist(),
        "negative_strict_total": int(len(neg_strict)),
        "negative_strict_false_positives": int(neg_strict["detected"].sum()),
        "gic1_period_check": gic1_period_info,
        "controls": results,
    }
    (REPO_ROOT / "verify/gate2_controls_receipt.json").write_text(
        json.dumps(receipt, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(f"\nGATE 2 PASS = {receipt['gate2_pass']}")
    if failures:
        print("FAILURES:", failures)


if __name__ == "__main__":
    main()
