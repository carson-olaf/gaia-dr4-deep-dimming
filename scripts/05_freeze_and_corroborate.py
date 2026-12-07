from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.archive_clients import (
    query_antares_cone,
    query_fink_cone,
    query_irsa_votable,
    query_neowise_lc,
    query_noirlab_desi_dr1,
    query_simbad_bibcodes,
    query_simbad_cone,
    query_spherex_obscore,
    query_vizier_catalog,
    query_ztf_irsa_lc,
)
from src.gaia_cdn import REPO_ROOT


def corroborate_one(row: dict) -> dict:
    sid = int(row["source_id"])
    ra = float(row["ra"])
    dec = float(row["dec"])
    gmag = float(row["phot_g_mean_mag"])
    arm = str(row["arm_label"])

    # 1. SIMBAD novelty & object type
    try:
        sim = query_simbad_cone(ra, dec, radius_arcsec=5.0)
    except Exception:
        sim = []
    sim_id = sim[0]["main_id"] if sim else ""
    sim_otype = sim[0]["otype"] if sim else ""
    sim_nbref = int(sim[0]["nbref"]) if sim and sim[0].get("nbref") is not None else 0
    sim_oid = int(sim[0]["oid"]) if sim and sim[0].get("oid") is not None else None
    sim_bibs = query_simbad_bibcodes(sim_oid) if sim_oid is not None and sim_nbref > 0 else []

    # 2. AllWISE + 2MASS + NEOWISE IR excess & dip-coincident brightening
    try:
        wise = query_irsa_votable("allwise_p3as_psd", "w1mpro,w2mpro,w3mpro,w1sigmpro,w2sigmpro,cc_flags", ra, dec, 3.5, 3)
    except Exception:
        wise = []
    try:
        tmass = query_irsa_votable("fp_psc", "j_m,h_m,k_m,ph_qual", ra, dec, 3.5, 3)
    except Exception:
        tmass = []

    def _f(d: list[dict], k: str) -> float:
        try:
            v = d[0].get(k) if d else None
            return float(v) if v not in (None, "", "null") else np.nan
        except Exception:
            return np.nan

    w1 = _f(wise, "w1mpro")
    w2 = _f(wise, "w2mpro")
    w3 = _f(wise, "w3mpro")
    w1_w2 = w1 - w2 if (np.isfinite(w1) and np.isfinite(w2)) else np.nan
    k_mag = _f(tmass, "k_m")

    # NEOWISE multi-epoch IR check (2014-2024!)
    try:
        neo = query_neowise_lc(ra, dec, radius_arcsec=3.0)
    except Exception:
        neo = pd.DataFrame()
    neo_n = 0
    neo_w1_med = np.nan
    neo_w1_bright_sigma = np.nan
    neo_w1_range = np.nan
    if not neo.empty and "w1mpro" in neo.columns:
        good = neo[(neo["qual_frame"].fillna(0) > 0) & neo["w1mpro"].notna() & neo["w1sigmpro"].notna()].copy()
        neo_n = len(good)
        if neo_n >= 6:
            neo_w1_med = float(good["w1mpro"].median())
            neo_w1_min = float(good["w1mpro"].min())
            neo_w1_max = float(good["w1mpro"].max())
            neo_w1_range = neo_w1_max - neo_w1_min
            sig_min = float(good.loc[good["w1mpro"].idxmin(), "w1sigmpro"])
            neo_w1_bright_sigma = (neo_w1_med - neo_w1_min) / max(0.03, sig_min)

    # 3. Archival spectra: DESI DR1 (NOIRLab TAP) + LAMOST + SPHEREx coverage (IRSA TAP)
    desi = query_noirlab_desi_dr1(ra, dec, radius_arcsec=3.0)
    desi_spec = ""
    if not desi.empty:
        r0 = desi.iloc[0]
        desi_spec = f"{r0.get('spectype','')}/{r0.get('subtype','')}(z={r0.get('z','')})"
    try:
        lamost = query_vizier_catalog("V/156/dr7lrs", ra, dec, radius_arcsec=3.0, max_rows=2)
    except Exception:
        lamost = []
    lamost_spec = lamost[0].get("SubClass", lamost[0].get("Class", "")) if lamost else ""
    spherex_n = query_spherex_obscore(ra, dec, radius_arcsec=10.0)

    # 4. Post-2020 "Dimming Now?" check with STRICT Rubin Saturation Guard!
    # G < 16.0: ZTF (Dec > -30) + ASAS-SN/ATLAS/TESS (skip Rubin — saturates at r ~ 16-17!)
    # G >= 16.5: Rubin public brokers (Fink LSST / ANTARES) + ZTF (Dec > -30)
    live_route = "ZTF_ASASSN_ATLAS_TESS_noRubin" if gmag < 16.5 else "Rubin_Fink_ANTARES_plus_ZTF"

    ztf_n = 0
    ztf_max_dip_mag = np.nan
    ztf_last_mjd = np.nan
    ztf_last_delta = np.nan
    if dec > -30.5:
        try:
            ztf = query_ztf_irsa_lc(ra, dec, radius_arcsec=2.0)
            if not ztf.empty and "mag" in ztf.columns and "mjd" in ztf.columns:
                if "catflags" in ztf.columns:
                    ztf = ztf[ztf["catflags"] == 0]
                if len(ztf) >= 5:
                    ztf_n = len(ztf)
                    # Evaluate deepest dip per filter
                    dips = []
                    last_d = []
                    for filt, fg in ztf.groupby("filtercode") if "filtercode" in ztf.columns else [("all", ztf)]:
                        if len(fg) < 4:
                            continue
                        med = float(fg["mag"].median())
                        dips.append(float(fg["mag"].max() - med))
                        recent = fg.sort_values("mjd").tail(5)
                        last_d.append(float(recent["mag"].median() - med))
                    if dips:
                        ztf_max_dip_mag = max(dips)
                    if last_d:
                        ztf_last_delta = max(last_d)
                    ztf_last_mjd = float(ztf["mjd"].max())
        except Exception:
            pass

    fink_hits = []
    antares_hits = []
    if gmag >= 16.5:
        fink_hits = query_fink_cone(ra, dec, radius_arcsec=3.0)
        antares_hits = query_antares_cone(ra, dec, radius_arcsec=3.0)

    # Known VSX / ASAS-SN variable check via VizieR (B/vsx/vsx, II/366/catalog)
    try:
        vsx = query_vizier_catalog("B/vsx/vsx", ra, dec, radius_arcsec=5.0, max_rows=2)
    except Exception:
        vsx = []
    vsx_type = vsx[0].get("Type", "") if vsx else ""
    vsx_name = vsx[0].get("Name", "") if vsx else ""
    vsx_per = vsx[0].get("Period", "") if vsx else ""

    out = dict(row)
    out.update(
        {
            "simbad_main_id": sim_id,
            "simbad_otype": sim_otype,
            "simbad_nbref": sim_nbref,
            "simbad_bibcodes": ";".join(sim_bibs[:6]),
            "vsx_name": vsx_name,
            "vsx_type": vsx_type,
            "vsx_period": vsx_per,
            "W1mag": round(w1, 3) if np.isfinite(w1) else np.nan,
            "W2mag": round(w2, 3) if np.isfinite(w2) else np.nan,
            "W3mag": round(w3, 3) if np.isfinite(w3) else np.nan,
            "W1_minus_W2": round(w1_w2, 3) if np.isfinite(w1_w2) else np.nan,
            "Kmag_2mass": round(k_mag, 3) if np.isfinite(k_mag) else np.nan,
            "ir_excess_h2": bool(np.isfinite(w1_w2) and w1_w2 > 0.25),
            "neowise_n_epochs": neo_n,
            "neowise_w1_med": round(neo_w1_med, 3) if np.isfinite(neo_w1_med) else np.nan,
            "neowise_w1_range": round(neo_w1_range, 3) if np.isfinite(neo_w1_range) else np.nan,
            "neowise_w1_bright_sigma": round(neo_w1_bright_sigma, 2) if np.isfinite(neo_w1_bright_sigma) else np.nan,
            "desi_dr1_spec": desi_spec,
            "lamost_spec": lamost_spec,
            "spherex_obs_count": spherex_n,
            "live_survey_route": live_route,
            "ztf_n_epochs": ztf_n,
            "ztf_max_dip_mag": round(ztf_max_dip_mag, 3) if np.isfinite(ztf_max_dip_mag) else np.nan,
            "ztf_recent_delta_mag": round(ztf_last_delta, 3) if np.isfinite(ztf_last_delta) else np.nan,
            "ztf_last_mjd": round(ztf_last_mjd, 1) if np.isfinite(ztf_last_mjd) else np.nan,
            "fink_alert_count": len(fink_hits),
            "fink_streams": ",".join(sorted(set(str(h.get("_stream", "")) for h in fink_hits))),
            "antares_loci_count": len(antares_hits),
        }
    )
    print(
        f"  [{arm}] {sid} (G={gmag:.2f}, Dec={dec:+.1f}) | SIMBAD='{sim_id}'({sim_otype}) VSX='{vsx_type}' | "
        f"W1-W2={out['W1_minus_W2']} NEO={neo_n} | ZTF={ztf_n}(d={out['ztf_max_dip_mag']}) Fink={len(fink_hits)} DESI='{desi_spec}'",
        flush=True,
    )
    return out


def main() -> None:
    verify_dir = REPO_ROOT / "verify"
    # Collect Arm 1 & Arm 2 survivors
    frames = []
    for p in sorted(verify_dir.glob("arm1_wd_vetted_*.csv")):
        df = pd.read_csv(p)
        if df.empty:
            continue
        df["source_id"] = df["source_id"].astype("int64")
        surv = df[df["survives_instrumental_vetoes"] == True].copy()
        surv["arm_label"] = "Arm1_WD_" + p.stem.replace("arm1_wd_vetted_", "")
        frames.append(surv)

    a2_path = verify_dir / "arm2_bright_vetted.csv"
    if a2_path.exists():
        df2 = pd.read_csv(a2_path)
        if not df2.empty:
            df2["source_id"] = df2["source_id"].astype("int64")
            surv2 = df2[df2["survives_all_gates"] == True].copy()
            surv2["arm_label"] = "Arm2_Bright"
            frames.append(surv2)

    if not frames:
        raise RuntimeError("No Arm 1 or Arm 2 survivors found to freeze!")

    all_surv = pd.concat(frames, ignore_index=True).drop_duplicates("source_id")
    # Compute frozen DR4 priority ranking BEFORE querying any external / post-2020 survey!
    all_surv["dr4_rank_score"] = (
        all_surv["max_delta_g_med"].fillna(0.0)
        + 0.25 * np.log1p(all_surv["n_dip_scans_a"].fillna(0.0) + all_surv["n_dip_scans_b"].fillna(0.0))
        + np.where(all_surv["dec"] < -30.0, 0.5, 0.0)
        + np.where(all_surv["pre_ztf_dip_a"].fillna(False), 0.3, 0.0)
        + np.where(all_surv["late_dr4_dip_a"].fillna(False), 0.2, 0.0)
    )
    all_surv = all_surv.sort_values(["arm_label", "dr4_rank_score"], ascending=[True, False]).reset_index(drop=True)
    all_surv["frozen_dr4_rank"] = np.arange(1, len(all_surv) + 1)
    all_surv["h1_predicted_recurrence"] = all_surv["late_dr4_dip_a"].fillna(False) | (all_surv["n_dip_vis_periods_a"].fillna(0) >= 2)

    freeze_csv = verify_dir / "frozen_dr4_ranking.csv"
    all_surv.to_csv(freeze_csv, index=False)
    freeze_sha = hashlib.sha256(freeze_csv.read_bytes()).hexdigest()
    (verify_dir / "frozen_dr4_ranking.sha256").write_text(f"{freeze_sha}  frozen_dr4_ranking.csv\n", encoding="utf-8")
    print(f"=== FROZE DR4 RANKING ({len(all_surv)} survivors) BEFORE LIVE CORROBORATION ===")
    print(f"frozen_dr4_ranking.csv SHA-256: {freeze_sha}", flush=True)

    # Corroborate all Arm 1 survivors + top 40 Arm 2 survivors
    arm1_rows = all_surv[all_surv["arm_label"].str.startswith("Arm1")].to_dict("records")
    arm2_rows = all_surv[all_surv["arm_label"] == "Arm2_Bright"].head(40).to_dict("records")
    to_audit = arm1_rows + arm2_rows
    print(f"Running live SIMBAD/VSX/AllWISE/NEOWISE/DESI/LAMOST/ZTF/Rubin-broker corroboration on {len(to_audit)} targets...", flush=True)

    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(corroborate_one, r) for r in to_audit]
        for fut in as_completed(futs):
            results.append(fut.result())

    out_df = pd.DataFrame(results).sort_values("frozen_dr4_rank")
    out_df.to_csv(verify_dir / "corroborated_survivors.csv", index=False)
    print(f"Saved verify/corroborated_survivors.csv ({len(out_df)} rows).", flush=True)


if __name__ == "__main__":
    main()
