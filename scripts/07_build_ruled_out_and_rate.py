from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.gaia_cdn import REPO_ROOT


def load_known_debris_control_ids(verify_dir) -> set[int]:
    ctrl_path = verify_dir / "gate2_controls_table.csv"
    if not ctrl_path.exists():
        return set()
    cdf = pd.read_csv(ctrl_path, dtype={"source_id": "int64"})
    pos_wd = cdf[cdf["control_role"] == "positive_wd"]
    return set(int(x) for x in pos_wd["source_id"].tolist())


def main() -> None:
    verify_dir = REPO_ROOT / "verify"
    known_debris_control_ids = load_known_debris_control_ids(verify_dir)

    ruled_rows = []
    for p in sorted(verify_dir.glob("arm1_wd_vetted_*.csv")):
        df = pd.read_csv(p)
        if df.empty:
            continue
        df["source_id"] = df["source_id"].astype("int64")
        rej = df[df["survives_instrumental_vetoes"] != True].copy()
        for r in rej.to_dict("records"):
            raw_reason = r.get("veto_reasons")
            reasons = "" if pd.isna(raw_reason) else str(raw_reason)
            if r.get("extragalactic_flag"):
                reasons = (reasons + ";extragalactic_qso_or_galaxy").strip(";")
            ruled_rows.append(
                {
                    "source_id": int(r["source_id"]),
                    "arm": "Arm1_WD_" + p.stem.replace("arm1_wd_vetted_", ""),
                    "ra": round(float(r["ra"]), 5),
                    "dec": round(float(r["dec"]), 5),
                    "phot_g_mean_mag": round(float(r["phot_g_mean_mag"]), 3),
                    "max_delta_g_med": r.get("max_delta_g_med"),
                    "n_dip_scans_a": r.get("n_dip_scans_a"),
                    "kuiper_p_2samp": r.get("kuiper_p_2samp"),
                    "rejection_stage": "instrumental_or_extragalactic_veto",
                    "rejection_reason": reasons or "failed_veto",
                }
            )

    a2_path = verify_dir / "arm2_bright_vetted.csv"
    if a2_path.exists():
        df2 = pd.read_csv(a2_path)
        if not df2.empty:
            df2["source_id"] = df2["source_id"].astype("int64")
            rej2 = df2[df2["survives_all_gates"] != True].copy()
            for r in rej2.to_dict("records"):
                raw_reason = r.get("veto_reasons")
                reasons = "" if pd.isna(raw_reason) else str(raw_reason)
                if r.get("rcrb_carbon_veto"):
                    reasons = (reasons + ";rcrb_or_carbon_uca").strip(";")
                ruled_rows.append(
                    {
                        "source_id": int(r["source_id"]),
                        "arm": "Arm2_Bright",
                        "ra": round(float(r["ra"]), 5),
                        "dec": round(float(r["dec"]), 5),
                        "phot_g_mean_mag": round(float(r["phot_g_mean_mag"]), 3),
                        "max_delta_g_med": r.get("max_delta_g_med"),
                        "n_dip_scans_a": r.get("n_dip_scans_a"),
                        "kuiper_p_2samp": r.get("kuiper_p_2samp"),
                        "rejection_stage": "instrumental_or_rcrb_veto",
                        "rejection_reason": reasons or "failed_veto",
                    }
                )

    corr_path = verify_dir / "corroborated_survivors.csv"
    if corr_path.exists():
        cdf = pd.read_csv(corr_path)
        cdf["source_id"] = cdf["source_id"].astype("int64")
        for r in cdf.to_dict("records"):
            otype = str(r.get("simbad_otype") or "").upper()
            vsx_t = str(r.get("vsx_type") or "").upper()
            bad_toks = ("CV", "DN", "AM", "NL", "UG", "EB", "EA", "EW", "BY", "RS", "RR", "CEP", "MIRA", "LPV", "SR", "YSO", "TTAU", "RCB", "QSO", "AGN", "BLAZAR", "NOVA")
            hit_s = [t for t in bad_toks if t in otype.split("*") or otype.startswith(t)]
            hit_v = [t for t in bad_toks if t in vsx_t]
            if hit_s or hit_v:
                ruled_rows.append(
                    {
                        "source_id": int(r["source_id"]),
                        "arm": r.get("arm_label", ""),
                        "ra": round(float(r["ra"]), 5),
                        "dec": round(float(r["dec"]), 5),
                        "phot_g_mean_mag": round(float(r["phot_g_mean_mag"]), 3),
                        "max_delta_g_med": r.get("max_delta_g_med"),
                        "n_dip_scans_a": r.get("n_dip_scans_a"),
                        "kuiper_p_2samp": r.get("kuiper_p_2samp"),
                        "rejection_stage": "simbad_vsx_known_contaminant",
                        "rejection_reason": f"SIMBAD={r.get('simbad_otype','')}|VSX={r.get('vsx_type','')}",
                    }
                )

    ruled_path = verify_dir / "RULED_OUT.csv"
    preserved_rows = []
    if ruled_path.exists():
        existing = pd.read_csv(ruled_path)
        if not existing.empty and "rejection_stage" in existing.columns:
            existing["source_id"] = existing["source_id"].astype("int64")
            preserved_rows = existing[existing["rejection_stage"].astype(str).str.startswith("gate4_")].to_dict("records")

    ruled_rows.extend(preserved_rows)
    ruled_rows = [r for r in ruled_rows if int(r["source_id"]) not in known_debris_control_ids]
    ruled_df = pd.DataFrame(ruled_rows).drop_duplicates(["source_id", "rejection_stage"]) if ruled_rows else pd.DataFrame()
    ruled_df.to_csv(ruled_path, index=False)
    print(f"Saved verify/RULED_OUT.csv ({len(ruled_df)} rows).", flush=True)

    g3_path = verify_dir / "gate3_calibration_summary.json"
    grid_path = verify_dir / "gate3_completeness_grid.csv"
    if not g3_path.exists() or not grid_path.exists():
        return

    g3 = json.loads(g3_path.read_text(encoding="utf-8"))
    grid = pd.read_csv(grid_path)

    def mean_comp(shape: str, depth: float, durs: list[float]) -> float:
        sub = grid[(grid["shape"] == shape) & (np.isclose(grid["depth_frac"], depth)) & (grid["duration_days"].isin(durs))]
        return float(sub["end_to_end_completeness"].mean()) if not sub.empty else 0.0

    summary = {
        "mean_dr4_baseline_yr": float(g3["mean_dr4_baseline_yr"]),
        "completeness_30_365d": {
            "boxcar_d25": round(mean_comp("boxcar", 0.25, [30.0, 100.0, 365.0]), 4),
            "boxcar_d50": round(mean_comp("boxcar", 0.50, [30.0, 100.0, 365.0]), 4),
            "fred_d25": round(mean_comp("asymmetric_fred", 0.25, [30.0, 100.0, 365.0]), 4),
            "fred_d50": round(mean_comp("asymmetric_fred", 0.50, [30.0, 100.0, 365.0]), 4),
        },
        "fp_calibration": {
            "flip_test_nonvar_fp": g3["flip_test_nonvar_fp"],
            "flip_test_nonvar_n": g3["flip_test_nonvar_n"],
            "shuffled_lc_fp": g3["shuffled_lc_fp"],
            "shuffled_lc_trials": g3["shuffled_lc_trials"],
        },
    }
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
