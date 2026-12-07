from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
import pandas as pd
from astropy.timeseries import LombScargle

from src.scan_law import GaiaGapMask

FLUX_TO_MAG_ERR_FACTOR = 1.0857362047581294


@dataclass
class DipResult:
    source_id: int
    arm: str
    sign: int
    n_transits_raw: int
    n_transits_clean: int
    n_gap_masked: int
    baseline_g_med: float
    baseline_g_q15: float
    baseline_bp_med: float
    baseline_rp_med: float
    max_delta_g_med: float
    max_delta_g_q15: float
    max_flux_drop_frac: float
    max_z_g: float
    abbe_g: float
    skew_g_mag: float
    n_dip_transits_a: int
    n_dip_scans_a: int
    n_dip_vis_periods_a: int
    dip_span_days_a: float
    first_dip_jd_a: float
    last_dip_jd_a: float
    pre_ztf_dip_a: bool
    late_dr4_dip_a: bool
    med_delta_g_dip_a: float
    med_delta_bp_dip_a: float
    med_delta_rp_dip_a: float
    med_z_bp_dip_a: float
    med_z_rp_dip_a: float
    bp_rp_valid_n_a: int
    bp_rp_both_pos_frac_a: float
    bp_rp_pass_a: bool
    mode_a_pass: bool
    n_dip_scans_b: int
    dip_span_days_b: float
    med_delta_bp_dip_b: float
    med_delta_rp_dip_b: float
    mode_b_pass: bool
    detected: bool
    best_ls_period_days: float
    best_ls_power: float
    best_ls_fap: float
    ls_sinusoid_r2: float
    periodic_eb_veto: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_abbe(times: np.ndarray, values: np.ndarray) -> float:
    if len(values) < 4:
        return np.nan
    order = np.argsort(times)
    v = values[order]
    var = float(np.sum((v - np.mean(v)) ** 2))
    if var <= 0.0:
        return np.nan
    diffs = np.diff(v)
    return float(0.5 * np.sum(diffs ** 2) / var)


def cluster_scans(times: np.ndarray, gap_days: float = 0.15) -> list[np.ndarray]:
    if len(times) == 0:
        return []
    order = np.argsort(times)
    t_sorted = times[order]
    clusters: list[list[int]] = [[int(order[0])]]
    for k in range(1, len(order)):
        if t_sorted[k] - t_sorted[k - 1] <= gap_days:
            clusters[-1].append(int(order[k]))
        else:
            clusters.append([int(order[k])])
    return [np.array(c, dtype=int) for c in clusters]


def compute_lomb_scargle(
    times: np.ndarray, mags: np.ndarray, errs: np.ndarray, p_min: float = 0.2, p_max: float = 1000.0
) -> tuple[float, float, float, float]:
    if len(times) < 12 or (np.max(times) - np.min(times)) < 10.0:
        return np.nan, np.nan, 1.0, 0.0
    ls = LombScargle(times, mags, errs)
    freq, power = ls.autopower(minimum_frequency=1.0 / p_max, maximum_frequency=1.0 / p_min, samples_per_peak=5)
    if len(power) == 0:
        return np.nan, np.nan, 1.0, 0.0
    best_i = int(np.argmax(power))
    best_f = float(freq[best_i])
    best_p = float(1.0 / best_f)
    best_pow = float(power[best_i])
    try:
        fap = float(ls.false_alarm_probability(best_pow, method="baluev"))
    except Exception:
        fap = 1.0
    model = ls.model(times, best_f)
    ss_res = float(np.sum((mags - model) ** 2))
    ss_tot = float(np.sum((mags - np.mean(mags)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return best_p, best_pow, fap, r2


def evaluate_lightcurve(
    source_id: int,
    lc_df: pd.DataFrame,
    gap_mask: GaiaGapMask | None = None,
    arm: str = "arm1_wd",
    sign: int = 1,
    compute_ls: bool = False,
) -> tuple[DipResult, np.ndarray, np.ndarray]:
    """
    Evaluate a Gaia DR4 EpochPhotometry light curve under frozen PREREG_v1.1.yaml cuts.
    sign = +1 detects dips (faintward delta_mag > 0); sign = -1 is exact symmetric flip test (brightenings).
    Returns (DipResult, clean_g_obs_times, dip_mask_on_clean).
    """
    if arm == "arm1_wd":
        min_dg_a = 0.30
        min_dbp_a = 0.15
        min_drp_a = 0.15
        min_span_a = 0.0
    else:
        min_dg_a = 0.176
        min_dbp_a = 0.08
        min_drp_a = 0.08
        min_span_a = 2.0

    n_raw = len(lc_df)
    if n_raw == 0:
        return _empty_result(source_id, arm, sign, 0, 0), np.array([]), np.array([], dtype=bool)

    t_g = pd.to_numeric(lc_df["g_obs_time"], errors="coerce").to_numpy(dtype=np.float64)
    f_g = pd.to_numeric(lc_df["g_flux"], errors="coerce").to_numpy(dtype=np.float64)
    fe_g = pd.to_numeric(lc_df["g_flux_error"], errors="coerce").to_numpy(dtype=np.float64)
    m_g = pd.to_numeric(lc_df["g_mag"], errors="coerce").to_numpy(dtype=np.float64)

    f_bp = pd.to_numeric(lc_df["bp_flux"], errors="coerce").to_numpy(dtype=np.float64)
    fe_bp = pd.to_numeric(lc_df["bp_flux_error"], errors="coerce").to_numpy(dtype=np.float64)
    m_bp = pd.to_numeric(lc_df["bp_mag"], errors="coerce").to_numpy(dtype=np.float64)

    f_rp = pd.to_numeric(lc_df["rp_flux"], errors="coerce").to_numpy(dtype=np.float64)
    fe_rp = pd.to_numeric(lc_df["rp_flux_error"], errors="coerce").to_numpy(dtype=np.float64)
    m_rp = pd.to_numeric(lc_df["rp_mag"], errors="coerce").to_numpy(dtype=np.float64)

    valid_g = np.isfinite(t_g) & np.isfinite(m_g) & np.isfinite(f_g) & (f_g > 0) & np.isfinite(fe_g) & (fe_g > 0)
    if gap_mask is not None:
        in_gap = np.zeros(n_raw, dtype=bool)
        in_gap[valid_g] = gap_mask.is_in_gap(t_g[valid_g])
        n_gap = int(np.sum(in_gap & valid_g))
        clean = valid_g & (~in_gap)
    else:
        n_gap = 0
        clean = valid_g

    n_clean = int(np.sum(clean))
    if n_clean < 6:
        return _empty_result(source_id, arm, sign, n_raw, n_gap), t_g[clean], np.zeros(n_clean, dtype=bool)

    t_c = t_g[clean]
    m_c = m_g[clean]
    f_c = f_g[clean]
    fe_c = fe_g[clean]
    sig_g = np.hypot(FLUX_TO_MAG_ERR_FACTOR * (fe_c / f_c), 0.01)

    m_bp_c = m_bp[clean]
    f_bp_c = f_bp[clean]
    fe_bp_c = fe_bp[clean]
    valid_bp = np.isfinite(m_bp_c) & np.isfinite(f_bp_c) & (f_bp_c > 0) & np.isfinite(fe_bp_c) & (fe_bp_c > 0)
    sig_bp = np.full(n_clean, np.nan, dtype=np.float64)
    sig_bp[valid_bp] = np.hypot(FLUX_TO_MAG_ERR_FACTOR * (fe_bp_c[valid_bp] / f_bp_c[valid_bp]), 0.015)

    m_rp_c = m_rp[clean]
    f_rp_c = f_rp[clean]
    fe_rp_c = fe_rp[clean]
    valid_rp = np.isfinite(m_rp_c) & np.isfinite(f_rp_c) & (f_rp_c > 0) & np.isfinite(fe_rp_c) & (fe_rp_c > 0)
    sig_rp = np.full(n_clean, np.nan, dtype=np.float64)
    sig_rp[valid_rp] = np.hypot(FLUX_TO_MAG_ERR_FACTOR * (fe_rp_c[valid_rp] / f_rp_c[valid_rp]), 0.015)

    # Symmetric out-of-transit continuum baseline: Q25 for dips (sign=+1), Q75 for brightenings (sign=-1)
    q_a = 25.0 if sign == 1 else 75.0
    q_b = 15.0 if sign == 1 else 85.0
    base_g_med = float(np.percentile(m_c, q_a))
    base_g_long = float(np.percentile(m_c, q_b))
    base_bp_med = float(np.percentile(m_bp_c[valid_bp], q_a)) if np.sum(valid_bp) >= 4 else np.nan
    base_rp_med = float(np.percentile(m_rp_c[valid_rp], q_a)) if np.sum(valid_rp) >= 4 else np.nan
    base_bp_long = float(np.percentile(m_bp_c[valid_bp], q_b)) if np.sum(valid_bp) >= 4 else np.nan
    base_rp_long = float(np.percentile(m_rp_c[valid_rp], q_b)) if np.sum(valid_rp) >= 4 else np.nan

    dg_a = sign * (m_c - base_g_med)
    zg_a = dg_a / sig_g
    dbp_a = sign * (m_bp_c - base_bp_med) if np.isfinite(base_bp_med) else np.full(n_clean, np.nan)
    drp_a = sign * (m_rp_c - base_rp_med) if np.isfinite(base_rp_med) else np.full(n_clean, np.nan)
    zbp_a = dbp_a / sig_bp
    zrp_a = drp_a / sig_rp

    dip_a = (dg_a >= min_dg_a) & (zg_a >= 5.0)
    scans_a = cluster_scans(t_c[dip_a], gap_days=0.15)
    vis_a = cluster_scans(t_c[dip_a], gap_days=4.0)
    n_scans_a = len(scans_a)
    n_vis_a = len(vis_a)
    span_a = float(np.max(t_c[dip_a]) - np.min(t_c[dip_a])) if np.any(dip_a) else 0.0
    first_jd_a = float(np.min(t_c[dip_a])) if np.any(dip_a) else np.nan
    last_jd_a = float(np.max(t_c[dip_a])) if np.any(dip_a) else np.nan
    pre_ztf_a = bool(np.any(t_c[dip_a] < 2985.0)) if np.any(dip_a) else False
    late_dr4_a = bool(np.any(t_c[dip_a] > 3285.0)) if np.any(dip_a) else False

    med_dg_a = float(np.median(dg_a[dip_a])) if np.any(dip_a) else 0.0
    both_col_a = dip_a & valid_bp & valid_rp & np.isfinite(dbp_a) & np.isfinite(drp_a)
    n_col_a = int(np.sum(both_col_a))
    if n_col_a >= 1:
        med_dbp_a = float(np.median(dbp_a[both_col_a]))
        med_drp_a = float(np.median(drp_a[both_col_a]))
        # Breakdown-proof median combined Z-score: sqrt(N) * median(z_i) (50% breakdown point vs cosmic rays)
        med_zbp_a = float(np.sqrt(n_col_a) * np.median(zbp_a[both_col_a]))
        med_zrp_a = float(np.sqrt(n_col_a) * np.median(zrp_a[both_col_a]))
        frac_both_pos_a = float(np.mean((dbp_a[both_col_a] > 0) & (drp_a[both_col_a] > 0)))
        ratio_ok = (med_dbp_a >= 0.35 * med_dg_a) and (med_drp_a >= 0.35 * med_dg_a) if med_dg_a > 0 else False
        bp_rp_pass_a = (
            (med_dbp_a >= min_dbp_a)
            and (med_drp_a >= min_drp_a)
            and (med_zbp_a >= 3.0)
            and (med_zrp_a >= 3.0)
            and (frac_both_pos_a >= 0.65)
            and ratio_ok
        )
    else:
        med_dbp_a = np.nan
        med_drp_a = np.nan
        med_zbp_a = np.nan
        med_zrp_a = np.nan
        frac_both_pos_a = 0.0
        bp_rp_pass_a = False

    mode_a_pass = bool((n_scans_a >= 2) and (span_a >= min_span_a) and bp_rp_pass_a)

    # Mode B: Long-duration obscuration (Q15 baseline for dips / Q85 for flip)
    abbe_g = compute_abbe(t_c, m_c)
    dg_b = sign * (m_c - base_g_long)
    zg_b = dg_b / sig_g
    dip_b = (dg_b >= 0.50) & (zg_b >= 5.0)
    scans_b = cluster_scans(t_c[dip_b], gap_days=0.15)
    n_scans_b = len(scans_b)
    span_b = float(np.max(t_c[dip_b]) - np.min(t_c[dip_b])) if np.any(dip_b) else 0.0
    dbp_b = sign * (m_bp_c - base_bp_long) if np.isfinite(base_bp_long) else np.full(n_clean, np.nan)
    drp_b = sign * (m_rp_c - base_rp_long) if np.isfinite(base_rp_long) else np.full(n_clean, np.nan)
    both_col_b = dip_b & valid_bp & valid_rp & np.isfinite(dbp_b) & np.isfinite(drp_b)
    if np.sum(both_col_b) >= 2:
        med_dbp_b = float(np.median(dbp_b[both_col_b]))
        med_drp_b = float(np.median(drp_b[both_col_b]))
        bp_rp_pass_b = (med_dbp_b >= 0.25) and (med_drp_b >= 0.25)
    else:
        med_dbp_b = np.nan
        med_drp_b = np.nan
        bp_rp_pass_b = False

    mode_b_pass = bool(
        (n_scans_b >= 5) and (span_b >= 30.0) and np.isfinite(abbe_g) and (abbe_g < 0.65) and bp_rp_pass_b
    )

    max_dg_med = float(np.max(dg_a))
    max_dg_q15 = float(np.max(dg_b))
    max_flux_drop = float(1.0 - 10.0 ** (-0.4 * max(0.0, max_dg_med)))
    max_zg = float(np.max(zg_a))
    std_m = float(np.std(m_c))
    skew_m = float(np.mean(((m_c - np.mean(m_c)) / std_m) ** 3)) if std_m > 0 else 0.0

    best_p, best_pow, best_fap, ls_r2 = (np.nan, np.nan, 1.0, 0.0)
    periodic_veto = False
    if compute_ls and (mode_a_pass or mode_b_pass):
        best_p, best_pow, best_fap, ls_r2 = compute_lomb_scargle(t_c, m_c, sig_g)
        if arm != "arm1_wd" and np.isfinite(best_fap) and (best_fap < 1e-4) and (ls_r2 > 0.65):
            periodic_veto = True

    detected = bool((mode_a_pass or mode_b_pass) and (not periodic_veto))
    dip_union = dip_a if mode_a_pass else (dip_b if mode_b_pass else dip_a)

    res = DipResult(
        source_id=int(source_id),
        arm=arm,
        sign=int(sign),
        n_transits_raw=n_raw,
        n_transits_clean=n_clean,
        n_gap_masked=n_gap,
        baseline_g_med=round(base_g_med, 4),
        baseline_g_q15=round(base_g_long, 4),
        baseline_bp_med=round(base_bp_med, 4) if np.isfinite(base_bp_med) else np.nan,
        baseline_rp_med=round(base_rp_med, 4) if np.isfinite(base_rp_med) else np.nan,
        max_delta_g_med=round(max_dg_med, 4),
        max_delta_g_q15=round(max_dg_q15, 4),
        max_flux_drop_frac=round(max_flux_drop, 4),
        max_z_g=round(max_zg, 2),
        abbe_g=round(abbe_g, 4) if np.isfinite(abbe_g) else np.nan,
        skew_g_mag=round(skew_m, 3),
        n_dip_transits_a=int(np.sum(dip_a)),
        n_dip_scans_a=n_scans_a,
        n_dip_vis_periods_a=n_vis_a,
        dip_span_days_a=round(span_a, 2),
        first_dip_jd_a=round(first_jd_a, 2) if np.isfinite(first_jd_a) else np.nan,
        last_dip_jd_a=round(last_jd_a, 2) if np.isfinite(last_jd_a) else np.nan,
        pre_ztf_dip_a=pre_ztf_a,
        late_dr4_dip_a=late_dr4_a,
        med_delta_g_dip_a=round(med_dg_a, 4),
        med_delta_bp_dip_a=round(med_dbp_a, 4) if np.isfinite(med_dbp_a) else np.nan,
        med_delta_rp_dip_a=round(med_drp_a, 4) if np.isfinite(med_drp_a) else np.nan,
        med_z_bp_dip_a=round(med_zbp_a, 2) if np.isfinite(med_zbp_a) else np.nan,
        med_z_rp_dip_a=round(med_zrp_a, 2) if np.isfinite(med_zrp_a) else np.nan,
        bp_rp_valid_n_a=n_col_a,
        bp_rp_both_pos_frac_a=round(frac_both_pos_a, 3),
        bp_rp_pass_a=bp_rp_pass_a,
        mode_a_pass=mode_a_pass,
        n_dip_scans_b=n_scans_b,
        dip_span_days_b=round(span_b, 2),
        med_delta_bp_dip_b=round(med_dbp_b, 4) if np.isfinite(med_dbp_b) else np.nan,
        med_delta_rp_dip_b=round(med_drp_b, 4) if np.isfinite(med_drp_b) else np.nan,
        mode_b_pass=mode_b_pass,
        detected=detected,
        best_ls_period_days=round(best_p, 3) if np.isfinite(best_p) else np.nan,
        best_ls_power=round(best_pow, 4) if np.isfinite(best_pow) else np.nan,
        best_ls_fap=float(f"{best_fap:.2e}") if np.isfinite(best_fap) else np.nan,
        ls_sinusoid_r2=round(ls_r2, 4),
        periodic_eb_veto=periodic_veto,
    )
    return res, t_c, dip_union


def _empty_result(source_id: int, arm: str, sign: int, n_raw: int, n_gap: int) -> DipResult:
    return DipResult(
        source_id=int(source_id),
        arm=arm,
        sign=int(sign),
        n_transits_raw=n_raw,
        n_transits_clean=0,
        n_gap_masked=n_gap,
        baseline_g_med=np.nan,
        baseline_g_q15=np.nan,
        baseline_bp_med=np.nan,
        baseline_rp_med=np.nan,
        max_delta_g_med=0.0,
        max_delta_g_q15=0.0,
        max_flux_drop_frac=0.0,
        max_z_g=0.0,
        abbe_g=np.nan,
        skew_g_mag=np.nan,
        n_dip_transits_a=0,
        n_dip_scans_a=0,
        n_dip_vis_periods_a=0,
        dip_span_days_a=0.0,
        first_dip_jd_a=np.nan,
        last_dip_jd_a=np.nan,
        pre_ztf_dip_a=False,
        late_dr4_dip_a=False,
        med_delta_g_dip_a=0.0,
        med_delta_bp_dip_a=np.nan,
        med_delta_rp_dip_a=np.nan,
        med_z_bp_dip_a=np.nan,
        med_z_rp_dip_a=np.nan,
        bp_rp_valid_n_a=0,
        bp_rp_both_pos_frac_a=0.0,
        bp_rp_pass_a=False,
        mode_a_pass=False,
        n_dip_scans_b=0,
        dip_span_days_b=0.0,
        med_delta_bp_dip_b=np.nan,
        med_delta_rp_dip_b=np.nan,
        mode_b_pass=False,
        detected=False,
        best_ls_period_days=np.nan,
        best_ls_power=np.nan,
        best_ls_fap=1.0,
        ls_sinusoid_r2=0.0,
        periodic_eb_veto=False,
    )
