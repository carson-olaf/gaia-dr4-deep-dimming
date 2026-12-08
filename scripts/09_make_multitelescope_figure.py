from __future__ import annotations

import argparse
import json
import math
import shutil
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.time import Time
from astropy.utils.exceptions import AstropyWarning
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates

from src.gaia_cdn import REPO_ROOT
from src.verify_archival_followup import propagate_position, sigma_clipped_stats

warnings.filterwarnings("ignore", category=AstropyWarning)

OUT_REPO = REPO_ROOT / "figures" / "silver_multitelescope_confirmation.png"


def sample_north_up_cutout(
    fits_path: Path,
    ra_deg: float,
    dec_deg: float,
    pmra: float,
    pmdec: float,
    mjd_obs: float,
    half_arcsec: float = 22.0,
    pix_arcsec: float = 0.263,
) -> tuple[np.ndarray, float, float]:
    with fits.open(fits_path) as hdul:
        img = np.asarray(hdul[0].data, dtype=np.float64)
        wcs = WCS(hdul[0].header)

    ra_t, dec_t = propagate_position(ra_deg, dec_deg, pmra, pmdec, mjd_obs)
    n_half = int(round(half_arcsec / pix_arcsec))
    offsets_arcsec = np.arange(-n_half, n_half + 1, dtype=np.float64) * pix_arcsec
    east_grid, north_grid = np.meshgrid(-offsets_arcsec, offsets_arcsec)
    cos_d = max(0.05, math.cos(math.radians(dec_t)))
    ra_grid = ra_t + east_grid / (3600.0 * cos_d)
    dec_grid = dec_t + north_grid / 3600.0

    x_pix, y_pix = wcs.world_to_pixel_values(ra_grid, dec_grid)
    sampled = map_coordinates(img, [y_pix, x_pix], order=1, mode="nearest")
    sky_med, sky_rms = sigma_clipped_stats(sampled, sigma=3.0, iters=3)
    return sampled - sky_med, sky_rms, pix_arcsec


def find_frame(frames: list[dict[str, Any]], obs_key: str) -> dict[str, Any]:
    for fr in frames:
        if fr["obs_key"] == obs_key:
            return fr
    raise KeyError(f"Frame {obs_key} not found")


def draw_cutout_panel(
    ax: plt.Axes,
    norm_img: np.ndarray,
    vmax: float,
    vmin: float,
    title: str,
    subtitle: str,
    pix_arcsec: float,
    title_color: str = "#111827",
    show_compass: bool = False,
) -> None:
    scale = 0.40 * vmax
    ax.imshow(
        np.arcsinh(np.clip(norm_img, vmin, vmax) / scale),
        origin="lower",
        cmap="gray_r",
        vmin=math.asinh(vmin / scale),
        vmax=math.asinh(vmax / scale),
        interpolation="nearest",
    )
    ny, nx = norm_img.shape
    cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
    gap = 4.5 / pix_arcsec
    arm = 9.5 / pix_arcsec
    reticle_color = "#dc2626" if title_color == "#b91c1c" else "#0284c7"
    ax.plot([cx - arm, cx - gap], [cy, cy], color=reticle_color, lw=1.4)
    ax.plot([cx + gap, cx + arm], [cy, cy], color=reticle_color, lw=1.4)
    ax.plot([cx, cx], [cy - arm, cy - gap], color=reticle_color, lw=1.4)
    ax.plot([cx, cx], [cy + gap, cy + arm], color=reticle_color, lw=1.4)

    bar_px = 10.0 / pix_arcsec
    bx0 = 0.08 * nx
    by0 = 0.09 * ny
    ax.plot([bx0, bx0 + bar_px], [by0, by0], color="#111827", lw=2.2)
    ax.text(
        bx0 + bar_px / 2.0,
        by0 + 0.03 * ny,
        '10"',
        ha="center",
        va="bottom",
        fontsize=8,
        fontweight="bold",
        color="#111827",
        bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 0.8},
    )

    if show_compass:
        ox, oy = 0.88 * nx, 0.12 * ny
        alen = 0.13 * ny
        ax.annotate("", xy=(ox, oy + alen), xytext=(ox, oy), arrowprops={"arrowstyle": "->", "color": "#111827", "lw": 1.3})
        ax.annotate("", xy=(ox - alen, oy), xytext=(ox, oy), arrowprops={"arrowstyle": "->", "color": "#111827", "lw": 1.3})
        ax.text(ox, oy + alen + 2, "N", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#111827")
        ax.text(ox - alen - 2, oy, "E", ha="right", va="center", fontsize=7.5, fontweight="bold", color="#111827")

    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#4b5563" if title_color == "#111827" else "#dc2626")
        sp.set_linewidth(1.1 if title_color == "#111827" else 1.6)
    ax.set_title(f"{title}\n{subtitle}", fontsize=8.5, fontweight="bold", color=title_color, pad=5)


def make_figure(extra_out: Path | None = None) -> None:
    summary = json.loads((REPO_ROOT / "verify" / "archival_followup_summary.json").read_text(encoding="utf-8"))
    silver_df = pd.read_csv(REPO_ROOT / "verify" / "silver_wd_candidates.csv")
    silver_by_sid = {int(r["source_id"]): r.to_dict() for _, r in silver_df.iterrows()}
    ep_df = pd.read_parquet(REPO_ROOT / "data" / "archival_followup" / "gaia_silver4_ep.parquet")

    row_specs = [
        {
            "sid": 5266565932888683904,
            "label": "Gaia DR4 5266565932888683904 (J0646-7107 | ZTF-blind South, Dec -71.1 deg)",
            "xlim": (2015.4, 2020.3),
            "ylim": (1.85, -0.35),
            "base_key": "c4d_160213_052000_g",
            "dip_key": "c4d_170222_034323_g",
            "base_title": "DECam g Baseline (2016-02-13)",
            "dip_title": "DECam g Deep Dip (2017-02-22)",
            "base_note": "target DQ=0",
            "dip_note": "target DQ=0",
            "callout": "DECam Feb 22/24 (-5d/-3d pre-peak):\nΔg = +1.41/+1.62 mag (74σ/31σ)\nMay 30 (+92d): Δi = +0.77 mag (28σ)",
            "callout_xy": (2017.15, 1.48),
            "callout_text": (2017.85, 1.42),
        },
        {
            "sid": 5411745104625657344,
            "label": "Gaia DR4 5411745104625657344 (J0954-4540 | ZTF-blind South, Dec -45.7 deg)",
            "xlim": (2015.8, 2020.3),
            "ylim": (0.95, -0.30),
            "base_key": "c4d_160120_075949_r",
            "dip_key": "c4d_190428_003457_r",
            "base_title": "DECam r Baseline (2016-01-20)",
            "dip_title": "DECam r Dip (2019-04-28, ~16h pre)",
            "base_note": "target DQ=0",
            "dip_note": "target DQ=0",
            "callout": "3-Telescope Recovery (2019):\nDECam Apr 28 (~16h pre): Δr = +0.295±0.033 (9.0σ)\nSkyMapper May 7/8: Δg = +0.31/+0.32 (6.3σ/11.5σ)",
            "callout_xy": (2019.33, 0.31),
            "callout_text": (2015.96, 0.72),
        },
        {
            "sid": 1211746751082986880,
            "label": "Gaia DR4 1211746751082986880 (J1513+1840 | Pre-ZTF North, Dec +18.7 deg)",
            "xlim": (2015.8, 2020.3),
            "ylim": (0.95, -0.30),
            "base_key": "c4d_180516_041715_g",
            "dip_key": "c4d_170327_085321_g",
            "base_title": "DECam g Baseline (2018-05-16)",
            "dip_title": "DECam g Tail (2017-03-27, +24d)",
            "base_note": "target DQ=0; field CRs >15\"",
            "dip_note": "target DQ=0",
            "callout": "DECam Mar 27 (+24d out-of-window tail):\nΔg = +0.292±0.013 (22σ, 1 base), Δr = +0.337±0.090 (3.8σ)\nSingle-night tail (52d → 76d)",
            "callout_xy": (2017.24, 0.29),
            "callout_text": (2017.34, 0.70),
        },
    ]

    fig = plt.figure(figsize=(14.4, 12.0), dpi=200, facecolor="white")
    outer = gridspec.GridSpec(3, 1, hspace=0.35, top=0.875, bottom=0.052, left=0.058, right=0.985)

    band_style = {
        "g": {"color": "#059669", "marker": "D", "size": 46, "label": "DECam g (diff. phot.)"},
        "r": {"color": "#ea580c", "marker": "s", "size": 42, "label": "DECam r (diff. phot.)"},
        "i": {"color": "#7c3aed", "marker": "^", "size": 48, "label": "DECam i (diff. phot.)"},
    }

    for r_idx, spec in enumerate(row_specs):
        sid = spec["sid"]
        cand = summary["candidates"][str(sid)]
        trow = silver_by_sid[sid]
        gs_row = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[r_idx], width_ratios=[2.35, 1.0, 1.0], wspace=0.14)
        ax_lc = fig.add_subplot(gs_row[0])
        ax_b = fig.add_subplot(gs_row[1])
        ax_d = fig.add_subplot(gs_row[2])

        sub = ep_df[ep_df["source_id"] == sid].sort_values("g_obs_time")
        mjd_g = sub["g_obs_time"].to_numpy(dtype=np.float64) + 55197.0
        yr_g = Time(mjd_g, format="mjd").jyear
        g_mag = sub["g_mag"].to_numpy(dtype=np.float64)
        bp_mag = sub["bp_mag"].to_numpy(dtype=np.float64)
        rp_mag = sub["rp_mag"].to_numpy(dtype=np.float64)
        g_q25 = float(np.nanpercentile(g_mag, 25))
        bp_q25 = float(np.nanpercentile(bp_mag, 25))
        rp_q25 = float(np.nanpercentile(rp_mag, 25))

        ok_bp = np.isfinite(bp_mag)
        ok_rp = np.isfinite(rp_mag)
        ax_lc.scatter(yr_g[ok_bp], bp_mag[ok_bp] - bp_q25, s=11, alpha=0.35, color="#2563eb", zorder=1, label="Gaia BP" if r_idx == 0 else None)
        ax_lc.scatter(yr_g[ok_rp], rp_mag[ok_rp] - rp_q25, s=11, alpha=0.35, color="#ef4444", zorder=1, label="Gaia RP" if r_idx == 0 else None)
        ax_lc.scatter(yr_g, g_mag - g_q25, s=30, color="#111827", edgecolors="white", linewidths=0.45, zorder=7, label="Gaia DR4 G" if r_idx == 0 else None)

        seen_bands: set[str] = set()
        for fr in cand["decam_frames"]:
            dp = fr.get("diff_phot", {})
            if dp.get("status") != "ok" or dp.get("sigma_total", 9.9) > 0.15:
                continue
            if fr["target"]["dq_core_max"] not in (None, 0) or fr["target"]["saturated"]:
                continue
            yr_d = float(Time(fr["mjd_obs"], format="mjd").jyear)
            if not (spec["xlim"][0] <= yr_d <= spec["xlim"][1]):
                continue
            b = fr["band"]
            st = band_style[b]
            lbl = st["label"] if (r_idx == 0 and b not in seen_bands) else None
            seen_bands.add(b)
            ax_lc.errorbar(
                yr_d,
                dp["delta_mag_ap2p0"],
                yerr=dp["sigma_total"],
                fmt=st["marker"],
                color=st["color"],
                markeredgecolor="white",
                markeredgewidth=0.7,
                markersize=6.6,
                elinewidth=1.2,
                capsize=2.0,
                zorder=5,
                label=lbl,
            )

        sm = cand.get("skymapper_dr4")
        if sm and sm.get("matched"):
            sm_labeled = False
            for ep in sm["epochs"]:
                if ep["filter"] != "g" or ep["flags"] != 0 or ep["nimaflags"] != 0:
                    continue
                dm = ep.get("delta_mag_vs_baseline")
                if dm is None:
                    continue
                yr_s = float(Time(ep["mjd_obs"], format="mjd").jyear)
                if not (spec["xlim"][0] <= yr_s <= spec["xlim"][1]):
                    continue
                ax_lc.errorbar(
                    yr_s,
                    dm,
                    yerr=ep["sigma_total"],
                    fmt="*",
                    color="#0284c7",
                    markeredgecolor="#0c4a6e",
                    markeredgewidth=0.6,
                    markersize=10.0,
                    elinewidth=1.2,
                    capsize=2.0,
                    zorder=6,
                    label="SkyMapper DR4 g" if (r_idx == 1 and not sm_labeled) else None,
                )
                sm_labeled = True

        ax_lc.axhline(0.0, color="#9ca3af", lw=0.9, ls="--", zorder=0)
        ax_lc.axhline(0.30, color="#f59e0b", lw=0.9, ls=":", zorder=0)
        ax_lc.set_xlim(*spec["xlim"])
        ax_lc.set_ylim(*spec["ylim"])
        ax_lc.set_ylabel("Δ mag (fainter ↓)", fontsize=9.5, fontweight="bold")
        if r_idx == 2:
            ax_lc.set_xlabel("Epoch (Year)", fontsize=9.5, fontweight="bold")
        ax_lc.set_title(spec["label"], fontsize=10.2, fontweight="bold", loc="left", pad=6)
        ax_lc.grid(True, alpha=0.22, lw=0.6)
        ax_lc.tick_params(labelsize=8.5)

        ax_lc.annotate(
            spec["callout"],
            xy=spec["callout_xy"],
            xytext=spec["callout_text"],
            fontsize=7.9,
            fontweight="bold",
            color="#111827",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fefce8", "edgecolor": "#d97706", "alpha": 0.94},
            arrowprops={"arrowstyle": "->", "color": "#b45309", "lw": 1.2, "connectionstyle": "arc3,rad=0.12"},
            zorder=8,
        )

        if r_idx == 0:
            handles_0, labels_0 = ax_lc.get_legend_handles_labels()
        elif r_idx == 1:
            handles_1, labels_1 = ax_lc.get_legend_handles_labels()

        fr_base = find_frame(cand["decam_frames"], spec["base_key"])
        fr_dip = find_frame(cand["decam_frames"], spec["dip_key"])

        img_b, rms_b, psc = sample_north_up_cutout(
            REPO_ROOT / fr_base["cutout_path"],
            float(trow["ra_deg"]),
            float(trow["dec_deg"]),
            float(trow["pmra_mas_yr"]),
            float(trow["pmdec_mas_yr"]),
            float(fr_base["mjd_obs"]),
        )
        img_d, rms_d, _ = sample_north_up_cutout(
            REPO_ROOT / fr_dip["cutout_path"],
            float(trow["ra_deg"]),
            float(trow["dec_deg"]),
            float(trow["pmra_mas_yr"]),
            float(trow["pmdec_mas_yr"]),
            float(fr_dip["mjd_obs"]),
        )

        target_flux_b = float(fr_base["target"]["aps"]["2.0"]["flux"])
        target_flux_d = float(fr_dip["target"]["aps"]["2.0"]["flux"])
        dm_dip = float(fr_dip["diff_phot"]["delta_mag_ap2p0"])
        dm_base = float(fr_base["diff_phot"]["delta_mag_ap2p0"])
        expected_flux_ratio = 10.0 ** (-0.4 * (dm_dip - dm_base))
        zp_flux_scale = (target_flux_d / max(1.0, target_flux_b)) / max(1e-4, expected_flux_ratio)
        img_d_scaled = img_d / max(1e-3, zp_flux_scale)

        cy, cx = img_b.shape[0] // 2, img_b.shape[1] // 2
        peak_b = float(np.nanmax(img_b[cy - 6 : cy + 7, cx - 6 : cx + 7]))
        vmax = max(12.0 * rms_b, 1.35 * peak_b)
        vmin = -2.5 * rms_b

        dp_b = fr_base["diff_phot"]
        dp_d = fr_dip["diff_phot"]
        dm_b_val = 0.0 if abs(dp_b["delta_mag_ap2p0"]) < 0.005 else dp_b["delta_mag_ap2p0"]
        draw_cutout_panel(
            ax_b,
            img_b,
            vmax=vmax,
            vmin=vmin,
            title=spec["base_title"],
            subtitle=f"Δ{fr_base['band']} = {dm_b_val:+.2f} (N={dp_b['n_comp_stars']}, {spec['base_note']})",
            pix_arcsec=psc,
            title_color="#111827",
            show_compass=(r_idx == 0),
        )
        draw_cutout_panel(
            ax_d,
            img_d_scaled,
            vmax=vmax,
            vmin=vmin,
            title=spec["dip_title"],
            subtitle=f"Δ{fr_dip['band']} = {dp_d['delta_mag_ap2p0']:+.3f}±{dp_d['sigma_total']:.3f} ({dp_d['z_score']:.1f}σ, {spec['dip_note']})",
            pix_arcsec=psc,
            title_color="#b91c1c",
            show_compass=False,
        )

    all_handles = handles_0 + handles_1
    all_labels = labels_0 + labels_1
    fig.legend(
        all_handles,
        all_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=7,
        fontsize=8.3,
        frameon=True,
        framealpha=0.95,
        edgecolor="#d1d5db",
        columnspacing=1.2,
        handletextpad=0.45,
    )

    fig.suptitle(
        "Independent Ground-Based Confirmation of Gaia DR4 Deep-Dimming White-Dwarf Candidates (DECam + SkyMapper DR4)",
        fontsize=12.6,
        fontweight="bold",
        y=0.978,
    )
    fig.text(
        0.5,
        0.950,
        "Left: Gaia DR4 G/BP/RP overlaid with DECam differential photometry and SkyMapper DR4.  Right: Matched 44\"×44\" North-up/East-left DECam cutouts scaled to local Gaia DR3 comparison stars.",
        ha="center",
        fontsize=9.1,
        color="#374151",
    )

    OUT_REPO.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_REPO, dpi=200)
    plt.close(fig)
    print(f"Saved {OUT_REPO}", flush=True)
    if extra_out is not None:
        extra_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(OUT_REPO, extra_out)
        print(f"Copied to {extra_out}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate multi-telescope confirmation figure for Silver WDs.")
    parser.add_argument("--extra-out", type=Path, default=None, help="Optional secondary path to copy the rendered PNG.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    make_figure(extra_out=args.extra_out)
