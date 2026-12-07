from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.gaia_cdn import REPO_ROOT


def plot_gate2_controls() -> None:
    ep_path = REPO_ROOT / "data/controls/gate2_epoch_photometry.parquet"
    tbl_path = REPO_ROOT / "verify/gate2_controls_table.csv"
    if not ep_path.exists() or not tbl_path.exists():
        return
    ep = pd.read_parquet(ep_path)
    ep["source_id"] = ep["source_id"].astype("int64")
    tbl = pd.read_csv(tbl_path)
    tbl["source_id"] = tbl["source_id"].astype("int64")

    showcase = [
        ("WD 1145+017", "Positive WD (4.5h debris)"),
        ("ZTF J0139+5245", "Positive WD (107d debris)"),
        ("WD J0923+7326", "Positive WD (irregular debris)"),
        ("ZTF J1302+1650", "Positive WD (debris)"),
        ("Gaia-GIC-1", "Positive MS (380.5d precursor)"),
        ("Gaia17bpp", "Positive Giant (6.5yr eclipse)"),
        ("Gaia21bcv", "Positive (2019-08-18 onset)"),
        ("ASASSN-24fw", "Negative Control (2024, FLAT)"),
        ("ZTF J2327+0019", "Negative WD (2022, FLAT)"),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 9.5), dpi=150)
    for ax, (name, subtitle) in zip(axes.flat, showcase):
        row = tbl[tbl["control_name"] == name]
        if row.empty:
            ax.set_visible(False)
            continue
        r = row.iloc[0]
        sid = int(r["source_id"])
        sub = ep[ep["source_id"] == sid].sort_values("g_obs_time")
        yr = 2010.0 + sub["g_obs_time"].to_numpy(float) / 365.25
        g = sub["g_mag"].to_numpy(float)
        bp = sub["bp_mag"].to_numpy(float)
        rp = sub["rp_mag"].to_numpy(float)
        g_q25 = float(np.nanpercentile(g, 25))
        ax.scatter(yr, g - g_q25, s=16, color="#1f2937", label="G", zorder=3)
        ok_bp = np.isfinite(bp)
        ok_rp = np.isfinite(rp)
        if np.any(ok_bp):
            ax.scatter(yr[ok_bp], bp[ok_bp] - float(np.nanpercentile(bp[ok_bp], 25)), s=10, alpha=0.55, color="#2563eb", label="BP")
        if np.any(ok_rp):
            ax.scatter(yr[ok_rp], rp[ok_rp] - float(np.nanpercentile(rp[ok_rp], 25)), s=10, alpha=0.55, color="#dc2626", label="RP")
        ax.axhline(0.0, color="#9ca3af", lw=0.8, ls="--")
        ax.axhline(0.30, color="#f59e0b", lw=0.8, ls=":")
        ax.invert_yaxis()
        status = "RECOVERED" if bool(r["survives_all_gates"]) else "FLAT, 0 dips"
        color = "#047857" if (bool(r["survives_all_gates"]) == (r["control_role"] != "negative_post2020")) else "#b91c1c"
        ax.set_title(f"{name} ({status})\n{subtitle} | max dG={r['max_delta_g_med']:.2f}", fontsize=9, color=color, fontweight="bold")
        ax.set_xlabel("Year (Gaia DR4)", fontsize=8)
        ax.set_ylabel("Delta mag (fainter down)", fontsize=8)
        ax.tick_params(labelsize=7.5)
    axes[0, 0].legend(fontsize=7.5, loc="lower left")
    fig.suptitle("Gaia DR4 — Gate 2 Blind Positive & Negative Control Recovery", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = REPO_ROOT / "figures" / "gate2_controls.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}", flush=True)


def plot_gate3_heatmap() -> None:
    p = REPO_ROOT / "verify/gate3_completeness_grid.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=150)
    for ax, shape, title in [
        (axes[0], "boxcar", "Boxcar Obscuration Completeness"),
        (axes[1], "asymmetric_fred", "Asymmetric FRED Dust-Cloud Completeness"),
    ]:
        piv = df[df["shape"] == shape].pivot(index="depth_frac", columns="duration_days", values="end_to_end_completeness")
        im = ax.imshow(piv.to_numpy(float), origin="lower", aspect="auto", vmin=0.0, vmax=1.0, cmap="viridis")
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels([f"{c:g}d" for c in piv.columns], fontsize=8.5)
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels([f"{int(round(r*100))}%" for r in piv.index], fontsize=8.5)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                val = float(piv.iloc[i, j])
                ax.text(j, i, f"{100*val:.0f}%", ha="center", va="center", color="white" if val < 0.55 else "black", fontsize=8, fontweight="bold")
        ax.set_xlabel("Event Duration (days)")
        ax.set_ylabel("Peak Flux Drop Depth")
        ax.set_title(title, fontsize=10, fontweight="bold")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, label="Detector Recovery (Pre-Veto)")
    fig.suptitle("Gaia DR4 White-Dwarf Injection-Recovery Completeness (499 Real Cadences)", fontsize=11, fontweight="bold", x=0.46, y=1.00)
    out = REPO_ROOT / "figures" / "gate3_completeness.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    plot_gate2_controls()
    plot_gate3_heatmap()
