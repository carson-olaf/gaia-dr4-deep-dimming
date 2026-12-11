"""Figure: the four Silver-tier white dwarfs on the UK Schmidt, POSS-I, Quick-V and POSS-II plates.

One row per white dwarf. The left panels are 60 arcsec cutouts of each Digitized Sky Survey plate, resampled onto
a common grid (north up, east left, 0.5 arcsec pixels) and centred on the Gaia DR3 position moved to the plate date.
Ticks mark the white dwarf. The right panel gives each plate's dm = plate magnitude minus the magnitude expected from
the Gaia DR3 G and BP-RP (positive = fainter), with the plate's 3-sigma limit as an arrow where the white dwarf is
not detected. The shaded band reaches the deepest Gaia DR4 dip (dG), and the dotted line marks 0.3 mag, the
search's dimming threshold.

Inputs: plates/dss/<object>/*.fits and plates/plate_photometry.json, both from plates/plate_photometry.py.
Run from the repository root:
    uv run --no-project -q --with numpy,matplotlib,astropy,reproject python plates/make_plate_figure.py
"""

import datetime
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.visualization import AsinhStretch, ImageNormalize, ZScaleInterval
from astropy.wcs import WCS
from reproject import reproject_interp

HERE = Path(__file__).resolve().parent
HALF, PIX = 30.0, 0.5  # arcsec
NCUT = 6
SHORT = {"SERC-J": "SERC-J", "SERC-I": "SERC-I", "AAO-SES": "AAO-R", "POSSI-O": "POSS-I O", "POSSI-E": "POSS-I E",
         "Pal-QV": "Quick V", "POSSII-J": "POSS-II J", "POSSII-F": "POSS-II F", "POSSII-N": "POSS-II N"}
COLOR = {"g": "#1f77b4", "r": "#d62728", "i": "#8c564b"}
MINUS = "\N{MINUS SIGN}"

res = json.loads((HERE / "plate_photometry.json").read_text())
n = int(2 * HALF / PIX)
fig = plt.figure(figsize=(15.5, 10.0))
gs = fig.add_gridspec(len(res), NCUT + 3, wspace=0.08, hspace=0.32, top=0.94)
for row, (name, o) in enumerate(res.items()):
    for col, p in enumerate(o["plates"]):
        ax = fig.add_subplot(gs[row, col])
        dt = Time(p["date"]).decimalyear - 2016.0
        g16 = o["gaia_dr3_2016"]
        ra = g16["ra"] + g16["pmra"] * dt / 3.6e6 / np.cos(np.radians(g16["dec"]))
        de = g16["dec"] + g16["pmdec"] * dt / 3.6e6
        out = WCS(naxis=2)
        out.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        out.wcs.crval = [ra, de]
        out.wcs.crpix = [(n + 1) / 2, (n + 1) / 2]
        out.wcs.cdelt = [-PIX / 3600, PIX / 3600]
        h = fits.open(HERE / "dss" / name / f"{p['dss_survey']}.fits")[0]
        img, _ = reproject_interp((h.data.astype(float), WCS(h.header)), out, shape_out=(n, n))
        lo, hi = ZScaleInterval(contrast=0.15).get_limits(img[np.isfinite(img)])
        ax.imshow(img, origin="lower", cmap="gray_r", norm=ImageNormalize(vmin=lo, vmax=hi, stretch=AsinhStretch(0.3)),
                  extent=[HALF, -HALF, -HALF, HALF], interpolation="nearest")
        for dx, dy in [(1, 0), (0, 1)]:
            ax.plot([-4 * dx, -10 * dx], [-4 * dy, -10 * dy], color="#ff7f0e", lw=1.6)
        ep = datetime.date.fromisoformat(p["date"])
        ax.set_title(f"{SHORT.get(p['series'], p['series'])} {ep.year}", fontsize=9, pad=2)
        s = p["phot"]
        lab = (f"{p['band']} {s['mag']:.2f}$\\pm${s['err']:.2f}" if s["detected"] else f"{p['band']} > {s['limit_3sigma']:.2f}")
        ax.text(0.03, 0.03, lab.replace("-", MINUS), transform=ax.transAxes, fontsize=7.5, va="bottom",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
        ax.set_xlim(HALF, -HALF)
        ax.set_ylim(-HALF, HALF)
        ax.set_xticks([])
        ax.set_yticks([])
        if col == 0:
            ax.set_ylabel(f"{name}\nG = {o['dr3_G']:.2f}", fontsize=9.5)
    ax = fig.add_subplot(gs[row, NCUT:])
    ax.axhspan(0, o["max_delta_g"], color="0.85", zorder=0)
    ax.axhline(0, color="0.4", lw=0.8)
    ax.axhline(0.3, color="0.4", lw=0.8, ls=":")
    ax.text(1950.5, o["max_delta_g"] - 0.04, f"deepest Gaia DR4 dip ({o['dip_epoch_range']}): "
            f"$\\Delta G$ = +{o['max_delta_g']:.2f}", fontsize=7.5, va="top", color="0.3")
    for p in o["plates"]:
        s, b = p["phot"], p["band"]
        if s["detected"]:
            ax.errorbar(p["decimal_year"], s["dm"], yerr=s["err"], fmt="o", ms=5, color=COLOR[b], capsize=2)
        else:
            ax.plot(p["decimal_year"], s["dm_limit"], "v", ms=7, color=COLOR[b], mfc="white")  # fainter than this
    ax.set_xlim(1948, 1998)
    lo = min([-0.8] + [p["phot"]["dm"] - p["phot"]["err"] - 0.1 for p in o["plates"] if p["phot"]["detected"]])
    hi = max([o["max_delta_g"] + 0.15] + [p["phot"]["dm"] + p["phot"]["err"] + 0.1 for p in o["plates"]
                                         if p["phot"]["detected"]])
    ax.set_ylim(hi, lo)  # fainter down
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.set_ylabel("$\\Delta m$ (plate $-$ expected, mag)", fontsize=8.5)
    ax.tick_params(labelsize=8)
    if row == len(res) - 1:
        ax.set_xlabel("year", fontsize=9)
    if row == 0:
        for b, c in COLOR.items():
            ax.plot([], [], "o", color=c, label=f"{b} plates")
        ax.plot([], [], "v", color="0.3", mfc="white", label="3$\\sigma$ limit")
        ax.legend(fontsize=7.5, loc="upper right", ncol=4, handletextpad=0.2, columnspacing=0.8)
fig.suptitle("Gaia DR4 deep-dimming white dwarfs on the DSS plates (60$''$ cutouts, N up, E left; ticks mark the "
             "white dwarf; $\\Delta m$ > 0 is fainter than expected from Gaia DR3 colours)", fontsize=10.5, y=0.975)
fig.savefig(HERE / "plate_photometry.png", dpi=130, bbox_inches="tight")
print("wrote", HERE / "plate_photometry.png")
