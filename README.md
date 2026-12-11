# Deep-Dimming White-Dwarf Candidates in Gaia DR4 (2014.6–2020.1)

A multi-band (`G`, `BP`, `RP`) search across **121,188 white dwarfs** (`4,220` multi-epoch light curves evaluated) in Gaia Data Release 4 — using detector thresholds tuned on Gate 2 controls and hash-frozen before unblinding — recovers **all 5 preregistered must-recover controls (6 of 11 known transiting-debris white dwarfs overall, plus 1 blind recovery of `ZTF J0850+1956`)** and identifies **4 Silver-tier deep-dimming candidates** — two in the ZTF-blind Southern sky (`Dec −71.1°`, `−45.7°`) and two from the pre-ZTF Northern sky (`2015`, `2017`). **Independent differential image photometry from CTIO/DECam (NOIRLab Astro Data Archive InstCal single-CCD HDUs + archived DQ masks, anchored to 13–175 isolated Gaia DR3 comparison stars per frame with empirical baseline scatter added in quadrature) and SkyMapper DR4 recovers dimming in both southern candidates** (**5 `DQ=0` DECam frames across 3 bands up to `Δg = +1.622±0.052` [`31.4σ`] / `+1.407±0.019` [`73.9σ`] on `5266565932888683904`**, and a **3-telescope Gaia + DECam + SkyMapper DR4 recovery on `5411745104625657344`**) plus a **single-night, out-of-window (`+24 d`) DECam `g/r` tail on `1211746751082986880`**, with **zero flat in-window external epochs**; `2212797391765189760` remains Gaia-only. All four come from the expanded Gentile Fusillo et al. (2021) / `VariSummary` branches added after `PREREG_v1.1.yaml`, pass multi-visit (`≥ 3` visibility periods), LOVO, crowding, and scan-angle vetoes, have **eRASS1 non-detection (southern pair only; northern pair lies at `l = 26°`, `110°` outside public eRASS1), ROSAT 2RXS non-detection (all four), and zero archival spectra in NOIRLab SPARCL (DESI DR1/EDR, SDSS/BOSS DR17)**; planetary debris remains a hypothesis and spectroscopy is required to exclude cool-companion eclipses or low-state cataclysmic variables.

![Independent Ground-Based DECam and SkyMapper DR4 Confirmation](figures/silver_multitelescope_confirmation.png)
*Independent ground-based confirmation (`figures/silver_multitelescope_confirmation.png`) for three of the four Silver-tier candidates. Left: Gaia DR4 `G/BP/RP` overlaid with DECam differential `g/r/i` aperture photometry (baseline scatter in quadrature) and SkyMapper DR4 `g`. Right: matched `44" × 44"` North-up/East-left DECam cutouts (`target DQ = 0`) scaled to local Gaia DR3 comparison stars, showing baseline (middle) vs. dip (right). All-four Gaia DR4 light curves: [`figures/silver4_wd_lightcurves.png`](figures/silver4_wd_lightcurves.png).*

**Archival plates (1950–1995):** [`plates/`](plates/README.md) measures all four white dwarfs on 18 UK Schmidt, POSS-I, Quick-V and POSS-II plates (DSS). There is no deep dimming on any plate, but the sparse cadence cannot exclude recurring Gaia-like dips.

---

## Silver-Tier White-Dwarf Candidates (`N = 4`)

Machine-readable catalog: [`verify/silver_wd_candidates.csv`](verify/silver_wd_candidates.csv) (derived directly from [`verify/corroborated_survivors.csv`](verify/corroborated_survivors.csv) and [`verify/top15_forensic_dossier.json`](verify/top15_forensic_dossier.json)). Independent archival DECam + SkyMapper DR4 + Pan-STARRS DR2 + SPARCL verification provenance: [`verify/archival_followup_summary.json`](verify/archival_followup_summary.json) (reproduced via `PYTHONPATH=. python3 src/verify_archival_followup.py`).

| Gaia DR4 `source_id` | Regime | RA, Dec & PM (ICRS, Gaia DR4 ep. 2017.5) | `G` / `d` | Peak `ΔG` (flux drop) | Independent Archival Recovery (baseline scatter in quadrature) | Dip Transits / Visits & Epochs | Paired `Δ(BP−RP)` | Dec–Jan Observability | Key Caveat |
|---|---|---|---|---:|---|---|---:|---|---|
| **`5266565932888683904`** | ZTF-blind South | `06:46:34.58 −71:07:51.9`<br>(`101.64409°, −71.13109°`)<br>`pm = (−12.29, −12.83) mas/yr` | `18.87`<br>`232 pc` | `+1.38 mag`<br>(`72%`) | **DECam 5 frames / 3 bands (all `DQ=0`, `0` flat):**<br>2017-02-22 (`−5.0 d` pre-peak): `Δg = +1.407±0.019` (`73.9σ`), `Δr = +1.391±0.020` (`70.8σ`)<br>2017-02-24 (`−3.1 d` pre-peak): `Δg = +1.622±0.052` (`31.4σ`), `Δr = +1.456±0.124` (`11.8σ`)<br>2017-05-30 (`+28.3 d` past published range / `+92 d` post-peak): `Δi = +0.774±0.027` (`28.4σ`, `51%` drop) | `6 / 4` (`126 d`)<br>`2016.99–2017.33` | `+0.09` | **Chile all night**<br>Pachón `min X = 1.32` (`7.6 h` at `X < 2.0`)<br>Paranal `min X = 1.45` (`7.5–7.8 h`) | `7.04°` E of LMC (`β = −83.8°`); zero Gaia neighbors `< 2"`; WISE/SPHEREx crowding unverified; eRASS1 (`l = 281.9°`), ROSAT 2RXS & SPARCL non-detection; 2019–2021 baselines flat (`±0.02 mag` in DECam; `−0.045` to `+0.025 mag` in SkyMapper `g`). |
| **`5411745104625657344`** | ZTF-blind South | `09:54:46.76 −45:40:36.7`<br>(`148.69484°, −45.67687°`)<br>`pm = (+7.79, +12.30) mas/yr` | `19.32`<br>`169 pc` | `+0.71 mag`<br>(`48%`) | **3-Telescope (`7` epochs inside `±20 d` near-window: `5` core `±5 d` DECam + `2` SkyMapper `+8.5/+9.5 d`; `6/7` have `DQ=0`/`flags=0` masks, `2019-01-16` lacks archived DQ mask; `0` flat):**<br>DECam `r`: 2019-01-16/17 (`+0.266±0.032` [`8.3σ`] → `+0.140±0.032` [`4.4σ`]), 2019-04-28 (`~16 h` pre-Gaia: `Δr = +0.295±0.033`, `9.0σ`)<br>DECam `i`: 2019-05-01/03 (`+0.233±0.031` [`7.5σ`], `+0.113±0.034` [`3.3σ`])<br>SkyMapper DR4 `g` (`434547442`): 2019-05-07/08 (`Δg = +0.311` [`6.3σ`], `+0.315` [`11.5σ`] vs. single-epoch `2019-12-20` baseline `use_in_clipped=0`) | `6 / 4` (`239 d`)<br>`2018.67–2019.32` | `+0.06` | **Chile 2nd half Dec → all night Jan**<br>Pachón `min X = 1.04` (`4.9 → 6.9 h`)<br>Paranal `min X = 1.07` (`4.8 → 6.8 h`) | Isolated field, robust LOVO; faint (`G = 19.32`); no WISE/NEOWISE; eRASS1 (`l = 273.6°`), ROSAT 2RXS & SPARCL non-detection; zero ZTF coverage. |
| **`1211746751082986880`** | Pre-ZTF North | `15:13:25.92 +18:40:27.7`<br>(`228.35800°, +18.67437°`)<br>`pm = (+0.56, +39.67) mas/yr` | `19.36`<br>`93.3 pc` | `+0.69 mag`<br>(`47%`) | **Single-night, out-of-window (`+24.0 d` post-Gaia dip) DECam fading (`DQ=0`):**<br>2017-03-27: `Δg = +0.292±0.013` (`22.2σ`, 1 baseline epoch), `Δr = +0.337±0.090` (`3.8σ`; two 2018/2024 `r` baselines differ by `0.116 mag`); extends span `52 d → 76 d` | `4 / 3` (`52 d` Gaia / `76 d` w/ DECam)<br>`2017.03–2017.24` | `+0.54` | **Pre-dawn North (prime Feb–Jun)**<br>Palomar `0.3 → 2.3 h` at `X < 2.0` (`min X = 1.18`) | Strong reddening + AllWISE `W1 − W2 = +0.424`; **cool-companion (M/BD) eclipse vs. dust open**; 7 faint out-of-window NEOWISE detections; 0 SPARCL/DESI DR1/SDSS spectra; outside public eRASS1 (`l = 26.0°`), ROSAT quiet; **no ZTF recurrence (`1,709` clean epochs, 2018.23–2025.68)**. |
| **`2212797391765189760`** | Pre-ZTF North (`GALEX J223900.7+665501`) | `22:39:00.58 +66:55:00.2`<br>(`339.75240°, +66.91672°`)<br>`pm = (−36.12, −23.69) mas/yr` | `19.20`<br>`271 pc` | `+0.40 mag`<br>(`31%`) | **Gaia-only** (Pan-STARRS DR2 `67` dets all pre-2015 [max `2014-06-16`], PTF `0` images, ZTF starts `2018.25`) | `7 / 4` (`158 d`)<br>`2015.35–2015.78` | `+0.18` | **Evening circumpolar North**<br>Palomar `4.7 → 2.7 h` at `X < 2.0` (`min X = 1.23`) | Shallowest (`31%`), crisp FOV-pair repeatability and robust LOVO; outside public eRASS1 (`l = 110.5°`), ROSAT & SPARCL non-detection; **no ZTF recurrence (`1,542` clean epochs, 2018.25–2025.80)**. |

*Archive note:* `verify/corroborated_survivors.csv` retains `ztf_n_epochs = 0` for `1211746751082986880` and `2212797391765189760` from an IRSA API timeout during the earlier batch sweep; the targeted live IRSA ZTF light-curve results (`1,709` and `1,542` clean epochs, `BAD_CATFLAGS_MASK=32768`, `3"` cone) are recorded in `verify/silver_wd_candidates.csv` and `verify/top15_forensic_dossier.json`.

**Secondary bright-star screen (Arm 2, `G < 16`, `RA 1h–11h`):** A ranked discovery screen across `464/1,788` `VariSummary` shards also surfaced one bright Southern multi-year reddened dipper, **`Gaia DR4 5353424194707211520`** (`IRAS 10492-5357`, `RA 162.85080°, Dec −54.22474°`, ICRS Gaia DR4 ep. `2017.5`, `pm = (−6.92, +3.78) mas/yr`, `l = 285.9°`, `G = 15.98`, `d = 2,400 pc`, peak `ΔG = +1.88 mag` [`82%`], `52` transits / `33` visits over `1,964 d`, `W1 − W2 = +1.073`, eRASS1 & ROSAT 2RXS non-detection; saturates Rubin). Spectroscopy is required to distinguish a YSO from a circumstellar disk eclipser.

---

## Controls, Completeness & Ruled-Out Audit

- **Known-object & negative controls ([`verify/gate2_controls_table.csv`](verify/gate2_controls_table.csv), [`verify/gate2_controls_receipt.json`](verify/gate2_controls_receipt.json)):**
  - **Known transiting-debris WDs:** **All 5 preregistered must-recover controls (`5/5`: `WD 1145+017`, `ZTF J0139+5245`, `ZTF J1302+1650`, `WD J0923+7326`, `WD J1944+4557`) and `6` of `11` known transiting-debris WDs overall** (adding `SDSS J0107+2107`; thresholds tuned on these controls prior to unblinding), plus **1 blind recovery of `ZTF J0850+1956`** (`661504265860547200`) in the Northern sweep.
  - **Main-sequence / giant dippers:** `3/3` recovered (`Gaia-GIC-1`, `374.1 d` LS peak; `Gaia17bpp`, DR4 ID `1824311896201873920`; `Gaia21bcv`, `2019-08-18` onset).
  - **Strict post-2020 flat negative controls:** **`0/4` false positives** (`ASASSN-24fw`, `ZTF J2327+0019`, `ZTF J1944-2451`, `ZTF J1946+5543`).
- **Injection-recovery & false-positive calibration ([`verify/gate3_calibration_summary.json`](verify/gate3_calibration_summary.json), [`figures/gate3_completeness.png`](figures/gate3_completeness.png)):**
  - `16,800` synthetic injections across `499` real non-variable Gaia DR4 WD cadences (`mean baseline = 5.226 yr`, `75` merged Gaia PHOTO/spacecraft gap windows masked [`348.1 d`, `17.4%`]).
  - Flip test: `0/499` on non-variable WDs (`95% UL < 0.60%` per source); `0/1,000` on time-shuffled light curves; `223/4,037 = 5.52%` on prefiltered variable WDs (reflecting real CV/flaring brightenings).
  - Mean `30–365 d` pre-veto detector recovery: Boxcar `53.83%` (`25%` depth) and `57.50%` (`50%` depth); asymmetric FRED `2.17%` (`25%` depth) and `51.67%` (`50%` depth).
- **277 ruled-out & demoted contaminants ([`verify/RULED_OUT.csv`](verify/RULED_OUT.csv)):** Every rejected or demoted source across Arm 1 (`206` rows; known debris WD controls excluded) and Arm 2 (`71` rows) is logged with stage and cause (`187` instrumental/extragalactic vetoes, `48` Arm 2 instrumental/R CrB vetoes, `34` SIMBAD/VSX known contaminants, `6` independent-audit demotions, `2` eROSITA eRASS1 X-ray kills).
- **Why no population occurrence rate is published:** Survey branches used heterogeneous prefilters (`AllSourcePhotometry` on `10,293` native southern WDs vs `VariSummary` on `24,363` southern + `86,532` northern Gentile Fusillo et al. 2021 WDs), the native southern ESA TAP `/sync` query truncated below `Dec = −58.38°`, instrumental vetoes were not embedded inside Gate 3, the implemented CMD locus (`M_G > 9.5`, `M_G > 10.0 + 2.6(BP−RP)`) was tightened relative to [`PREREG_v1.1.yaml`](PREREG_v1.1.yaml), and `25%`-depth completeness is acutely profile-sensitive (`T_detectable ≈ 0.0349 D` under FRED). Full details: [`verify/independent_audit_summary.md`](verify/independent_audit_summary.md) and [`reports/TECHNICAL_REPORT.md`](reports/TECHNICAL_REPORT.md).

---

## Local Verification & Reproduction

### 1. Instant Integrity Verification (zero external dependencies, `< 1 s`)

```bash
python3 scripts/verify_release.py
```

Verifies SHA-256 checksums (`PREREG_v1.1.yaml` against `PREREG_v1.1.sha256` and `verify/gate2_controls_receipt.json`, plus `verify/frozen_dr4_ranking.csv`), Gate 2 control counts, Gate 3 injection/FP metrics, exact consistency of `verify/silver_wd_candidates.csv` against `verify/corroborated_survivors.csv` and `verify/top15_forensic_dossier.json` (including Galactic-hemisphere eRASS1 footprint checks), `verify/RULED_OUT.csv` (`277` rows, `0` overlap with Silver WDs or known debris controls), and Python syntax across all `src/` and `scripts/` modules.

### 2. As-Executed Pipeline Scripts

For instant `< 1 s` verification of all frozen outputs, run `python3 scripts/verify_release.py` above. The scripts below document the as-executed Gaia DR4 pipeline (`PYTHONPATH=.`, dependencies in [`pyproject.toml`](pyproject.toml), Python `>= 3.10`):

```bash
pip install -e .
```

```bash
PYTHONPATH=. python3 scripts/01_gate2_controls.py
PYTHONPATH=. python3 scripts/02a_fetch_allsky_wd_locus.py
PYTHONPATH=. python3 scripts/02_arm1_wd_sweep.py
PYTHONPATH=. python3 scripts/02b_arm1_gf21_allsky.py
PYTHONPATH=. python3 scripts/03_arm2_bright_sweep.py
PYTHONPATH=. python3 scripts/04_gate3_injection_flip.py
PYTHONPATH=. python3 scripts/05_freeze_and_corroborate.py
PYTHONPATH=. python3 scripts/06_make_figures.py
PYTHONPATH=. python3 scripts/07_build_ruled_out_and_rate.py
PYTHONPATH=. python3 scripts/08_deep_forensics_top_candidates.py
PYTHONPATH=. python3 src/verify_archival_followup.py
PYTHONPATH=. python3 scripts/09_make_multitelescope_figure.py
```

*Important notes:*
- Intermediate input tables (`data/arm1/wd_raw_south30.csv`, `data/arm1/gf21_allsky_g19p5_snr5.csv`, `data/gaia_gap.csv`) and raw downloaded `EpochPhotometry` Parquet caches under `data/` are **not bundled in git**; scripts `02`–`08` expect those intermediate tables to be staged under `data/` (whereas `06_make_figures.py` [Gate 3 heatmap], `07_build_ruled_out_and_rate.py`, and `verify_release.py` run directly on the tracked `verify/` artifacts).
- `PREREG_v1.1.yaml` is preserved verbatim and byte-identical to its pre-unblinding SHA-256 (`d4e147a1...`) for cryptographic auditability; its internal header reference to commit `fd6769f` predates this squashed single-commit public release, and the 4 Silver candidates come from the expanded GF21/`VariSummary` branches added after `PREREG_v1.1.yaml` was frozen.

---

## Repository Layout

```text
.
├── README.md                                 # Overview, Silver-4 catalog, quickstart
├── PREREG_v1.1.yaml                          # Frozen pre-unblinding protocol (byte-identical)
├── PREREG_v1.1.sha256                        # SHA-256 lock matching gate2_controls_receipt.json
├── pyproject.toml                            # Python >=3.10 dependencies
├── LICENSE                                   # MIT (code) + CC-BY-4.0 (data/figures) + Gaia credit
├── CITATION.cff                              # Citation metadata
├── figures/
│   ├── silver_multitelescope_confirmation.png # Multi-telescope Gaia+DECam+SkyMapper LCs & FITS cutouts
│   ├── silver4_wd_lightcurves.png            # Publication 2x2 G/BP/RP light curves (4 Silver WDs)
│   └── gate3_completeness.png                # Boxcar vs FRED completeness (499 real WD cadences)
├── reports/
│   └── TECHNICAL_REPORT.md                   # Methods, control calibration, candidate notes, references
├── src/
│   ├── gaia_cdn.py                           # Direct ESA CDN77 VOParquet HEALPix shard streamer
│   ├── scan_law.py                           # Gaia OBMT-to-JD scan-law geometry & gap windows
│   ├── dip_detector.py                       # Mode A/B multi-band dip detector & flip test
│   ├── vetting.py                            # Crowding, SpuriousSignal & Kuiper scan-angle vetoes
│   ├── archive_clients.py                    # SIMBAD, VSX, AllWISE/NEOWISE, ZTF, eRASS1, SPHEREx
│   └── verify_archival_followup.py           # Deterministic DECam/SkyMapper/PS1/SPARCL image verifier
├── scripts/
│   ├── verify_release.py                     # 1-command local checksum & artifact verifier (stdlib)
│   ├── 01_…08_*.py                           # Reproducible end-to-end Gaia DR4 pipeline scripts
│   └── 09_make_multitelescope_figure.py      # Multi-telescope LC + matched DECam cutout figure generator
└── verify/
    ├── silver_wd_candidates.csv              # 4 Silver-tier WD candidates (observer-ready CSV)
    ├── archival_followup_summary.json        # Full DECam/SkyMapper/PS1/SPARCL provenance & photometry
    ├── RULED_OUT.csv                         # 277 rejected/demoted targets with stage & cause
    ├── independent_audit_summary.md          # Raw-Parquet audit & selection-function disclosure
    ├── gate2_controls_{table.csv,receipt.json}
    ├── gate3_{calibration_summary.json,completeness_grid.csv}
    ├── frozen_dr4_ranking.{csv,sha256}       # Frozen DR4-only ranking prior to external queries
    ├── corroborated_survivors.csv            # Multi-survey corroboration table
    ├── top15_forensic_dossier.json           # Transit-level dossier for top 15 novel targets
    └── arm{1_wd,2_bright}_*.{csv,json}       # Branch-level vetted tables & run summaries
```

---

## AI-Tooling Disclosure, License & Attribution

**AI-Assisted Tooling:** Large language model coding assistants were used to help draft pipeline code, run independent checks on raw epoch photometry, and edit documentation. All scientific methodology, candidate selection, verification of quantitative claims against Gaia DR4 data products, and release decisions were reviewed and remain the sole responsibility of the author.

**Thanks:** James Guillochon ([@guillochon](https://github.com/guillochon)) contributed the archival DSS plate photometry in [`plates/`](plates/README.md) ([#1](https://github.com/carson-olaf/gaia-dr4-deep-dimming/pull/1)).

**License & Gaia DR4 Acknowledgement:** Code is licensed under **MIT**; derived catalogs, verification artifacts, and figures are licensed under **CC-BY-4.0** (see [`LICENSE`](LICENSE) and [`CITATION.cff`](CITATION.cff)). This work makes use of data from the European Space Agency (ESA) mission [Gaia](https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis Consortium (DPAC).
