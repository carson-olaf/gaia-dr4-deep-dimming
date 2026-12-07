# Gaia DR4 Deep-Dimming White-Dwarf Search (2014.6–2020.1) — Technical Report

**Scope:** Multi-band (`G`, `BP`, `RP`) search for deep episodic dimming in Gaia DR4 epoch photometry (`2014.6–2020.1`, ~66 months) across `121,188` deduplicated white dwarfs (`G < 19.5`, `parallax_corr / parallax_error > 5`), targeting the ZTF-blind Southern sky (`Dec < −30°`) and the pre-ZTF epoch (`2014–2018`), complemented by a ranked bright-star screen (`G < 16`, `RA 1h–11h`).

**Release Date:** 2026-12-03 (Gaia DR4 public release; 100% public ESA CDN77 VOParquet + CfA VizieR + public multi-survey archives).

---

## 1. Executive Summary

- **Control Recovery & Calibration:** Across `121,188` white dwarfs (`34,656` South `Dec < −30°` + `86,532` North `Dec ≥ −30°`), the multi-band dip detector — whose thresholds were tuned on Gate 2 controls and hash-frozen before unblinding — recovered **all 5 preregistered must-recover controls (`6` of `11` known transiting-debris white dwarfs overall, plus `1` blind recovery of `ZTF J0850+1956`)**, `3/3` main-sequence/giant reference dippers (`Gaia-GIC-1`, `Gaia17bpp`, `Gaia21bcv`), and produced **`0/4` false positives** on strict post-2020 flat negative controls.
- **Four Silver-Tier White-Dwarf Candidates:** After instrumental vetoes, X-ray/catalog cross-matching, and an independent raw-Parquet audit of all `166` individual dip transits across the top 10 uncataloged candidates, **4 white dwarfs** (all from the expanded Gentile Fusillo et al. 2021 / `VariSummary` branches added after `PREREG_v1.1.yaml`) survive as Silver-tier follow-up candidates: **2 in the ZTF-blind Southern sky** (`Dec −71.1°` and `−45.7°`) and **2 in the pre-ZTF Northern sky** (`2015.35–2015.78` and `2017.03–2017.17`). All 4 show multi-band (`G/BP/RP`) dimming across `≥ 3` independent visibility periods (`> 4 d` gap), pass leave-one-visibility-period-out (LOVO) recovery, and have **eRASS1 non-detection (southern pair only; northern pair lies at `l = 26°`, `110°` outside the public eRASS1 western hemisphere) and ROSAT 2RXS non-detection (all four)**. Live IRSA ZTF light curves (`2018.2–2025.8`) confirm no post-2018 recurrence on either northern candidate. **Spectroscopy and high-cadence photometry are required before claiming confirmed planetary debris** over cool-companion eclipses or low-state cataclysmic variables.
- **Secondary Bright-Star Discovery (Arm 2):** A ranked screen of bright stars (`G < 16`, `RA 1h–11h`, `464/1,788` `VariSummary` shards) surfaced 1 Silver-tier Southern multi-year reddened dipper, **`Gaia DR4 5353424194707211520`** (`IRAS 10492-5357`, `G = 15.98`, `ΔG = +1.88 mag`, `52` transits / `33` visits over `1,964 d`, `W1 − W2 = +1.073`, eRASS1 [`l = 285.9°`] and ROSAT 2RXS non-detection), which requires spectroscopy to distinguish a young stellar object (YSO) from a circumstellar disk eclipser.
- **Complete Contaminant Audit (`verify/RULED_OUT.csv`):** All `277` rejected or demoted sources (known debris WD controls excluded) — instrumental vetoes, cataloged CVs/EBs/LPVs/YSOs, eROSITA eRASS1 X-ray emitters, and 6 late-stage / raw-photometry audit demotions — are documented with explicit rejection reasons.
- **No Calibrated Occurrence Rate Claimed:** A population occurrence rate is intentionally withheld in this release because survey branches used heterogeneous prefilters (`AllSourcePhotometry` vs `VariSummary`), the native southern TAP `/sync` query truncated below `Dec = −58.38°`, instrumental vetoes were not embedded inside the Gate 3 injection loop, and `25%`-depth completeness is acutely profile-dependent (`53.83%` boxcar vs `2.17%` FRED due to `T_detectable ≈ 0.0349 D`). See [`verify/independent_audit_summary.md`](../verify/independent_audit_summary.md).

---

## 2. Pipeline Architecture & Verification Gates

### Data Access & Scan-Law Geometry
- **Zero-DataLink Bulk Streaming (`src/gaia_cdn.py`, `src/scan_law.py`):** Epoch photometry (`EpochPhotometry`), astrometry (`GaiaSource`), crowding (`GaiaSourceEnvironment`), scan-angle harmonics (`SpuriousSignal`), variability summaries (`VariSummary`), and spacecraft scan angles (`CommandedScanLaw`, converted via `jd = 1396.843600 + 1.157407423543455e-14 * obmt_ns`, max residual `16 µs`) were streamed directly from ESA CDN77 VOParquet via HEALPix Level-12 shard routing.
- **All-Sky White-Dwarf Catalog (`scripts/02b_arm1_gf21_allsky.py`):** Gentile Fusillo et al. (2021) white dwarfs (`G < 19.5`, `parallax/σ > 5`) were retrieved from CfA VizieR and deduplicated against the native DR4 southern locus to assemble `121,188` white dwarfs (`10,293` native `south30` + `24,363` `south30_gf21_rest` + `86,532` `north_gf21`).
- **Protocol & CMD Locus Disclosure:** Detector thresholds in `PREREG_v1.1.yaml` (preserved verbatim and byte-identical for SHA-256 verification, `d4e147a1...`; its internal header comment referencing commit `fd6769f` predates this squashed public release) were hash-frozen before unblinding. The expanded Gentile Fusillo et al. (2021) / `VariSummary` branches (from which all 4 Silver candidates derive) were added after `PREREG_v1.1.yaml`, and during implementation the native CMD cut was tightened from `M_G > 8.5, M_G > 5.0 + 3.8(BP − RP)` to `M_G > 9.5, M_G > 10.0 + 2.6(BP − RP)` to eliminate M-dwarf and blended Galactic-plane leaks.

### Multi-Band Detector & Instrumental Vetoes (`src/dip_detector.py`, `src/vetting.py`)
1. **Gap Masking:** `75` merged major Gaia PHOTO (`≥ 1 hr`) and spacecraft-anomaly (`≥ 0.5 hr`) gap windows (`348.1 d`, `17.4%` of mission) are masked before continuum estimation.
2. **Mode A (Episodic / Transiting Dips):** Symmetric out-of-transit quartile baseline (`Q25` for dimming, `Q75` for brightening flip test), `ΔG ≥ 0.30 mag` (Arm 1) or `≥ 0.176 mag` (Arm 2), `Z_G ≥ 5.0`, FOV-pair clustering (`0.15 d`), `≥ 2` independent scans, and simultaneous `BP`/`RP` dimming (`sqrt(N) * median(z_i) ≥ 3.0`, `frac_both_pos ≥ 0.65`).
3. **Mode B (Long Deep Eclipses):** `Q15`/`Q85` baseline, `ΔG ≥ 0.50 mag`, `≥ 5` scans, `≥ 30 d` span, `Abbe < 0.65`.
4. **Instrumental Vetoes:**
   - Crowding (`GaiaSourceEnvironment`): rejects neighbors within `75 mas–2"` brighter than `G_target + 3.0` (the `75 mas` lower bound filters self-matches in DR4).
   - Scan-angle harmonic blends (`SpuriousSignal`): rejects `sig24 > 5` and `ampl24 ≥ 0.30 * max_delta_g`.
   - Scan-angle alignment (2,000-permutation 2-sample Kuiper test against `CommandedScanLaw`): vetoes `p ≤ 0.01` when `Abbe ≥ 0.35`, logged for all candidates.

### Verification Summary
- **Gate 2 Controls (`verify/gate2_controls_table.csv`, `verify/gate2_controls_receipt.json`):**
  - Known debris WDs: **all 5 preregistered must-recover controls** (`WD 1145+017`, `ZTF J0139+5245`, `ZTF J1302+1650`, `WD J0923+7326`, `WD J1944+4557`) and **`6` of `11` known transiting-debris WDs overall** (adding `SDSS J0107+2107`; detector thresholds tuned on these controls prior to unblinding), plus **1 blind recovery of `ZTF J0850+1956`** (`661504265860547200`) in `north_gf21`. Five shallower or single-scan WDs in the 11-object control list did not exceed `≥ 2` scans at `ΔG ≥ 0.30 mag` in DR4.
  - Main-sequence / giant dippers: `3/3` recovered (`Gaia-GIC-1`, `ΔG = 0.589`, LS peak `374.1 d`, `FAP = 4.24e-3`; `Gaia17bpp`, DR4 ID `1824311896201873920`, `ΔG = 4.323`; `Gaia21bcv`, `ΔG = 2.519`, `2019-08-18` onset matching Hodapp et al. 2024).
  - Negative controls: **`0/4` false positives** on strict post-2020 flat stars (`ASASSN-24fw`, `ZTF J2327+0019`, `ZTF J1944-2451`, `ZTF J1946+5543`).
- **Gate 3 Completeness & False-Positive Calibration (`verify/gate3_calibration_summary.json`, `figures/gate3_completeness.png`):**
  - `16,800` synthetic injections (`2` profiles × `6` depths × `7` durations × `200`/cell) on `499` real non-variable Gaia DR4 white-dwarf cadences (`mean baseline = 5.226 yr`).
  - Mean `30–365 d` completeness: **Boxcar** `53.83%` (`25%` depth: `11% / 59% / 91.5%`) and `57.50%` (`50%` depth: `16% / 59.5% / 97%`); **Asymmetric FRED** `2.17%` (`25%` depth: `1% / 1% / 4.5%`) and `51.67%` (`50%` depth: `9.5% / 53% / 92.5%`).
  - False-positive calibration: `0/499` on nonvariable WD flip test (`95% UL < 0.60%` per source); `0/499` uninjected dips; `0/1,000` time-shuffled light curves; `223/4,037 = 5.52%` flip rate on prefiltered variable WDs (reflecting real CV/flaring brightenings).

![Gate 3 Injection-Recovery Completeness](../figures/gate3_completeness.png)

---

## 3. Silver-Tier Candidates (`N = 4` WDs + `1` Bright Dipper)

All four Silver white dwarfs pass multi-band `G/BP/RP` dimming across `≥ 3` independent visibility periods (`> 4 d` gap), LOVO recovery, zero Gaia neighbors within `2"`, clean `SpuriousSignal`, Kuiper `p > 0.05`, and **eRASS1 non-detection (southern pair only; northern pair lies at `l = 26°`, `110°` outside the public eRASS1 western hemisphere); ROSAT 2RXS non-detection (all four)**. Coordinates are ICRS at Gaia DR4 reference epoch `2017.5`. Machine-readable table: [`verify/silver_wd_candidates.csv`](../verify/silver_wd_candidates.csv).

![Silver-4 White-Dwarf Light Curves](../figures/silver4_wd_lightcurves.png)

| # | Gaia DR4 `source_id` | Regime | RA, Dec (deg; ICRS ep. 2017.5) & PM (`mas/yr`) | `G` / `d` (pc) | `P_WD` / `Teff` / `log g` | Peak `ΔG` (flux %) | Transits / Scans / Visits / Span | Paired `Δ(BP−RP)` | `Abbe` / `Kp` / `RUWE` | Key Caveat |
|---:|---|---|---|---:|---|---:|---|---:|---|---|
| 1 | **`5266565932888683904`** | ZTF-blind South | `101.64409, −71.13109`<br>`pm = (−12.29, −12.83)` | `18.87` / `232` | `0.977` / `10,935 K` / `8.03` | `+1.38` (`72%`) | `6 / 4 / 4 / 126 d` (`2016.99–2017.33`) | `+0.09` | `0.16 / 0.063 / 0.998` | `7.04°` E of LMC (`β = −83.81°`); zero Gaia neighbors `< 2"`; WISE/SPHEREx crowding unverified; eRASS1 (`l = 281.9°`) & ROSAT 2RXS non-detection; zero ZTF coverage. |
| 2 | **`5411745104625657344`** | ZTF-blind South | `148.69484, −45.67687`<br>`pm = (+7.79, +12.30)` | `19.32` / `169` | `0.991` / `8,247 K` / `8.20` | `+0.71` (`48%`) | `6 / 6 / 4 / 239 d` (`2018.67–2019.32`) | `+0.06` | `0.22 / 0.266 / 1.030` | Isolated field, robust LOVO; faint (`G = 19.32`); no WISE/NEOWISE detection; eRASS1 (`l = 273.6°`) & ROSAT 2RXS non-detection; zero ZTF coverage. |
| 3 | **`1211746751082986880`** | Pre-ZTF North | `228.35800, +18.67437`<br>`pm = (+0.56, +39.67)` | `19.36` / `93.3` | `0.997` / `5,977 K` / `8.31` | `+0.69` (`47%`) | `4 / 3 / 3 / 52 d` (`2017.03–2017.17`) | `+0.54` | `0.37 / 0.675 / 0.970` | Strong reddening + AllWISE `W1 − W2 = +0.424`; cool-companion (M/BD) eclipse vs dust open; outside eRASS1 western hemisphere (`l = 26.0°`), ROSAT 2RXS non-detection; no ZTF recurrence (`2018.23–2025.68`, `1,709` clean epochs: `zr`/`zi` flat, `3` isolated `< 5σ` faint `zg` points `> 0.30 mag`). |
| 4 | **`2212797391765189760`** | Pre-ZTF North (`GALEX J223900.7+665501`) | `339.75240, +66.91672`<br>`pm = (−36.12, −23.69)` | `19.20` / `271` | `0.995` / `12,239 K` / `8.18` | `+0.40` (`31%`) | `7 / 4 / 4 / 158 d` (`2015.35–2015.78`) | `+0.18` | `0.13 / 0.157 / 1.006` | Shallowest (`31%`), crisp FOV-pair repeatability and robust LOVO; outside eRASS1 western hemisphere (`l = 110.5°`), ROSAT 2RXS non-detection; no ZTF recurrence (`2018.25–2025.80`, `1,542` clean epochs: `0` dips `> 0.30 mag` in `zg`/`zr`). |

*ZTF provenance note:* `verify/corroborated_survivors.csv` records `ztf_n_epochs = 0` for the two Northern Silver WDs due to an automated IRSA API timeout during the batch corroboration sweep; live targeted IRSA queries (`3"` cone, `BAD_CATFLAGS_MASK=32768`, all `catflags == 0`) subsequently confirmed no post-2018 ZTF recurrence (`1,709` and `1,542` clean epochs, recorded in `verify/silver_wd_candidates.csv` and `verify/top15_forensic_dossier.json`).

### Secondary Arm 2 Bright Southern Candidate
- **`Gaia DR4 5353424194707211520`** (`IRAS 10492-5357`, `RA 162.85080°, Dec −54.22474°`, ICRS Gaia DR4 ep. `2017.5`, `pm = (−6.92, +3.78) mas/yr`, `l = 285.9°`, `G = 15.98`, `d = 2,400 pc` [ZP-corrected], `RUWE = 1.623`): Peak `ΔG = +1.88 mag` (`82.3%` flux drop), `52` transits / `38` scans / `33` visits spanning `1,964 d`, paired `Δ(BP − RP) = +0.21`, `Abbe = 0.015`, Kuiper `p = 0.281`, AllWISE `W1 − W2 = +1.073`, `434` NEOWISE epochs, eRASS1 and ROSAT 2RXS non-detection. Saturates Rubin Observatory (`G = 15.98`); requires optical/NIR spectroscopy to distinguish a YSO from a circumstellar disk eclipser.

---

## 4. Ruled-Out & Demoted Targets (`verify/RULED_OUT.csv` — 277 Rows)

All `277` rejected or demoted targets across Arm 1 (`206` rows; known debris WD controls excluded) and Arm 2 (`71` rows) are logged in [`verify/RULED_OUT.csv`](../verify/RULED_OUT.csv):
- **By arm:** `Arm1_WD_south30` (`157`), `Arm2_Bright` (`71`), `Arm1_WD_north_gf21` (`42`), `Arm1_WD_south30_gf21_rest` (`7`).
- **By rejection stage:** `instrumental_or_extragalactic_veto` (`187`), `instrumental_or_rcrb_veto` (`48`), `simbad_vsx_known_contaminant` (`34`), `gate4_redteam_demote` (`6`), `gate4_forensics_xray_cv` (`1`), `gate4_forensics_xray_yso` (`1`).

Key late-stage kills and demotions from the top-15 forensic shortlist:
- `4773800555448004992` (Arm 1 WD): eROSITA eRASS1 X-ray detection + Gaia CV class.
- `6775432066175912448` (Arm 1 WD): Gaia CV classification (`log g = 7.18`).
- `5252400619673721088` (Arm 2 Bright): eROSITA eRASS1 X-ray detection + `W1 − W2 = +0.56` (YSO).
- `2998557775919008384` (Arm 1 WD): Gaia CV class, blueward dip `Δ(BP − RP) = −0.21`, `639` post-2018 ZTF epochs flat (`≤ 0.22 mag`).
- `207188917421015808` (Arm 1 WD): fails LOVO in 2/3 dip visits; strong `P = 1.888 h` PDM compact-binary signal (dispersion ratio `0.089`).
- `4646377710523903104` (Arm 1 WD): high-duty-cycle variability (`18` transits / `16` visits over `1,813 d`), cataloged VSX `VAR`.
- `5312193917416564224` (Arm 2 Bright): Gaia irregular-variable class, smooth secular variability, `5.996 h` LS peak matches Gaia's 6 h spin alias.
- `5311058843461824000` (Arm 2 Bright): YSO and short-period (`1.556 h`) alternatives, `ΔW1 = 1.20 mag`.

---

## 5. References

- Gentile Fusillo, N. P., Tremblay, P.-E., Cukanovaite, E., et al. 2021, MNRAS, 508, 3877
- Hodapp, K. W., et al. 2024, AJ (Gaia21bcv 2019-08-18 occultation onset)
- Tzanidakis, A., & Davenport, J. R. A. 2025, arXiv:2508.03964 (Gaia-GIC-1, Gaia17bpp)
- van Roestel, J., Bhattacharjee, S., Guidry, J., et al. 2026, arXiv:2609.08923
