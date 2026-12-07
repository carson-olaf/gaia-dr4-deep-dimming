# Independent Raw-Photometry & Selection-Function Audit Summary

- **Audit Date (UTC):** 2026-12-03
- **Scope:** Independent read-only re-verification of raw local Gaia DR4 `EpochPhotometry` Parquet files, Gate 2 control replays, Gate 3 completeness/false-positive outputs, and top-10 novel candidates prior to public release.
- **Top-Line Verdict:** **PASS for genuine photometric variability** (`0` instrumental glitches among top 10; `5` Silver-tier survivors [`4` white dwarfs + `1` bright Southern reddened dipper], `5` demoted, `0` Gold until spectroscopy). **FAIL for publishing a calibrated population occurrence rate** — no population rate is claimed in this release because branch pipelines, southern TAP footprint coverage, and veto modeling are not yet uniform.

---

## 1. Candidate-Level Forensic Audit (Top 10 Novel Targets)

All **166 individual dip transits** across the top 10 uncataloged candidates were inspected directly from raw `EpochPhotometry` Parquet files, recomputing `G`-band significance, paired-transit `Δ(BP−RP)` color shifts, visibility-period grouping (`> 4 d` gap), leave-one-visibility-period-out (LOVO) detector recovery, and Lomb–Scargle (LS) / Phase Dispersion Minimization (PDM) periodograms over `0.05–20 d`.

| Gaia DR4 `source_id` | Dip Transits / Visits | Span | Paired `Δ(BP−RP)` | Audit Verdict |
|---|---:|---:|---:|---|
| `5266565932888683904` | 6 / 4 | 126 d | +0.09 | **SURVIVE — Silver (WD).** Strong episodic obscuration; LMC-outskirts WISE/SPHEREx crowding caveat. |
| `5411745104625657344` | 6 / 4 | 239 d | +0.06 | **SURVIVE — Silver (WD).** Repeated multi-visit dips and robust LOVO recovery. |
| `1211746751082986880` | 4 / 3 | 52 d | +0.54 | **SURVIVE — Silver (WD).** Robust episodic reddening; cool-companion eclipse vs dust remains open. |
| `2212797391765189760` | 7 / 4 | 158 d | +0.18 | **SURVIVE — Silver (WD).** Crisp repeated FOV-pair agreement; shallow (`31%`) but credible. |
| `5353424194707211520` | 52 / 33 | 1,964 d | +0.21 | **SURVIVE — Silver (Bright Arm 2).** Strong multi-year reddened dimming (`IRAS 10492-5357`); YSO vs disk eclipser must be tested spectroscopically. |
| `4646377710523903104` | 18 / 16 | 1,813 d | +0.01 | **DEMOTE.** High-duty-cycle variability, cataloged VSX `VAR`, CV/polar alternatives. |
| `2998557775919008384` | 4 / 3 | 182 d | −0.21 | **DEMOTE.** Gaia CV classification, blueward dip, no comparable post-2018 ZTF deep dips. |
| `207188917421015808` | 5 / 3 | 376 d | −0.16 | **DEMOTE.** Fails LOVO in 2/3 dip visits; strong `1.888 h` PDM compact-binary alternative. |
| `5312193917416564224` | 32 / 19 | 818 d | +0.10 | **DEMOTE.** Gaia irregular-variable class; smooth secular variability; `5.996 h` LS peak is Gaia 6 h spin alias. |
| `5311058843461824000` | 32 / 20 | 1,730 d | +0.05 | **DEMOTE.** Short-period and YSO alternatives; large NEOWISE IR variability (`ΔW1 = 1.20 mag`). |

**Totals:** `0` Gold (spectroscopy required), `5` Silver (`4` WDs + `1` Arm 2 bright dipper), `5` demoted into [`RULED_OUT.csv`](RULED_OUT.csv), `0` instrumental glitches.

### Visibility-Period & LOVO Checks
- All 10 candidates span at least `3` independent dip visibility periods (`> 4 d` gap).
- Nine of ten retain detector recovery under leave-one-visibility-period-out (LOVO) deletion; **`207188917421015808`** fails LOVO in two of three dip visits (its deepest `G = 20.876` transit lacks valid `BP` photometry) and is demoted.
- Multi-month separation between dip epochs rules out a single transient glitch, **not** short-duration recurrent eclipses. Every candidate table therefore reports `transits / scans / visits / epoch span` rather than assuming a continuous eclipse.

### Periodicity Checks (`0.05–20 d`)
| Target (shortened ID) | Best Raw LS / PDM Period | Nominal FAP / Ratio | Interpretation |
|---|---:|---:|---|
| `464637…` | LS `2.267 d` | `0.0026` | Weakens and shifts under visit-level subsampling. |
| `207188…` | PDM `1.888 h` | ratio `0.089` | Strong compact-binary alternative; demoted from debris shortlist. |
| `531219…` | LS `5.996 h` | `0.00062` | Matches Gaia's 6-hour spin period (sampling alias); demoted. |
| `531105…` | LS `1.556 h` | `0.00575` | Disappears under visit subsampling; demoted on YSO/IR grounds. |
| `535342…` | LS `1.920 h` | `0.0198` | Not robust to visit subsampling. |

Sparse Gaia cadence cannot exclude narrow periodic eclipses from WD+M-dwarf or WD+brown-dwarf binaries; follow-up optical/NIR spectroscopy and time-series photometry are required to establish physical origin.

### Targeted Forensic Notes
- **`5266565932888683904`:** Lies `7.04°` east of the LMC center at ecliptic latitude `β = −83.81°`, so its `997` SPHEREx observations reflect polar scanning depth rather than independent obscuration detections. Gaia parallax (`d = 232 pc`, `SNR = 40.2`, `RUWE = 0.998`) confirms a foreground white dwarf with zero Gaia neighbors within `2"`; angular crowding on WISE/SPHEREx scales remains unverified, and a 4-epoch NEOWISE `37σ` outlier is excluded from supporting evidence.
- **`2998557775919008384`:** Archival ZTF coverage (`639` epochs: `300` `zg`, `339` `zr`) shows maximum post-2018 excursions of `0.214` and `0.224 mag` (latest 5-point offsets `−0.005` and `+0.003 mag`), demonstrating no post-2018 ZTF recurrence above the `0.30 mag` Gaia threshold; demoted alongside its Gaia CV classification and blueward dip (`Δ(BP−RP) = −0.21`).

---

## 2. Why No Calibrated Population Occurrence Rate Is Published

An occurrence-rate calculation failed audit on five selection-function blockers and is intentionally withheld from this release:

1. **Heterogeneous parent prefilters across survey branches:**

| Survey Branch | Parent WDs | `VariSummary` Membership | Epoch Sources Evaluated |
|---|---:|---:|---:|
| Native DR4 `south30` (`AllSourcePhotometry`) | 10,293 | — | 4,037 |
| Southern GF21 remainder (`VariSummary`) | 24,363 | 5,200 (21.3%) | 41 |
| Northern GF21 (`VariSummary`) | 86,532 | 16,259 (18.8%) | 142 |

2. **Far-southern TAP truncation in native `south30`:** The ESA TAP `/sync` query used for native `south30` truncated below `Dec = −58.381°` (final native parent stops at `−57.047°`). Both Southern Silver WDs (`Dec −71.1°` and `−45.7°`) were recovered through the untruncated Gentile Fusillo et al. (2021) Southern branch (`south30_gf21_rest`).
3. **Unmodeled instrumental vetoes in Gate 3:** `153/157` native southern raw detections failed instrumental vetoes; Gate 3 injection-recovery measured cadence/detector completeness without applying the full veto stack inside the injection loop.
4. **CMD locus refinement & GF21 denominator harmonization:** The implemented white-dwarf locus (`M_G > 9.5`, `M_G > 10.0 + 2.6(BP−RP)`) was tightened relative to `PREREG_v1.1.yaml` (`M_G > 8.5`, `M_G > 5.0 + 3.8(BP−RP)`) to remove M-dwarf and blended Galactic-plane contaminants, and not all GF21 denominator sources were independently filtered against DR4 astrometric cuts.
5. **Acute event-profile sensitivity (FRED threshold-crossing physics):** At `25%` peak flux attenuation (`0.31235 mag`), the detector's `0.30 mag` (`24.142%`) threshold sits near the peak of an asymmetric FRED profile, yielding detectable duration `T_detectable = (τ_rise + τ_decay) ln(0.25 / 0.24142) ≈ 0.0349 D` (`1.05 d` for `D = 30 d`, `3.49 d` for `100 d`, `12.74 d` for `365 d`). The contrast between `53.83%` boxcar and `2.17%` FRED recovery over `30–365 d` is physically exact and shows that any calibrated rate requires an explicit event-profile population model.

---

## 3. Methodological Notes & Provenance Audit

- **Checksums & scope provenance verified:** Detector thresholds in `PREREG_v1.1.yaml` (`d4e147a1...`, preserved verbatim; its internal header reference to `fd6769f` predates this squashed public release) were hash-frozen before unblinding and match `PREREG_v1.1.sha256` and `gate2_controls_receipt.json`; `frozen_dr4_ranking.csv` (`219c2c9e...`) matches `frozen_dr4_ranking.sha256`. All 4 Silver WDs come from the expanded GF21/`VariSummary` branches added after `PREREG_v1.1.yaml`.
- **Gate 2 controls independently replayed:** All 18 control light curves reproduce identically (**all 5 preregistered must-recover debris WDs; `6` of `11` known transiting-debris WDs overall — thresholds tuned on these controls — plus blind recovery of `ZTF J0850+1956` in `north_gf21`**; `3/3` MS/giant dippers; `0/4` false positives on strict post-2020 flat negative controls). Known debris WD controls (`WD J0923+7326`, `ZTF J1302+1650`) are excluded from the `277`-row contaminant log (`verify/RULED_OUT.csv`). Arm 2 positive controls are fainter than `G = 16`, validating detector sensitivity rather than Arm 2 survey completeness.
- **False-positive calibration transparency:** The `0/499` nonvariable white-dwarf flip test corresponds to a 95% one-sided upper limit of `< 0.60%` per non-variable source (`0/1,000` on time-shuffled light curves; single-source detector noise rather than an aggregate bound across all `4,220` evaluated variable sources), reported alongside the `223/4,037 = 5.52%` flip rate on prefiltered variable white dwarfs (reflecting real brightening/outbursting CVs).
- **X-ray footprint & live ZTF recurrence:** Public eROSITA eRASS1 covers only the western Galactic hemisphere (`l > 180°`), so eRASS1 non-detection applies to the southern pair only (`l = 281.9°, 273.6°`, plus Arm 2 `5353424194707211520` at `l = 285.9°`), while the northern pair lies outside the eRASS1 western footprint (`l = 26.0°, 110.5°`); ROSAT 2RXS non-detection covers all four. Targeted live IRSA ZTF light curves (`3"` cone, `BAD_CATFLAGS_MASK=32768`, `catflags == 0`) supersede the earlier batch API timeouts (`ztf_n_epochs = 0` in `corroborated_survivors.csv`) and confirm no ZTF recurrence (`2018.2–2025.8`) on either northern Silver WD (`1,709` clean epochs on `1211746751082986880` [`zr`/`zi` flat, `3` isolated `< 5σ` faint `zg` points `> 0.30 mag`]; `1,542` clean epochs on `2212797391765189760` [`0` dips `> 0.30 mag`]). The combined `BP/RP` metric (`sqrt(N) * median(z_i)`) is a breakdown-resistant filter rather than a calibrated Gaussian Z-score under correlated transit noise.
- **Arm 2 scope:** Arm 2 (`G < 16`, `RA 1h–11h`, `464/1,788` `VariSummary` shards, `4,000`-source rank cap, `463/2,207` epoch-evaluated) is a ranked discovery screen, not a volume-complete census.
