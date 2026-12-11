# The four Silver-tier white dwarfs on the UK Schmidt, POSS-I, Quick-V and POSS-II plates (1950–1995)

This folder measures the four white dwarfs on every Digitized Sky Survey (DSS) plate that covers them. The aim is to look for deep dimming before Gaia. The two southern white dwarfs are on three UK Schmidt plates each (SERC-J, SERC-I and an AAO-SES R plate). The two northern ones are on six plates each (POSS-I O and E, Quick V, POSS-II J, F and N). That makes 18 plates from 1950 to 1995.

**Result: no plate shows deep dimming.** The white dwarf is detected on 17 of the 18 plates, at S/N 3.5–27. On no detection is it more than 1.4σ fainter than the brightness expected from its Gaia DR3 G and BP−RP. The faintest point relative to expectation is +0.18 ± 0.13 mag (J0954−4540, SERC-J, 1980). No plate shows the white dwarf more than 0.3 mag fainter than expected beyond its 1σ error. The 18th plate is the 1984 SERC-I plate of J0954−4540; it does not reach the white dwarf's expected brightness. The null result is not strong evidence against recurring dips. The Gaia DR4 dips cover only 4–10 per cent of each star's Gaia transits, so random plates would miss them with a probability of 0.52–0.79 per star.

![The four white dwarfs on each plate](plate_photometry.png)

Each row is one white dwarf. The cutouts are 60″ square, north up and east left, and centred on the Gaia DR3 position moved to the plate date. The ticks mark the white dwarf. The right panel gives Δm, the plate magnitude minus the magnitude expected from Gaia DR3 colours; positive means fainter, as for ΔG in the Gaia DR4 search. The grey band reaches the deepest Gaia DR4 dip, and the dotted line marks the search's 0.3 mag threshold. The open triangle marks a 3σ plate limit where the white dwarf is not detected.

## Method

- **Plates.** `plate_photometry.py` fetches 20′ cutouts from the STScI DSS server for every DSS survey and keeps one plate per plate ID and date. The two GSC plate products repeat other plates and are counted once. At these positions the DSS serves one plate per survey, so overlapping plates of the same series are not included.
- **Positions.** Every Gaia DR3 source within 0.15° is moved from 2016.0 to the plate date with its proper motion. The white dwarfs move 12–43 mas/yr, so they shift by up to 2.7″ between 1950 and 2016.
- **Photometry.** The aperture has a 3″ radius, with the background taken as the median in a 10–20″ annulus. The 2.5″ and 4″ apertures are kept as checks in `plate_photometry.json`.
- **Calibration (local, per plate).** Blue plates (O, J) and Quick V are calibrated to g, red plates (E, F, AAO R) to r, and infrared plates (I, N) to i. The reference catalogue is SkyMapper DR4 in the south and Pan-STARRS1 DR2 in the north. The comparison stars are Gaia DR3 sources matched to that catalogue and point-like in it. They also have RUWE < 1.4 and no brighter neighbour within 10″. Each must be within 1.0 mag of the white dwarf's expected magnitude and within 0.5 mag of its colour (g−r, or r−i for i plates). The windows are widened if fewer than 15 stars qualify. Each plate uses 55–724 comparison stars. The fit is linear in instrumental magnitude, plus a colour term, clipped at 3σ. The error is the standard deviation of the comparison stars' leave-one-out residuals, so it includes the plate-to-plate and star-to-star scatter at the white dwarf's magnitude.
- **Expected brightness.** Each white dwarf's g, r and i are predicted from its Gaia DR3 G and BP−RP. The prediction uses a quadratic fit of (band − G) against BP−RP, made for unreddened point sources near the Galactic poles (SkyMapper DR4 within 1° of the south pole, 1,765–1,937 stars; PS1 DR2 within 0.5° of the north pole, 163–165 stars). Where the catalogue magnitude is reliable it agrees with the prediction to 0.01–0.14 mag. That holds for J0646−7107 in SkyMapper DR4 and for both northern white dwarfs in PS1, whose detections predate the Gaia dips. For J0954−4540 the SkyMapper DR4 mean is 0.37–0.41 mag fainter than predicted in g and r. That mean includes the 2019 dip epochs and is near the survey's limit, so it is not used.
- **Detection and limits.** The flux noise comes from aperture sums at 400 empty places on each plate. A white dwarf with S/N < 3 is given as a 3σ upper limit. Limits fainter than about 21 mag extrapolate the calibration well beyond its comparison stars and are not quoted below.
- **Independent check.** The same fit, made with Gaia DR3 G and BP−RP in place of the survey band and colour, is stored as `gaia_G_check`.

## Results

Δm is plate minus expected, so positive means fainter. "Expected" is from Gaia DR3 colours, with the catalogue magnitude in brackets.

| White dwarf | Plate | Date | Band | Plate mag | Expected | Δm (mag) | S/N | Comparison stars |
|---|---|---|---|---|---|---|---|---|
| J0646−7107 (G 18.83) | SERC-J J3895 | 1978 Feb 7 | g | 18.65 ± 0.15 | 18.79 (18.84) | −0.14 ± 0.15 | 23 | 65 |
| | SERC-I I11544 | 1986 Dec 21 | i | 18.76 ± 0.14 | 18.97 (19.11) | −0.21 ± 0.14 | 7.7 | 104 |
| | AAO-SES OR14120 | 1991 Feb 9 | r | 19.01 ± 0.13 | 18.88 (18.97) | +0.12 ± 0.13 | 11 | 59 |
| J0954−4540 (G 19.27) | SERC-J J5631 | 1980 Jan 24 | g | 19.49 ± 0.13 | 19.31 | +0.18 ± 0.13 | 12 | 109 |
| | SERC-I I8994 | 1984 Jan 23 | i | not detected, > 19.02 (3σ) | 19.32 | not constraining | 1.1 | 82 |
| | AAO-SES OR16506 | 1995 Feb 4 | r | 19.42 ± 0.09 | 19.30 | +0.12 ± 0.09 | 5.6 | 85 |
| J1513+1840 (G 19.34) | POSS-I O O91 | 1950 Apr 19 | g | 19.65 ± 0.22 | 19.75 (19.65) | −0.10 ± 0.22 | 14 | 57 |
| | POSS-I E E91 | 1950 Apr 19 | r | 19.08 ± 0.17 | 19.32 (19.31) | −0.24 ± 0.17 | 9.7 | 55 |
| | Quick V ST484 | 1983 Apr 16 | g | 19.67 ± 0.20 | 19.75 (19.65) | −0.09 ± 0.20 | 5.7 | 58 |
| | POSS-II J SJ00438 | 1986 Apr 8 | g | 19.71 ± 0.10 | 19.75 (19.65) | −0.05 ± 0.10 | 23 | 55 |
| | POSS-II N SN05033 | 1993 Mar 4 | i | 19.27 ± 0.14 | 19.15 (19.17) | +0.12 ± 0.14 | 6.7 | 70 |
| | POSS-II F SF05055 | 1993 Mar 22 | r | 19.32 ± 0.11 | 19.32 (19.31) | +0.00 ± 0.11 | 19 | 58 |
| J2239+6655 (G 19.24) | POSS-I O O553 | 1952 Aug 18 | g | 19.24 ± 0.28 | 19.19 (19.17) | +0.06 ± 0.28 | 16 | 374 |
| | POSS-I E E553 | 1952 Aug 18 | r | 18.69 ± 0.33 | 19.37 (19.26) | −0.68 ± 0.33 | 12 | 724 |
| | Quick V ST628 | 1983 Sep 5 | g | 18.94 ± 0.15 | 19.19 (19.17) | −0.24 ± 0.15 | 7.7 | 379 |
| | POSS-II N SN04103 | 1991 Jul 23 | i | 19.51 ± 0.26 | 19.51 (19.40) | +0.00 ± 0.26 | 3.5 | 240 |
| | POSS-II J SJ04146 | 1991 Aug 8 | g | 19.03 ± 0.12 | 19.19 (19.17) | −0.15 ± 0.12 | 27 | 376 |
| | POSS-II F SF04191 | 1991 Sep 6 | r | 19.53 ± 0.21 | 19.37 (19.26) | +0.15 ± 0.21 | 7.5 | 711 |

- **J0646−7107** (deepest Gaia dip ΔG = +1.38 mag). It is normal on all three plates (1978–1991; largest Δm +0.12 ± 0.13). A 3σ fade of 0.40–0.45 mag would have been seen. In Gaia DR4, 6 of 66 clean transits (9.1 per cent) are in the dip, so three random plates miss it with probability 0.75. A dip as deep as the Gaia one would push it below the SERC-I limit (19.73), and it is detected there.
- **J0954−4540** (ΔG = +0.71 mag). It is normal on the SERC-J (1980) and AAO R (1995) plates (+0.18 ± 0.13 and +0.12 ± 0.09). A 3σ fade of 0.26–0.40 mag would have been seen. The 1984 SERC-I plate reaches only i = 19.02 (3σ), 0.3 mag brighter than the white dwarf's expected i = 19.32, so its non-detection says nothing. The dip fraction is 7.4 per cent, and the probability that three random plates miss it is 0.79.
- **J1513+1840** (ΔG = +0.69 mag). It is normal on all six plates (1950–1993), all within 1.4σ of the expectation; the largest Δm is +0.12 ± 0.14. A 3σ fade of 0.29–0.65 mag would have been seen. The dip fraction is 4.4 per cent, and the probability that six plates miss it is 0.76.
- **J2239+6655** (ΔG = +0.40 mag, the shallowest dip). The largest fade is +0.15 ± 0.21 mag (POSS-II F, 1991). No plate shows it fainter. With 3σ fades of 0.36–0.98 mag, these plates cannot test a 0.40 mag dip on any one plate. The field is reddened (b = +7.3°). Its comparison stars have a median g−r of 1.16, against −0.19 for the white dwarf, so the colour term is extrapolated by about 1.35 mag in colour. The 1952 POSS-I E plate puts the white dwarf 0.68 ± 0.33 mag *brighter* than expected. The 1.7″-pixel E plate probably blends it with the G = 18.59 star 7.8″ away. The independent Gaia-G calibration also differs from the survey calibration by up to 0.75 mag on this field. Treat the J2239+6655 magnitudes as good to about ±0.3–0.5 mag.

## Checks

- **Aperture.** With 2.5″ and 4″ apertures, Δm changes by at most 0.07 mag for the three other white dwarfs and by at most 0.16 mag for J2239+6655. No aperture gives a fade of more than +0.25 mag on any plate.
- **Gaia-G calibration.** For J0646−7107, J0954−4540 and J1513+1840, the Gaia G + BP−RP calibration gives Δm within 0.17 mag of the survey calibration on every plate. Neither calibration finds a fade.
- **Comparison stars as controls.** The quoted errors are the leave-one-out scatter of 55–724 comparison stars of similar magnitude on the same plate. They are 0.09–0.33 mag, as expected for DSS photometry at B_J, R ≈ 19–19.7.

## Limits

- **Cadence.** The 3–6 plates per star are single nights spread over 1950–1995. With Gaia dip fractions of 4–10 per cent, the chance that the plates catch a dip even if the dips recur at the same rate is 21–48 per cent per star. This search can rule out a star that was faint for most of the plate era. It cannot rule out recurring dips like those in Gaia.
- **Depth.** The white dwarfs are detected at S/N 3.5–27. Fades of 0.26–0.65 mag (3σ) would have been detected on the other three stars. Fades of 0.36–0.98 mag would have been detected on J2239+6655.
- **Infrared plates.** The SERC-I and POSS-II N plates reach i ≈ 19.0–20.2, so they barely detect the white dwarfs. On SERC-I 1984 the plate does not reach J0954−4540.
- **Colour.** The white dwarfs (BP−RP = 0.08–0.90) are bluer than most of their comparison stars. Even within the 0.5 mag colour window, the median comparison star is 0.06–0.43 mag redder in the survey colour (1.35–1.39 mag for J2239+6655, where the window had to be widened). A colour-term error of a few hundredths of a magnitude per 0.1 mag of colour is possible, and it is included only in part by the leave-one-out errors.

## Files

- `plate_photometry.py` fetches the DSS cutouts and the Gaia DR3, SkyMapper DR4 and PS1 DR2 catalogues, measures every plate, and writes `plate_photometry.json` (all numbers, checks and summaries) and `plate_photometry.csv` (one row per plate).
- `make_plate_figure.py` makes `plate_photometry.png`.
- `dss/` holds the DSS cutouts and the cached catalogues. It is git-ignored because the DSS images are licensed CC BY-NC-SA 4.0. `plate_photometry.py` downloads them again from `https://archive.stsci.edu/cgi-bin/dss_search`.

Run from the repository root:

```bash
uv run --no-project -q --with astroquery,astropy,photutils,numpy,requests,pyvo python plates/plate_photometry.py
uv run --no-project -q --with numpy,matplotlib,astropy,reproject python plates/make_plate_figure.py
```
