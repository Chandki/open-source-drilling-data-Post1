"""Generate realistic synthetic sample files shaped like Equinor Volve LWD
(CWLS LAS 2.0) and directional survey (WITSML v1.4.1.1) exports.

All values are synthetic and modeled for reproducible demonstration.
"""
import sys

sys.dont_write_bytecode = True

from pathlib import Path
import numpy as np

WELL = "15/9-F-SYN1"
NULL = -999.25


def _smooth_noise(rng: np.random.Generator, n: int, scale: float, window: int = 7) -> np.ndarray:
    raw = rng.normal(0.0, scale, n)
    kernel = np.hanning(window + 2)[1:-1]
    kernel /= kernel.sum()
    return np.convolve(raw, kernel, mode="same")


def _sigmoid(x: np.ndarray, center: float, width: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip((x - center) / max(width, 1e-6), -40.0, 40.0)))


def _band(d: np.ndarray, top: float, base: float, edge: float = 1.5) -> np.ndarray:
    return _sigmoid(d, top, edge) * (1.0 - _sigmoid(d, base, edge))


def make_las(path: Path, seed: int = 42) -> None:
    """Create a realistic North Sea Volve-style LAS 2.0 LWD log (2600-3450 m MD)
    with DEPT, GR, RT, RHOB, TNPH (Limestone matrix v/v), PEF (B/E), and DRHO (G/CC)."""
    rng = np.random.default_rng(seed)
    dept = np.arange(2600.0, 3450.0 + 0.01, 0.5)
    n = dept.size

    cycle = 4.5 * np.sin(2 * np.pi * (dept - 2600.0) / 28.0) + 2.5 * np.sin(
        2 * np.pi * (dept - 2600.0) / 11.0
    )

    # Stratigraphic unit weights
    w_chalk = 1.0 - _sigmoid(dept, 2820.0, 2.5)
    w_heather = _band(dept, 2820.0, 2985.0, edge=2.0)
    w_draupne = _band(dept, 2985.0, 3065.0, edge=1.5)
    w_hugin = _band(dept, 3065.0, 3360.0, edge=1.5)
    w_sleipner = _sigmoid(dept, 3360.0, 2.0)

    # Intra-reservoir heterogeneity & localized borehole features
    washout = _band(dept, 2918.0, 2926.0, edge=1.0)       # Heather shale washout (DRHO QC demo)
    baffle_1 = _band(dept, 3135.0, 3145.0, edge=1.0)      # thin intra-Hugin shale baffle
    baffle_2 = _band(dept, 3205.0, 3212.0, edge=1.0)      # thin intra-Hugin shale baffle
    carb_stringer = _band(dept, 3174.0, 3176.5, edge=0.5) # tight calcite-cemented streak
    coal_seam = _band(dept, 3394.0, 3396.5, edge=0.5)     # thin Sleipner coal seam

    # Oil-Water Contact (OWC) transition centered at 3260 m
    f_oil = 1.0 - _sigmoid(dept, 3260.0, 3.0)

    # 1. Gamma Ray (GAPI)
    gr_base = (
        w_chalk * (40.0 + 0.7 * cycle)
        + w_heather * (94.0 + 1.4 * cycle)
        + w_draupne * (158.0 + 14.0 * np.sin(2 * np.pi * (dept - 2985.0) / 24.0))
        + w_hugin * (26.0 + 0.6 * cycle + 54.0 * baffle_1 + 48.0 * baffle_2 - 5.0 * carb_stringer)
        + w_sleipner * (88.0 + 2.8 * cycle - 63.0 * coal_seam)
    )
    gr = np.clip(gr_base + _smooth_noise(rng, n, 7.0, 7) + rng.normal(0.0, 1.8, n), 12.0, 195.0)

    # 2. Deep Resistivity (OHMM)
    log_rt_hugin_sand = (
        np.log10(1.5)
        + f_oil * (np.log10(95.0) - np.log10(1.5))
        + 0.12 * np.sin(2 * np.pi * (dept - 3065.0) / 35.0)
    )
    log_rt_hugin = (
        (1.0 - baffle_1 - baffle_2 - carb_stringer) * log_rt_hugin_sand
        + baffle_1 * np.log10(2.4)
        + baffle_2 * np.log10(2.1)
        + carb_stringer * np.log10(48.0)
    )
    log_rt = (
        w_chalk * np.log10(5.5 + 0.3 * cycle)
        + w_heather * np.log10(1.9)
        + w_draupne * np.log10(7.2)
        + w_hugin * log_rt_hugin
        + w_sleipner * (np.log10(3.2) + coal_seam * (np.log10(28.0) - np.log10(3.2)))
    )
    rt = np.clip(
        10.0 ** (log_rt + _smooth_noise(rng, n, 0.08, 7) + rng.normal(0.0, 0.025, n)),
        0.3,
        1500.0,
    )

    # 3. Bulk Density (RHOB, G/CC)
    compaction = 0.00004 * (dept - 2600.0)
    rhob_hugin = (
        2.20 * f_oil
        + 2.29 * (1.0 - f_oil)
        + 0.27 * (baffle_1 + baffle_2)
        + 0.43 * carb_stringer
    )
    rhob_base = (
        w_chalk * 2.58
        + w_heather * (2.51 - 0.14 * washout)
        + w_draupne * 2.33
        + w_hugin * rhob_hugin
        + w_sleipner * (2.50 - 0.53 * coal_seam)
        + compaction
    )
    rhob = np.clip(
        rhob_base + _smooth_noise(rng, n, 0.020, 7) + rng.normal(0.0, 0.008, n),
        1.75,
        2.85,
    )

    # 4. Thermal Neutron Porosity (TNPH, V/V on Limestone 2.71 g/cc matrix scale)
    tnph_hugin = (
        0.165 * f_oil
        + 0.215 * (1.0 - f_oil)
        + 0.125 * (baffle_1 + baffle_2)
        - 0.155 * carb_stringer
    )
    tnph_base = (
        w_chalk * 0.085
        + w_heather * (0.330 + 0.045 * washout)
        + w_draupne * 0.390
        + w_hugin * tnph_hugin
        + w_sleipner * (0.290 + 0.155 * coal_seam)
    )
    tnph = np.clip(
        tnph_base + _smooth_noise(rng, n, 0.012, 7) + rng.normal(0.0, 0.004, n),
        -0.02,
        0.48,
    )

    # 5. Photoelectric Absorption Factor (PEF, B/E)
    # Quartz ~1.81, Shale ~3.3-3.6, Calcite/Chalk ~4.85-5.08, Coal <0.5
    pef_hugin = (
        1.85 * (1.0 - baffle_1 - baffle_2 - carb_stringer)
        + 3.40 * (baffle_1 + baffle_2)
        + 4.95 * carb_stringer
    )
    pef_base = (
        w_chalk * 4.85
        + w_heather * 3.50
        + w_draupne * 3.20
        + w_hugin * pef_hugin
        + w_sleipner * (3.30 - 2.90 * coal_seam)
    )
    pef = np.clip(
        pef_base + _smooth_noise(rng, n, 0.12, 7) + rng.normal(0.0, 0.05, n),
        0.20,
        6.50,
    )

    # 6. Bulk Density Correction (DRHO, G/CC)
    drho_base = (
        w_chalk * 0.005
        + w_heather * (0.015 + 0.150 * washout)
        + w_draupne * 0.022
        + w_hugin * (0.010 + 0.015 * (baffle_1 + baffle_2))
        + w_sleipner * 0.012
    )
    drho = np.clip(
        drho_base + _smooth_noise(rng, n, 0.008, 7) + rng.normal(0.0, 0.004, n),
        -0.18,
        0.24,
    )

    # Realistic null gaps (top of run, telemetry dropout, bottom sensor offset)
    gr[:6] = NULL
    rt[420:425] = NULL
    rhob[-5:] = NULL
    tnph[-5:] = NULL

    hdr = f"""~VERSION INFORMATION
 VERS.                  2.0 : CWLS LOG ASCII STANDARD - VERSION 2.0
 WRAP.                   NO : ONE LINE PER DEPTH STEP
~WELL INFORMATION
 STRT.M              {dept[0]:.4f} : START DEPTH
 STOP.M              {dept[-1]:.4f} : STOP DEPTH
 STEP.M                0.5000 : STEP
 NULL.               {NULL:.4f} : NULL VALUE
 COMP.        SYNTHETIC SAMPLE : COMPANY
 WELL.               {WELL} : WELL
 FLD.                 SYNTHETIC : FIELD
 SRVC.        SYNTHETIC LWD : SERVICE COMPANY
 CTRY.                  NORWAY : COUNTRY
 DATE.              2026-01-01 : LOG DATE
~CURVE INFORMATION
 DEPT.M                       : 1  MEASURED DEPTH
 GR  .GAPI                    : 2  GAMMA RAY
 RT  .OHMM                    : 3  DEEP RESISTIVITY
 RHOB.G/CC                    : 4  BULK DENSITY
 TNPH.V/V                     : 5  THERMAL NEUTRON POROSITY (LIMESTONE MATRIX)
 PEF .B/E                     : 6  PHOTOELECTRIC FACTOR
 DRHO.G/CC                    : 7  BULK DENSITY CORRECTION
~PARAMETER INFORMATION
 DFD .G/CC              1.32 : MUD DENSITY
 MATR.                  LIME : NEUTRON MATRIX
~OTHER
 Synthetic LWD data shaped like North Sea Volve logs for demonstration only.
~ASCII
"""
    rows = [
        f"{d:10.2f}{a:11.3f}{b:12.4f}{c:11.4f}{e:11.4f}{f:11.3f}{g:11.4f}"
        for d, a, b, c, e, f, g in zip(dept, gr, rt, rhob, tnph, pef, drho)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(hdr + "\n".join(rows) + "\n", encoding="utf-8")


def make_trajectory(path: Path, seed: int = 42) -> None:
    """Create a realistic WITSML v1.4.1.1 directional survey from 0 to 3450 m MD."""
    rng = np.random.default_rng(seed)
    md = np.arange(0.0, 3450.0 + 0.1, 30.0)

    incl = np.zeros_like(md)
    for idx, m in enumerate(md):
        if m <= 450.0:
            incl[idx] = 0.25 + 0.55 * (m / 450.0)
        elif m <= 1650.0:
            t = (m - 450.0) / (1650.0 - 450.0)
            s = t * t * (3.0 - 2.0 * t)
            incl[idx] = 0.8 + (59.5 - 0.8) * s
        elif m <= 2760.0:
            t = (m - 1650.0) / (2760.0 - 1650.0)
            incl[idx] = 59.5 + 1.0 * t + 0.35 * np.sin(2 * np.pi * t * 3.0)
        else:
            t = (m - 2760.0) / (3450.0 - 2760.0)
            s = t * t * (3.0 - 2.0 * t)
            incl[idx] = 60.5 - 12.0 * s

    incl[0] = 0.0
    incl[1:] = np.clip(incl[1:] + rng.normal(0.0, 0.12, md.size - 1), 0.1, 89.0)

    azi = np.interp(md, [0.0, 450.0, 1650.0, 2760.0, 3450.0], [132.0, 134.5, 156.0, 163.0, 166.5])
    azi = np.mod(azi + rng.normal(0.0, 0.25, md.size), 360.0)
    azi[0] = 132.0

    tvd = np.zeros_like(md)
    ns = np.zeros_like(md)
    ew = np.zeros_like(md)
    dls = np.zeros_like(md)

    for i in range(1, md.size):
        dl = md[i] - md[i - 1]
        i1, i2 = np.radians(incl[i - 1]), np.radians(incl[i])
        a1, a2 = np.radians(azi[i - 1]), np.radians(azi[i])
        cosb = np.cos(i2 - i1) - np.sin(i1) * np.sin(i2) * (1.0 - np.cos(a2 - a1))
        beta = np.arccos(np.clip(cosb, -1.0, 1.0))
        rf = 1.0 if beta < 1e-9 else (2.0 / beta) * np.tan(beta / 2.0)
        tvd[i] = tvd[i - 1] + 0.5 * dl * (np.cos(i1) + np.cos(i2)) * rf
        ns[i] = ns[i - 1] + 0.5 * dl * (np.sin(i1) * np.cos(a1) + np.sin(i2) * np.cos(a2)) * rf
        ew[i] = ew[i - 1] + 0.5 * dl * (np.sin(i1) * np.sin(a1) + np.sin(i2) * np.sin(a2)) * rf
        dls[i] = np.degrees(beta) * (30.0 / dl)

    stations = []
    for k in range(md.size):
        st_type = "tie in point" if k == 0 else "MWD"
        stations.append(
            f"""      <trajectoryStation uid="sta-{k:04d}">
        <typeTrajStation>{st_type}</typeTrajStation>
        <md uom="m">{md[k]:.2f}</md>
        <tvd uom="m">{tvd[k]:.2f}</tvd>
        <incl uom="dega">{incl[k]:.3f}</incl>
        <azi uom="dega">{azi[k]:.3f}</azi>
        <dispNs uom="m">{ns[k]:.2f}</dispNs>
        <dispEw uom="m">{ew[k]:.2f}</dispEw>
        <dls uom="dega/30m">{dls[k]:.3f}</dls>
      </trajectoryStation>"""
        )

    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<trajectorys xmlns="http://www.witsml.org/schemas/1series" version="1.4.1.1">
  <trajectory uidWell="W-15-9-F-SYN1" uidWellbore="WB-15-9-F-SYN1" uid="TRAJ-1">
    <nameWell>{WELL}</nameWell>
    <nameWellbore>{WELL}</nameWellbore>
    <name>Synthetic Directional Survey</name>
    <dTimTrajStart>2026-01-01T00:00:00.000Z</dTimTrajStart>
    <mdMn uom="m">{md[0]:.2f}</mdMn>
    <mdMx uom="m">{md[-1]:.2f}</mdMx>
    <serviceCompany>Synthetic</serviceCompany>
    <magDeclUsed uom="dega">0.0</magDeclUsed>
    <gridCorUsed uom="dega">0.0</gridCorUsed>
    <aziRef>true north</aziRef>
{chr(10).join(stations)}
  </trajectory>
</trajectorys>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(xml, encoding="utf-8")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    make_las(data_dir / "15_9-F-1B_LWD.las")
    make_trajectory(data_dir / "15_9-F-1B_trajectory.xml")
    print("Generated synthetic sample data in data/")
