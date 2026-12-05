"""Parse Volve-compatible LAS 2.0 logs and WITSML v1.4.1.1 directional surveys,
verify physical bounds, and generate all 5 publication-grade 300-DPI figures for Post 1.

Works out of the box on the bundled synthetic samples and supports real Equinor
Volve LAS / WITSML files by updating LAS_FILE and XML_FILE below.
"""
import sys

sys.dont_write_bytecode = True

import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent if _HERE.name == "src" else _HERE
DATA = ROOT / "data" if (ROOT / "data").exists() else _HERE
DIAG = ROOT / "diagrams"
LAS_FILE = DATA / "15_9-F-1B_LWD.las"
XML_FILE = DATA / "15_9-F-1B_trajectory.xml"
DPI = 300

sys.path.insert(0, str(Path(__file__).resolve().parent))

# =============================================================================
# LAYER 1: DATA INGESTION & CONCISE ARTICLE-READY CORE HELPERS
# =============================================================================

# Common Equinor Volve / LAS 2.0 mnemonic aliases -> canonical names
CURVE_ALIASES = {
    "DEPTH": "DEPT",
    "MD": "DEPT",
    "GR_ARC": "GR",
    "GRMA": "GR",
    "RDEP": "RT",
    "RD": "RT",
    "AT90": "RT",
    "A40H": "RT",
    "RHOZ": "RHOB",
    "DEN": "RHOB",
    "OBRH": "RHOB",
    "ROBB": "RHOB",
    "NPHI": "TNPH",
    "NEU": "TNPH",
    "TNPH_ARC": "TNPH",
    "NPOR": "TNPH",
    "PEFZ": "PEF",
    "PE": "PEF",
    "PEFA": "PEF",
    "HDRA": "DRHO",
    "DCOR": "DRHO",
    "ZCOR": "DRHO",
}

REQUIRED_LAS_CURVES = ("DEPT", "GR", "RT", "RHOB", "TNPH", "PEF", "DRHO")


def parse_las(path: Path) -> pd.DataFrame:
    """Parse a CWLS LAS 2.0 file (WRAP=NO or WRAP=YES) into a pandas DataFrame."""
    section = None
    wrap = False
    null_val = -999.25
    curves: list[str] = []
    tokens: list[float] = []
    rows: list[list[float]] = []

    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("~"):
            section = line[1:].strip().upper()[:1]
            continue

        if section == "V":
            if line.upper().startswith("WRAP"):
                val = line.split(".", 1)[1].split(":", 1)[0].strip().upper()
                wrap = val == "YES"
        elif section == "W":
            if line.upper().startswith("NULL"):
                val_str = line.split(".", 1)[1].split(":", 1)[0].strip().split()[0]
                null_val = float(val_str)
        elif section == "C":
            mnemonic = line.split(".", 1)[0].strip().upper()
            if mnemonic:
                curves.append(mnemonic)
        elif section == "A":
            vals = [float(x) for x in line.split()]
            if wrap:
                tokens.extend(vals)
            elif len(vals) == len(curves):
                rows.append(vals)

    if wrap and curves:
        n_cols = len(curves)
        n_rows = len(tokens) // n_cols
        rows = [tokens[i * n_cols : (i + 1) * n_cols] for i in range(n_rows)]

    df = pd.DataFrame(rows, columns=curves).replace(null_val, np.nan)

    rename_map: dict[str, str] = {}
    existing = set(df.columns)
    for col in df.columns:
        target = CURVE_ALIASES.get(col)
        if target and target not in existing and target not in rename_map.values():
            rename_map[col] = target
    if rename_map:
        df = df.rename(columns=rename_map)

    return df


def _read_witsml_angle(elem: ET.Element | None) -> float:
    """Read an angle element from WITSML XML and convert radians to degrees if needed."""
    if elem is None or not elem.text:
        return np.nan
    val = float(elem.text.strip())
    uom = (elem.get("uom") or "").strip().lower()
    if uom in {"rad", "radian", "radians"}:
        return float(np.degrees(val))
    return val


def _read_witsml_float(elem: ET.Element | None) -> float:
    if elem is None or not elem.text:
        return np.nan
    return float(elem.text.strip())


def _fill_minimum_curvature(df: pd.DataFrame) -> pd.DataFrame:
    """Compute TVD, DISP_NS, DISP_EW, and DLS via minimum curvature when missing."""
    if df.empty or not df[["TVD", "DISP_NS", "DISP_EW"]].isna().any().any():
        return df

    md = df["MD"].to_numpy(dtype=float)
    incl = np.radians(df["INCL"].to_numpy(dtype=float))
    azi = np.radians(df["AZI"].to_numpy(dtype=float))
    n = md.size

    tvd = np.zeros(n, dtype=float)
    ns = np.zeros(n, dtype=float)
    ew = np.zeros(n, dtype=float)
    dls = np.zeros(n, dtype=float)

    for i in range(1, n):
        dl = md[i] - md[i - 1]
        i1, i2 = incl[i - 1], incl[i]
        a1, a2 = azi[i - 1], azi[i]
        cosb = np.cos(i2 - i1) - np.sin(i1) * np.sin(i2) * (1.0 - np.cos(a2 - a1))
        beta = np.arccos(np.clip(cosb, -1.0, 1.0))
        rf = 1.0 if beta < 1e-9 else (2.0 / beta) * np.tan(beta / 2.0)
        tvd[i] = tvd[i - 1] + 0.5 * dl * (np.cos(i1) + np.cos(i2)) * rf
        ns[i] = ns[i - 1] + 0.5 * dl * (np.sin(i1) * np.cos(a1) + np.sin(i2) * np.cos(a2)) * rf
        ew[i] = ew[i - 1] + 0.5 * dl * (np.sin(i1) * np.sin(a1) + np.sin(i2) * np.sin(a2)) * rf
        dls[i] = np.degrees(beta) * (30.0 / dl) if dl > 0 else 0.0

    out = df.copy()
    for col, arr in (("TVD", tvd), ("DISP_NS", ns), ("DISP_EW", ew), ("DLS", dls)):
        if out[col].isna().all():
            out[col] = arr
    return out


def parse_witsml(path: Path) -> pd.DataFrame:
    """Parse WITSML v1.4.1.x (or v1.3.1.x) trajectory XML into a pandas DataFrame."""
    root = ET.parse(path).getroot()
    version = root.get("version", "")
    if version and not (version.startswith("1.4.1") or version.startswith("1.3.1")):
        raise ValueError(f"Unsupported WITSML version: {version}")

    ns_uri = root.tag.split("}")[0].strip("{") if "}" in root.tag else ""
    ns = {"w": ns_uri} if ns_uri else {}
    prefix = "w:" if ns_uri else ""

    records: list[dict[str, float]] = []
    for st in root.iterfind(f".//{prefix}trajectoryStation", ns):
        records.append(
            {
                "MD": _read_witsml_float(st.find(f"{prefix}md", ns)),
                "TVD": _read_witsml_float(st.find(f"{prefix}tvd", ns)),
                "INCL": _read_witsml_angle(st.find(f"{prefix}incl", ns)),
                "AZI": _read_witsml_angle(st.find(f"{prefix}azi", ns)),
                "DISP_NS": _read_witsml_float(st.find(f"{prefix}dispNs", ns)),
                "DISP_EW": _read_witsml_float(st.find(f"{prefix}dispEw", ns)),
                "DLS": _read_witsml_float(st.find(f"{prefix}dls", ns)),
            }
        )

    df = pd.DataFrame(records)
    if not df.empty and "MD" in df.columns:
        df = df.sort_values("MD").reset_index(drop=True)
        df = _fill_minimum_curvature(df)
    return df


def verify(las: pd.DataFrame, traj: pd.DataFrame) -> None:
    """Run integrity and physical-bounds assertions on parsed LAS and WITSML DataFrames."""
    for col in REQUIRED_LAS_CURVES:
        assert col in las.columns, f"Missing required LAS curve: {col}"
    assert not las.empty and len(las) > 100, "LAS file has insufficient rows"
    assert las["DEPT"].is_monotonic_increasing, "LAS DEPT must be monotonically increasing"
    assert not (las == -999.25).any().any(), "Unconverted -999.25 null sentinels remain"
    assert 0.0 < las["GR"].min() and las["GR"].max() < 400.0, "GR outside physical bounds"
    assert (las["RT"].dropna() > 0.0).all(), "RT must be strictly positive"
    assert 1.5 < las["RHOB"].min() and las["RHOB"].max() < 3.2, "RHOB outside physical bounds"
    assert -0.15 <= las["TNPH"].min() and las["TNPH"].max() <= 0.70, "TNPH outside physical bounds"
    assert 0.0 < las["PEF"].min() and las["PEF"].max() < 12.0, "PEF outside physical bounds"
    assert -0.5 <= las["DRHO"].min() and las["DRHO"].max() <= 0.5, "DRHO outside physical bounds"

    for col in ("MD", "TVD", "INCL", "AZI", "DISP_NS", "DISP_EW"):
        assert col in traj.columns, f"Missing required WITSML column: {col}"
    assert not traj.empty and len(traj) > 10, "Trajectory has insufficient stations"
    assert traj["MD"].is_monotonic_increasing, "WITSML MD must be monotonically increasing"
    assert traj["INCL"].between(0.0, 180.0).all(), "Inclination outside [0, 180] deg"
    assert traj["AZI"].between(0.0, 360.0).all(), "Azimuth outside [0, 360] deg"

    print(
        f"LAS OK: {len(las)} rows | MD {las['DEPT'].min():.1f}-{las['DEPT'].max():.1f} m | "
        f"NaN cells: {int(las.isna().sum().sum())}"
    )
    print(
        f"WITSML OK: {len(traj)} stations | MD {traj['MD'].min():.1f}-{traj['MD'].max():.1f} m | "
        f"Max Incl: {traj['INCL'].max():.2f} deg"
    )
    print(las[list(REQUIRED_LAS_CURVES)].describe().loc[["min", "mean", "max"]].round(2).to_string())


def compute_limestone_crossover(rhob: pd.Series, tnph: pd.Series) -> pd.Series:
    """Map Limestone TNPH (0.45..-0.15 v/v) onto RHOB (1.95..2.95 g/cc) scale."""
    del rhob  # kept in signature to document the paired RHOB track alignment
    return 1.95 + (0.45 - tnph) / 0.60 * (2.95 - 1.95)


def plot_lwd_core(las_path: Path) -> plt.Figure:
    """Article-ready 4-track LWD core plotter (<40 lines, <=78 chars/line)."""
    las = parse_las(las_path)
    d, gr, rt = las["DEPT"], las["GR"], las["RT"]
    rhob, tnph, pef, drho = las["RHOB"], las["TNPH"], las["PEF"], las["DRHO"]
    fig, axs = plt.subplots(1, 4, figsize=(12, 10), sharey=True)
    axs[0].plot(gr, d, color="#2e7d32")
    axs[0].set(xlim=(0, 200), xlabel="GR (GAPI)")
    axs[1].plot(rt, d, color="#c62828")
    axs[1].set(xscale="log", xlim=(0.2, 2000), xlabel="RT (ohm.m)")
    axs[2].plot(rhob, d, color="#b91c1c")
    axs[2].set(xlim=(1.95, 2.95), xlabel="RHOB (g/cc)")
    ax3n = axs[2].twiny()
    ax3n.plot(tnph, d, color="#0369a1", ls="--")
    ax3n.set(xlim=(0.45, -0.15), xlabel="TNPH (v/v)")
    tnph_eq = compute_limestone_crossover(rhob, tnph)
    ok = rhob.notna() & tnph.notna()
    axs[2].fill_betweenx(
        d, rhob, tnph_eq, where=ok & (rhob < tnph_eq), color="#fde047",
        alpha=0.55,
    )
    axs[2].fill_betweenx(
        d, rhob, tnph_eq, where=ok & (rhob >= tnph_eq), color="#bbf7d0",
        alpha=0.55,
    )
    axs[3].plot(pef, d, color="#6d28d9")
    axs[3].set(xlim=(0, 10), xlabel="PEF (b/e)")
    ax4d = axs[3].twiny()
    ax4d.plot(drho, d, color="#0f766e", ls="--")
    ax4d.set(xlim=(-0.25, 0.25), xlabel="DRHO (g/cc)")
    tops = [(2922, "Washout"), (2985, "Draupne"), (3065, "Top Hugin")]
    for md, lbl in tops:
        for ax in axs:
            ax.axhline(md, ls="--", lw=0.9, color="#475569")
        axs[0].text(5, md - 4, lbl, fontsize=8, fontweight="bold")
    axs[0].set(ylim=(d.max(), d.min()), ylabel="Measured Depth (m)")
    fig.tight_layout()
    return fig


def plot_trajectory_core(xml_path: Path) -> plt.Figure:
    """Article-ready WITSML 3D + vertical section plotter (<35 lines)."""
    t = parse_witsml(xml_path)
    md, tvd = t["MD"].to_numpy(), t["TVD"].to_numpy()
    ns, ew = t["DISP_NS"].to_numpy(), t["DISP_EW"].to_numpy()
    fig = plt.figure(figsize=(12, 6))
    ax3 = fig.add_subplot(1, 2, 1, projection="3d")
    pts = np.column_stack([ew, ns, tvd]).reshape(-1, 1, 3)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc = Line3DCollection(segs, cmap="viridis", lw=3)
    lc.set_array(0.5 * (md[:-1] + md[1:]))
    ax3.add_collection3d(lc)
    ax3.set(xlim=(-150, 900), ylim=(-2050, 150), zlim=(2600, 0))
    ax3.set(xlabel="EW (m)", ylabel="NS (m)", zlabel="TVD (m)")
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.plot(np.hypot(ns, ew), tvd, color="#1f4e79", lw=2.2)
    ax2.set(ylim=(2600, 0), xlabel="Step-Out (m)", ylabel="TVD (m)")
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# =============================================================================
# LAYER 2: FULL-FEATURED 300-DPI PUBLICATION FIGURES
# =============================================================================


def fig1() -> None:
    """Figure 1: Open-source drilling data ecosystem (Container + 4 Horizontal Swimlanes, 300 DPI)."""
    fig, ax = plt.subplots(figsize=(15.4, 8.4))
    ax.set_xlim(0, 15.4)
    ax.set_ylim(0, 8.8)
    ax.axis("off")

    fig.text(
        0.5,
        0.955,
        "Open-Source Drilling Data Ecosystem: From Public Repositories to Pandas",
        ha="center",
        va="top",
        fontsize=16.5,
        fontweight="bold",
        color="#1a2530",
    )
    fig.text(
        0.5,
        0.918,
        "Four public repositories feeding four parallel drilling data pipelines into Python DataFrames",
        ha="center",
        va="top",
        fontsize=11.5,
        color="#52606d",
    )

    # Column Headers
    headers = [
        (1.85, "1. Open Repositories", "#1e3a8a"),
        (6.05, "2. Drilling Data Types", "#166534"),
        (9.95, "3. File Formats", "#9a3412"),
        (13.55, "4. Pandas DataFrames", "#5b21b6"),
    ]
    for cx, title, col in headers:
        ax.text(cx, 7.62, title, ha="center", va="center", fontsize=13.2, fontweight="bold", color=col)

    # Stage 1: Unified Source Repository Container
    src_x, src_y, src_w, src_h = 0.35, 1.05, 3.00, 6.20
    ax.add_patch(
        FancyBboxPatch(
            (src_x, src_y),
            src_w,
            src_h,
            boxstyle="round,pad=0.04,rounding_size=0.18",
            fc="#eff6ff",
            ec="#1e3a8a",
            lw=1.8,
        )
    )

    repos = [
        ("Equinor Volve", "North Sea field archive"),
        ("OSDC", "Physics models & benchmarks"),
        ("Utah FORGE", "Geothermal field lab"),
        ("NLOG", "Dutch national portal"),
    ]
    ry_positions = [5.85, 4.45, 3.05, 1.65]
    rw, rh = 2.60, 1.10
    rx = src_x + 0.20
    for (name, sub), ry in zip(repos, ry_positions):
        ax.add_patch(
            FancyBboxPatch(
                (rx, ry),
                rw,
                rh,
                boxstyle="round,pad=0.02,rounding_size=0.12",
                fc="#1f4e79",
                ec="none",
                alpha=0.96,
            )
        )
        ax.text(rx + rw / 2, ry + rh * 0.64, name, ha="center", va="center", color="white", fontsize=12.0, fontweight="bold")
        ax.text(rx + rw / 2, ry + rh * 0.28, sub, ha="center", va="center", color="#e0e7ff", fontsize=9.3)

    ax.text(
        src_x + src_w / 2,
        src_y + 0.28,
        "Cloud Blobs · REST/WFS · Git",
        ha="center",
        va="center",
        fontsize=9.4,
        fontweight="bold",
        color="#1e3a8a",
    )

    # Stage 2-4: Four Clean Horizontal Swimlanes (zero crossing arrows)
    lanes = [
        ("Directional Surveys", "MD, Inclination, Azimuth", ".xml", "WITSML v1.4.1.1 · also .csv", "df_survey", "3D TVD, N/S, E/W"),
        ("EDR Sensor Logs", "Time-indexed rig sensors", ".csv", "Tabular time-series · also .xml", "df_edr", "Rig state & MSE"),
        ("MWD / LWD Logs", "Formation logs vs. depth", ".las", "CWLS LAS 2.0/3.0 · also .dlis", "df_lwd", "Petrophysical tracks"),
        ("Drilling Reports", "Daily DDR & completions", ".pdf", "DDR sheets & WITSML .xml", "df_reports", "NPT & progress"),
    ]

    lane_x, lane_w, lane_h = 4.35, 10.65, 1.28
    lane_ys = [5.80, 4.30, 2.80, 1.30]

    # Single bold stage transition arrow from Repository Pool -> Swimlanes Container
    ax.add_patch(
        FancyBboxPatch(
            (lane_x - 0.12, 1.05),
            lane_w + 0.24,
            6.20,
            boxstyle="round,pad=0.04,rounding_size=0.18",
            fc="#f8fafc",
            ec="#cbd5e1",
            lw=1.4,
            zorder=0,
        )
    )
    ax.add_patch(
        FancyArrowPatch(
            (src_x + src_w + 0.08, 4.15),
            (lane_x - 0.16, 4.15),
            arrowstyle="-|>",
            mutation_scale=24,
            lw=3.4,
            color="#334155",
            zorder=5,
        )
    )

    c2_x, c2_w = 4.55, 3.00
    c3_x, c3_w = 8.45, 3.00
    c4_x, c4_w = 12.35, 2.40
    card_h = 1.02

    for (t_title, t_sub, f_title, f_sub, p_title, p_sub), ly in zip(lanes, lane_ys):
        # Soft horizontal swimlane band
        ax.add_patch(
            FancyBboxPatch(
                (lane_x, ly),
                lane_w,
                lane_h,
                boxstyle="round,pad=0.01,rounding_size=0.12",
                fc="#ffffff",
                ec="#e2e8f0",
                lw=1.1,
                zorder=1,
            )
        )
        cy = ly + (lane_h - card_h) / 2
        ymid = ly + lane_h / 2

        # Col 2: Data Type
        ax.add_patch(
            FancyBboxPatch(
                (c2_x, cy),
                c2_w,
                card_h,
                boxstyle="round,pad=0.02,rounding_size=0.12",
                fc="#246a45",
                ec="none",
                zorder=2,
            )
        )
        ax.text(c2_x + c2_w / 2, cy + card_h * 0.65, t_title, ha="center", va="center", color="white", fontsize=11.6, fontweight="bold", zorder=3)
        ax.text(c2_x + c2_w / 2, cy + card_h * 0.27, t_sub, ha="center", va="center", color="#dcfce7", fontsize=9.1, zorder=3)

        # Col 3: File Format
        ax.add_patch(
            FancyBboxPatch(
                (c3_x, cy),
                c3_w,
                card_h,
                boxstyle="round,pad=0.02,rounding_size=0.12",
                fc="#b45f06",
                ec="none",
                zorder=2,
            )
        )
        ax.text(c3_x + c3_w / 2, cy + card_h * 0.65, f_title, ha="center", va="center", color="white", fontsize=12.4, fontweight="bold", zorder=3)
        ax.text(c3_x + c3_w / 2, cy + card_h * 0.27, f_sub, ha="center", va="center", color="#ffedd5", fontsize=9.0, zorder=3)

        # Col 4: Pandas DataFrame
        ax.add_patch(
            FancyBboxPatch(
                (c4_x, cy),
                c4_w,
                card_h,
                boxstyle="round,pad=0.02,rounding_size=0.12",
                fc="#5b2c83",
                ec="none",
                zorder=2,
            )
        )
        ax.text(c4_x + c4_w / 2, cy + card_h * 0.65, p_title, ha="center", va="center", color="white", fontsize=11.8, fontweight="bold", family="monospace", zorder=3)
        ax.text(c4_x + c4_w / 2, cy + card_h * 0.27, p_sub, ha="center", va="center", color="#f3e8ff", fontsize=9.0, zorder=3)

        # Straight horizontal arrows inside the swimlane
        ax.add_patch(
            FancyArrowPatch(
                (c2_x + c2_w + 0.04, ymid),
                (c3_x - 0.04, ymid),
                arrowstyle="-|>",
                mutation_scale=15,
                lw=2.2,
                color="#475569",
                zorder=4,
            )
        )
        ax.add_patch(
            FancyArrowPatch(
                (c3_x + c3_w + 0.04, ymid),
                (c4_x - 0.04, ymid),
                arrowstyle="-|>",
                mutation_scale=15,
                lw=2.2,
                color="#475569",
                zorder=4,
            )
        )

    ax.text(
        7.7,
        0.45,
        "Each open repository supplies one or more of these four data types, parsed cleanly along parallel Python pipelines.",
        ha="center",
        va="center",
        fontsize=10.6,
        style="italic",
        color="#475569",
    )

    fig.savefig(
        DIAG / "fig1_open_source_drilling_data_map.png",
        dpi=DPI,
        bbox_inches="tight",
        pad_inches=0.25,
        facecolor="white",
        metadata={"Software": None},
    )
    plt.close(fig)


def fig1b_repository_samples() -> None:
    """Figure 1b: 2x2 showcase of representative data signatures across all 4 repositories (300 DPI)."""
    rng = np.random.default_rng(7)
    fig, axs = plt.subplots(2, 2, figsize=(13.8, 9.6))
    fig.subplots_adjust(top=0.89, bottom=0.07, left=0.07, right=0.93, wspace=0.30, hspace=0.46)

    fig.suptitle(
        "Representative Data Signatures Across the Four Open Repositories (Synthetic Schematics)",
        y=0.96,
        fontsize=13.8,
        fontweight="bold",
        color="#1a2530",
    )

    # Panel A: Equinor Volve EDR Time-Series (15-min stand connection cycle)
    ax_a = axs[0, 0]
    t_min = np.linspace(0.0, 15.0, 300)
    hkla = np.interp(
        t_min,
        [0.0, 5.5, 6.2, 7.6, 8.2, 11.4, 12.0, 13.4, 14.0, 15.0],
        [118.0, 117.0, 136.0, 134.0, 24.0, 24.0, 134.0, 132.0, 116.0, 117.0],
    ) + rng.normal(0.0, 1.3, t_min.size)
    rpm = np.interp(
        t_min,
        [0.0, 5.5, 6.1, 13.3, 14.0, 15.0],
        [125.0, 125.0, 0.0, 0.0, 125.0, 125.0],
    ) + rng.normal(0.0, 1.0, t_min.size)
    rpm = np.clip(rpm, 0.0, 145.0)

    ax_a.axvspan(8.0, 11.6, color="#fef3c7", alpha=0.8, label="Slips / Connection")
    l1, = ax_a.plot(t_min, hkla, color="#1f4e79", lw=1.8, label="HKLA Hookload (kdaN)")
    ax_a.set_ylabel("Hookload (kdaN)", color="#1f4e79", fontweight="bold", fontsize=9.5)
    ax_a.set_xlabel("Elapsed Time (min)", fontsize=9.5)
    ax_a.set_ylim(0, 165)
    ax_a.grid(True, alpha=0.3)

    ax_a2 = ax_a.twinx()
    l2, = ax_a2.plot(t_min, rpm, color="#c2410c", lw=1.5, ls="--", label="RPMA Surface RPM")
    ax_a2.set_ylabel("Surface RPM", color="#c2410c", fontweight="bold", fontsize=9.5)
    ax_a2.set_ylim(-5, 165)
    ax_a.set_title("(A) Equinor Volve — Time-Indexed EDR Stand Connection", fontsize=10.8, fontweight="bold", pad=8)
    ax_a.text(9.8, 148, "In Slips\n(Connection)", ha="center", va="top", fontsize=8.3, color="#92400e", fontweight="bold")
    ax_a.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="lower left", fontsize=8.0, framealpha=0.92)

    # Panel B: OSDC High-Frequency Stick-Slip Benchmark (10 Hz)
    ax_b = axs[0, 1]
    t_sec = np.linspace(0.0, 24.0, 240)
    surf_rpm = 120.0 + rng.normal(0.0, 1.2, t_sec.size)
    bit_rpm = np.maximum(0.0, 120.0 + 135.0 * np.sin(2 * np.pi * t_sec / 4.2 - 0.5)) + rng.normal(0.0, 3.0, t_sec.size)
    bit_rpm = np.clip(bit_rpm, 0.0, 275.0)
    ax_b.plot(t_sec, bit_rpm, color="#b91c1c", lw=1.7, label="Downhole Bit RPM")
    ax_b.plot(t_sec, surf_rpm, color="#1d4ed8", lw=1.8, ls="--", label="Surface Top-Drive RPM")
    ax_b.fill_between(t_sec, 0, bit_rpm, where=bit_rpm < 15, color="#fecaca", alpha=0.6, label="Stick Phase (~0 rpm)")
    ax_b.set_title("(B) OSDC — High-Frequency Stick-Slip Benchmark (10 Hz)", fontsize=10.8, fontweight="bold", pad=8)
    ax_b.set_xlabel("Time (s)", fontsize=9.5)
    ax_b.set_ylabel("Rotational Speed (rpm)", fontweight="bold", fontsize=9.5)
    ax_b.set_ylim(-10, 295)
    ax_b.grid(True, alpha=0.3)
    ax_b.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    # Panel C: Utah FORGE Hard-Rock Granite Geothermal Drilling
    ax_c = axs[1, 0]
    md_f = np.linspace(2000.0, 2600.0, 180)
    rop = 7.2 - 0.004 * (md_f - 2000.0) + 1.2 * np.sin(2 * np.pi * md_f / 140.0) + rng.normal(0.0, 0.45, md_f.size)
    rop = np.clip(rop, 2.5, 13.0)
    mse = 340.0 + 0.35 * (md_f - 2000.0) - 35.0 * np.sin(2 * np.pi * md_f / 140.0) + rng.normal(0.0, 16.0, md_f.size)

    l3, = ax_c.plot(md_f, rop, color="#15803d", lw=1.7, label="ROP (m/hr)")
    ax_c.set_ylabel("Rate of Penetration (m/hr)", color="#15803d", fontweight="bold", fontsize=9.5)
    ax_c.set_xlabel("Measured Depth in Granite (m)", fontsize=9.5)
    ax_c.set_ylim(0, 15)
    ax_c.grid(True, alpha=0.3)

    ax_c2 = ax_c.twinx()
    l4, = ax_c2.plot(md_f, mse, color="#7c2d12", lw=1.6, label="MSE (MPa)")
    ax_c2.set_ylabel("Mechanical Specific Energy (MPa)", color="#7c2d12", fontweight="bold", fontsize=9.5)
    ax_c2.set_ylim(180, 680)
    ax_c.set_title("(C) Utah FORGE — Crystalline Granite ROP & MSE", fontsize=10.8, fontweight="bold", pad=8)
    ax_c.text(
        2020,
        13.2,
        "Granitoid basement (>180 °C BHST)",
        fontsize=8.3,
        fontweight="bold",
        color="#374151",
        bbox=dict(boxstyle="round,pad=0.2", fc="#f3f4f6", ec="#d1d5db"),
    )
    ax_c.legend([l3, l4], [l3.get_label(), l4.get_label()], loc="lower left", fontsize=8.0, framealpha=0.92)

    # Panel D: NLOG Dutch Subsurface Stratigraphy & Wireline Log
    ax_d = axs[1, 1]
    md_n = np.linspace(2700.0, 3100.0, 220)
    gr_n = np.where(md_n < 2810, 34.0, np.where(md_n < 2945, 12.0, 32.0))
    gr_n = np.where((md_n > 2910) & (md_n < 2945), 62.0, gr_n) + rng.normal(0.0, 3.0, md_n.size)
    dt_n = np.where(md_n < 2810, 74.0, np.where(md_n < 2945, 67.0, 81.0)) + rng.normal(0.0, 1.5, md_n.size)

    ax_d.axhspan(2700, 2810, color="#f3f4f6", alpha=0.7)
    ax_d.axhspan(2810, 2945, color="#e0e7ff", alpha=0.5)
    ax_d.axhspan(2945, 3100, color="#fef3c7", alpha=0.55)
    l5, = ax_d.plot(gr_n, md_n, color="#15803d", lw=1.6, label="GR (GAPI)")
    ax_d.set_xlim(0, 120)
    ax_d.set_ylim(3100, 2700)
    ax_d.set_xlabel("Gamma Ray (GAPI)", color="#15803d", fontweight="bold", fontsize=9.5)
    ax_d.set_ylabel("Measured Depth (m)", fontweight="bold", fontsize=9.5)
    ax_d.grid(True, alpha=0.3)

    ax_d2 = ax_d.twiny()
    l6, = ax_d2.plot(dt_n, md_n, color="#b45309", lw=1.5, ls="--", label="DT Sonic (us/ft)")
    ax_d2.set_xlim(110, 50)
    ax_d2.set_xlabel("Sonic DT (us/ft)", color="#b45309", fontweight="bold", fontsize=9.0, labelpad=6)

    for y_pos, txt in [(2755, "Chalk Group"), (2875, "Zechstein Salt"), (3025, "Rotliegend Gas Sand")]:
        ax_d.text(116, y_pos, txt, ha="right", va="center", fontsize=8.4, fontweight="bold", color="#1f2937")
    ax_d.set_title("(D) NLOG — Dutch Stratigraphy & Wireline Log (.las)", fontsize=10.8, fontweight="bold", pad=38)
    ax_d.legend([l5, l6], [l5.get_label(), l6.get_label()], loc="lower right", fontsize=8.0, framealpha=0.92)

    fig.savefig(
        DIAG / "fig1b_repository_samples.png",
        dpi=DPI,
        facecolor="white",
        metadata={"Software": None},
    )
    plt.close(fig)


def plot_quad_combo(las_source: str | Path | pd.DataFrame) -> plt.Figure:
    """Return a 4-track Quad-Combo LWD Figure from a LAS path or DataFrame."""
    las = parse_las(Path(las_source)) if isinstance(las_source, (str, Path)) else las_source
    fig, axs = plt.subplots(1, 4, figsize=(13.5, 12.5), sharey=True)
    fig.subplots_adjust(top=0.81, bottom=0.05, left=0.065, right=0.975, wspace=0.14)

    dept = las["DEPT"]

    # Track 1: Gamma Ray (0-200 GAPI)
    ax1 = axs[0]
    if "GR" in las.columns:
        gr = las["GR"]
        ax1.plot(gr, dept, color="#2e7d32", lw=0.95)
        ax1.axvline(60.0, color="#6b7280", ls=":", lw=0.8, alpha=0.75)
        ax1.fill_betweenx(dept, 0.0, gr, where=gr.notna(), color="#f6e8b1", alpha=0.55)
        ax1.fill_betweenx(dept, 60.0, gr, where=gr >= 60.0, color="#a7c4a0", alpha=0.55)
    ax1.set_xlim(0, 200)
    ax1.set_xlabel("Gamma Ray (GAPI)", color="#2e7d32", fontweight="bold", labelpad=8, fontsize=10)
    ax1.xaxis.set_label_position("top")
    ax1.xaxis.tick_top()
    ax1.tick_params(axis="x", colors="#2e7d32", labelsize=8.8)
    ax1.spines["top"].set_color("#2e7d32")
    ax1.spines["top"].set_linewidth(2.2)

    # Track 2: Deep Resistivity (0.2-2000 ohm.m log)
    ax2 = axs[1]
    ax2.set_xscale("log")
    ax2.set_xlim(0.2, 2000)
    if "RT" in las.columns:
        rt = las["RT"]
        ax2.plot(rt, dept, color="#c62828", lw=0.95)
        ax2.fill_betweenx(
            dept,
            15.0,
            rt,
            where=(rt >= 15.0) & (dept >= 3065.0) & (dept <= 3270.0),
            color="#f59e0b",
            alpha=0.28,
        )
    ax2.set_xlabel("Deep Resistivity (ohm.m)", color="#c62828", fontweight="bold", labelpad=8, fontsize=10)
    ax2.xaxis.set_label_position("top")
    ax2.xaxis.tick_top()
    ax2.tick_params(axis="x", colors="#c62828", labelsize=8.8)
    ax2.spines["top"].set_color("#c62828")
    ax2.spines["top"].set_linewidth(2.2)

    # Track 3: RHOB (1.95-2.95 g/cc) + TNPH (0.45 to -0.15 v/v, Limestone 2.71 g/cc matrix)
    ax3 = axs[2]
    if "RHOB" in las.columns:
        ax3.plot(las["RHOB"], dept, color="#b91c1c", lw=1.0, label="RHOB")
    ax3.set_xlim(1.95, 2.95)
    ax3.set_xlabel("RHOB (g/cc)", color="#b91c1c", fontweight="bold", labelpad=6, fontsize=9.8)
    ax3.xaxis.set_label_position("top")
    ax3.xaxis.tick_top()
    ax3.tick_params(axis="x", colors="#b91c1c", labelsize=8.6)
    ax3.spines["top"].set_color("#b91c1c")
    ax3.spines["top"].set_linewidth(2.0)

    ax3_n = ax3.twiny()
    if "TNPH" in las.columns:
        ax3_n.plot(las["TNPH"], dept, color="#0369a1", lw=1.0, ls="--", label="TNPH")
    ax3_n.set_xlim(0.45, -0.15)
    ax3_n.spines["top"].set_position(("outward", 38))
    ax3_n.spines["top"].set_color("#0369a1")
    ax3_n.spines["top"].set_linewidth(2.0)
    ax3_n.set_xlabel(
        "TNPH Limestone Scale (v/v)", color="#0369a1", fontweight="bold", labelpad=6, fontsize=9.8
    )
    ax3_n.tick_params(axis="x", colors="#0369a1", labelsize=8.6)

    # Map TNPH [0.45 -> -0.15] onto RHOB [1.95 -> 2.95] pixel space for crossover shading
    if {"RHOB", "TNPH"}.issubset(las.columns):
        rhob, tnph = las["RHOB"], las["TNPH"]
        tnph_on_rhob = compute_limestone_crossover(rhob, tnph)
        valid_nd = rhob.notna() & tnph.notna()
        ax3.fill_betweenx(
            dept,
            rhob,
            tnph_on_rhob,
            where=valid_nd & (rhob < tnph_on_rhob),
            color="#fde047",
            alpha=0.55,
        )
        ax3.fill_betweenx(
            dept,
            rhob,
            tnph_on_rhob,
            where=valid_nd & (rhob >= tnph_on_rhob),
            color="#bbf7d0",
            alpha=0.55,
        )

    # Track 4: PEF (0-10 b/e) + DRHO (-0.25 to +0.25 g/cc)
    ax4 = axs[3]
    if "PEF" in las.columns:
        ax4.plot(las["PEF"], dept, color="#6d28d9", lw=1.0, label="PEF")
    ax4.set_xlim(0.0, 10.0)
    ax4.set_xlabel("PEF (b/e)", color="#6d28d9", fontweight="bold", labelpad=6, fontsize=9.8)
    ax4.xaxis.set_label_position("top")
    ax4.xaxis.tick_top()
    ax4.tick_params(axis="x", colors="#6d28d9", labelsize=8.6)
    ax4.spines["top"].set_color("#6d28d9")
    ax4.spines["top"].set_linewidth(2.0)

    ax4_d = ax4.twiny()
    if "DRHO" in las.columns:
        ax4_d.plot(las["DRHO"], dept, color="#0f766e", lw=0.95, ls="--", label="DRHO", zorder=2)
    ax4_d.axvline(0.10, color="#0f766e", ls=":", lw=0.85, alpha=0.7, zorder=1)
    ax4_d.axvline(-0.10, color="#0f766e", ls=":", lw=0.85, alpha=0.7, zorder=1)
    ax4_d.set_xlim(-0.25, 0.25)
    ax4_d.spines["top"].set_position(("outward", 38))
    ax4_d.spines["top"].set_color("#0f766e")
    ax4_d.spines["top"].set_linewidth(2.0)
    ax4_d.set_xlabel("DRHO Density Corr. (g/cc)", color="#0f766e", fontweight="bold", labelpad=6, fontsize=9.8)
    ax4_d.tick_params(axis="x", colors="#0f766e", labelsize=8.6)
    ax4.set_zorder(ax4_d.get_zorder() + 1)
    ax4.patch.set_visible(False)

    # Shared grids and geological markers
    markers = [
        (2922.0, "Washout QC Flag (2922 m)", "#0f766e"),
        (2985.0, "Draupne Hot Shale (2985 m)", "#6b21a8"),
        (3065.0, "Top Hugin Reservoir (3065 m)", "#1f4e79"),
        (3175.0, "Calcite Stringer (3175 m)", "#7c2d12"),
        (3260.0, "OWC (3260 m)", "#b45309"),
        (3395.0, "Coal Seam (3395 m)", "#334155"),
    ]
    d_min, d_max = float(dept.min()), float(dept.max())
    for idx, ax in enumerate(axs):
        ax.grid(True, which="major", alpha=0.35, lw=0.7)
        ax.grid(True, which="minor", alpha=0.15, lw=0.5)
        for m_depth, m_label, m_col in markers:
            if d_min <= m_depth <= d_max:
                ax.axhline(m_depth, color=m_col, ls="--", lw=1.0, alpha=0.75)
                if idx == 3:
                    ax.text(
                        9.82,
                        m_depth - 4.0,
                        m_label,
                        ha="right",
                        va="bottom",
                        fontsize=7.9,
                        fontweight="bold",
                        color=m_col,
                        zorder=10,
                        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=m_col, lw=0.7, alpha=0.96),
                    )

    axs[0].set_ylim(d_max, d_min)
    axs[0].set_ylabel("Measured Depth (m)", fontweight="bold", fontsize=11)

    fig.suptitle(
        "LWD 4-Track Quad-Combo — Synthetic Well 15/9-F-SYN1 (Volve-Schema Twin)",
        y=0.965,
        fontsize=14.0,
        fontweight="bold",
        color="#1a2530",
    )
    fig.text(
        0.5,
        0.935,
        "Yellow Track-3 fill: Neutron-Density crossover (sandstone/hydrocarbon) | Green fill: Shale separation | Dashed Track-4 thresholds: DRHO ±0.10 g/cc",
        ha="center",
        va="top",
        fontsize=9.3,
        color="#4b5563",
    )
    return fig


def fig2(las: pd.DataFrame) -> None:
    """Figure 2: 4-Track Quad-Combo LWD display saved at 300 DPI."""
    fig = plot_quad_combo(las)
    fig.savefig(
        DIAG / "fig2_lwd_log_display.png",
        dpi=DPI,
        facecolor="white",
        metadata={"Software": None},
    )
    plt.close(fig)


def plot_survey_1d(xml_source: str | Path | pd.DataFrame) -> plt.Figure:
    """Return a 1D directional survey profile Figure (Inclination & Azimuth vs. MD)."""
    traj = parse_witsml(Path(xml_source)) if isinstance(xml_source, (str, Path)) else xml_source
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10.5, 7.2), sharex=True)
    fig.subplots_adjust(top=0.88, bottom=0.10, left=0.09, right=0.97, hspace=0.16)

    md = traj["MD"]
    incl = traj["INCL"]
    azi = traj["AZI"]
    md_max = float(md.max())

    sections = [
        (0, 450, "Vertical", "#eef2f6"),
        (450, 1650, "Kick-Off & Build", "#e8f0f8"),
        (1650, 2760, "Tangent Hold", "#edf6ef"),
        (2760, 3450, "Reservoir Drop", "#fdf3e7"),
    ]
    if md_max <= 3500.0:
        for s0, s1, label, bg in sections:
            a1.axvspan(s0, s1, color=bg, alpha=0.75, zorder=0)
            a2.axvspan(s0, s1, color=bg, alpha=0.75, zorder=0)
            a1.text(
                0.5 * (s0 + s1),
                69.0,
                label,
                ha="center",
                va="top",
                fontsize=9.2,
                fontweight="bold",
                color="#334155",
            )

    a1.plot(md, incl, color="#1f4e79", lw=2.2, zorder=3)
    a1.scatter(md[::3], incl[::3], color="#1f4e79", s=20, zorder=4)
    a1.set_ylim(-2, max(74.0, float(incl.max()) + 6.0))
    a1.set_ylabel("Inclination (deg)", fontweight="bold", fontsize=10.5, color="#1f4e79")
    a1.grid(True, alpha=0.35)

    low_inc = incl < 1.0
    if low_inc.any():
        idx_cut = int(np.argmax(~low_inc))
        a2.plot(
            md.iloc[: idx_cut + 1],
            azi.iloc[: idx_cut + 1],
            color="#b45f06",
            lw=1.8,
            ls="--",
            label="Azimuth (INCL < 1 deg)",
            zorder=3,
        )
        a2.plot(
            md.iloc[idx_cut:],
            azi.iloc[idx_cut:],
            color="#b45f06",
            lw=2.2,
            label="Azimuth (MWD)",
            zorder=3,
        )
        a2.scatter(md.iloc[idx_cut::3], azi.iloc[idx_cut::3], color="#b45f06", s=20, zorder=4)
        a2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=9)
    else:
        a2.plot(md, azi, color="#b45f06", lw=2.2, zorder=3)

    if 120.0 <= float(azi.min()) and float(azi.max()) <= 178.0:
        a2.set_ylim(120, 178)
    a2.set_xlim(0, 3450 if md_max <= 3450.0 else md_max)
    a2.set_ylabel("Azimuth (deg)", fontweight="bold", fontsize=10.5, color="#b45f06")
    a2.set_xlabel("Measured Depth (m)", fontweight="bold", fontsize=10.5)
    a2.grid(True, alpha=0.35)

    fig.suptitle(
        "Directional Trajectory from WITSML v1.4.1.1 — Synthetic Well 15/9-F-SYN1 (Volve-Schema Twin)",
        y=0.96,
        fontsize=13.2,
        fontweight="bold",
        color="#1a2530",
    )
    return fig


def fig3(traj: pd.DataFrame) -> None:
    """Figure 3: Directional survey profile (Inclination & Azimuth vs. MD) at 300 DPI."""
    fig = plot_survey_1d(traj)
    fig.savefig(
        DIAG / "fig3_trajectory_preview.png",
        dpi=DPI,
        facecolor="white",
        metadata={"Software": None},
    )
    plt.close(fig)


def plot_wellpath_3d_2d(xml_source: str | Path | pd.DataFrame) -> plt.Figure:
    """Return a combined 3D Wellpath + 2D Vertical Section & 2D Plan View Figure."""
    traj = parse_witsml(Path(xml_source)) if isinstance(xml_source, (str, Path)) else xml_source
    fig = plt.figure(figsize=(14.4, 8.2))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.35, 1.0], wspace=0.22, hspace=0.32)
    fig.subplots_adjust(top=0.88, bottom=0.08, left=0.04, right=0.96)

    md = traj["MD"].to_numpy()
    tvd = traj["TVD"].to_numpy()
    ns = traj["DISP_NS"].to_numpy()
    ew = traj["DISP_EW"].to_numpy()
    horiz = np.hypot(ns, ew)

    # Helper to interpolate TVD / NS / EW at key formation MDs
    def at_md(m_val: float) -> tuple[float, float, float, float]:
        return (
            float(np.interp(m_val, md, ew)),
            float(np.interp(m_val, md, ns)),
            float(np.interp(m_val, md, tvd)),
            float(np.interp(m_val, md, horiz)),
        )

    # Left Panel: 3D Wellpath
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    pts = np.column_stack([ew, ns, tvd]).reshape(-1, 1, 3)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc = Line3DCollection(segs, cmap="viridis", norm=plt.Normalize(md.min(), md.max()), linewidth=3.2)
    lc.set_array(0.5 * (md[:-1] + md[1:]))
    ax3d.add_collection3d(lc)

    default_box = (
        ew.min() >= -150.0
        and ew.max() <= 900.0
        and ns.min() >= -2050.0
        and ns.max() <= 150.0
        and tvd.max() <= 2600.0
    )
    # Shadow projection on bottom TVD floor
    z_floor = 2600.0 if default_box else float(tvd.max()) * 1.08
    ax3d.plot(ew, ns, np.full_like(tvd, z_floor), color="#9ca3af", lw=1.2, ls="--", alpha=0.8)
    ax3d.plot([ew[-1], ew[-1]], [ns[-1], ns[-1]], [tvd[-1], z_floor], color="#9ca3af", lw=0.9, ls=":")

    if default_box:
        key_pts = [
            (0.0, "Surface (0 m)", "#111827", (70, 60, -20)),
            (450.0, "KOP (450 m)", "#1f4e79", (80, 60, 40)),
            (3065.0, "Top Hugin (3065 m)", "#b45309", (-340, 220, -140)),
            (3450.0, "TD (3450 m)", "#991b1b", (-280, -40, 140)),
        ]
        for m_k, lbl, col_k, (dx, dy, dz) in key_pts:
            xk, yk, zk, _ = at_md(m_k)
            ax3d.scatter([xk], [yk], [zk], color=col_k, s=42, zorder=6)
            ax3d.text(
                xk + dx,
                yk + dy,
                zk + dz,
                lbl,
                fontsize=8.3,
                fontweight="bold",
                color=col_k,
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=col_k, lw=0.6, alpha=0.88),
            )
        ax3d.set_xlim(-150, 900)
        ax3d.set_ylim(-2050, 150)
    ax3d.set_zlim(z_floor, 0)
    ax3d.set_xlabel("East-West (m)", fontweight="bold", labelpad=8, fontsize=9.5)
    ax3d.set_ylabel("North-South (m)", fontweight="bold", labelpad=10, fontsize=9.5)
    ax3d.set_zlabel("TVD (m)", fontweight="bold", labelpad=8, fontsize=9.5)
    ax3d.view_init(elev=22, azim=-52)
    ax3d.set_title("3D Subsurface Wellbore Path (Color = MD)", fontsize=11.5, fontweight="bold", pad=10)
    cb = fig.colorbar(lc, ax=ax3d, shrink=0.58, pad=0.10, aspect=22)
    cb.set_label("Measured Depth (m)", fontsize=9.0, fontweight="bold")

    # Top-Right Panel: 2D Vertical Section (TVD vs. Horizontal Departure)
    ax_vs = fig.add_subplot(gs[0, 1])
    if default_box and md.max() >= 3360.0:
        _, _, tvd_draupne, _ = at_md(2985.0)
        _, _, tvd_hugin, _ = at_md(3065.0)
        _, _, tvd_owc, _ = at_md(3260.0)
        _, _, tvd_sleip, _ = at_md(3360.0)

        ax_vs.axhspan(tvd_draupne, tvd_hugin, color="#ede9fe", alpha=0.85, label="Draupne Seal")
        ax_vs.axhspan(tvd_hugin, tvd_owc, color="#fef3c7", alpha=0.85, label="Hugin Oil Leg")
        ax_vs.axhspan(tvd_owc, tvd_sleip, color="#dbeafe", alpha=0.75, label="Hugin Water Leg")
    ax_vs.plot(horiz, tvd, color="#1f4e79", lw=2.3)
    if default_box:
        for m_k, col_k in [(0.0, "#111827"), (450.0, "#1f4e79"), (3065.0, "#b45309"), (3450.0, "#991b1b")]:
            _, _, zk, hk = at_md(m_k)
            ax_vs.scatter([hk], [zk], color=col_k, s=30, zorder=5)
        ax_vs.set_ylim(2580, -60)
        ax_vs.set_xlim(-60, 2150)
        ax_vs.legend(loc="lower left", fontsize=8.0, framealpha=0.92)
    else:
        ax_vs.set_ylim(z_floor, -60)
    ax_vs.set_xlabel("Horizontal Departure (m)", fontweight="bold", fontsize=9.5)
    ax_vs.set_ylabel("TVD (m)", fontweight="bold", fontsize=9.5)
    ax_vs.set_title("2D Vertical Section (TVD vs. Step-Out)", fontsize=11.0, fontweight="bold", pad=8)
    ax_vs.grid(True, alpha=0.35)

    # Bottom-Right Panel: 2D Plan View (East-West vs. North-South)
    ax_plan = fig.add_subplot(gs[1, 1])
    ax_plan.plot(ew, ns, color="#b45f06", lw=2.3, label="Wellpath")
    # Highlight reservoir interval (3065-3360 m MD)
    res_mask = (md >= 3060) & (md <= 3360)
    if default_box and res_mask.any():
        ax_plan.plot(ew[res_mask], ns[res_mask], color="#15803d", lw=4.0, alpha=0.75, label="Hugin Reservoir Interval")
    ax_plan.scatter([0.0], [0.0], marker="*", s=110, color="#111827", zorder=6, label="Surface (0, 0)")
    ax_plan.scatter([ew[-1]], [ns[-1]], color="#991b1b", s=40, zorder=6, label=f"TD ({ew[-1]:.0f}E, {ns[-1]:.0f}N)")
    ax_plan.axhline(0.0, color="#9ca3af", lw=0.7, ls=":")
    ax_plan.axvline(0.0, color="#9ca3af", lw=0.7, ls=":")
    ax_plan.set_aspect("equal", adjustable="box")
    if default_box:
        ax_plan.set_xlim(-650, 1450)
        ax_plan.set_ylim(-2150, 180)
    ax_plan.set_xlabel("East-West Displacement (m)", fontweight="bold", fontsize=9.5)
    ax_plan.set_ylabel("North-South Displacement (m)", fontweight="bold", fontsize=9.5)
    ax_plan.set_title("2D Plan / Map View (SSE Step-Out)", fontsize=11.0, fontweight="bold", pad=8)
    ax_plan.grid(True, alpha=0.35)
    ax_plan.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    fig.suptitle(
        "Synthetic Well 15/9-F-SYN1 Spatial Trajectory: 3D Wellpath, 2D Vertical Section & Plan View",
        y=0.96,
        fontsize=13.8,
        fontweight="bold",
        color="#1a2530",
    )
    return fig


def fig4_well_trajectory_3d_2d(traj: pd.DataFrame) -> None:
    """Figure 4: Combined 3D Subsurface Wellpath + 2D Vertical Section & 2D Plan View (300 DPI)."""
    fig = plot_wellpath_3d_2d(traj)
    fig.savefig(
        DIAG / "fig4_well_trajectory_3d_2d.png",
        dpi=DPI,
        facecolor="white",
        metadata={"Software": None},
    )
    plt.close(fig)


def main() -> None:
    matplotlib.use("Agg", force=True)
    DATA.mkdir(exist_ok=True)
    DIAG.mkdir(exist_ok=True)

    # Ensure synthetic sample files exist and contain the full 7-curve quad-combo set
    needs_regen = not (LAS_FILE.exists() and XML_FILE.exists())
    if not needs_regen:
        existing_las = parse_las(LAS_FILE)
        if not set(REQUIRED_LAS_CURVES).issubset(existing_las.columns):
            needs_regen = True

    if needs_regen:
        import make_sample_data

        make_sample_data.make_las(LAS_FILE)
        make_sample_data.make_trajectory(XML_FILE)

    las = parse_las(LAS_FILE)
    traj = parse_witsml(XML_FILE)
    verify(las, traj)

    fig1()
    fig1b_repository_samples()
    fig2(las)
    fig3(traj)
    fig4_well_trajectory_3d_2d(traj)

    for png in sorted(DIAG.glob("*.png")):
        print("Wrote", png.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
