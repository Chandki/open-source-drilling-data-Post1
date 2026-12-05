# Where to Find Free, Real-World Oil & Gas Drilling Data

*Post 1 of the series: Open-Source Drilling Data with Python*

Modern drilling rigs generate gigabytes of surface and downhole telemetry on every well—hookload, standpipe pressure, rotary torque, rate of penetration, directional surveys, and formation evaluation logs. Yet for most engineers, researchers, and data scientists outside an operating company, accessing real drilling datasets feels nearly impossible. Proprietary agreements and operator firewalls lock most field data out of public view.

Over the past several years, public data releases and open-science portals have changed that. Today, anyone with Python and an internet connection can **connect programmatically to cloud object stores, REST/WFS metadata APIs, and public Git repositories** to pull real WITSML directional surveys, LAS well logs, time-indexed rig sensor streams, and daily drilling reports straight into `pandas`.

> **Reproducibility Note (Synthetic Twin vs. Real Field Files):** To let every script in this post run immediately offline without cloud credentials or multi-gigabyte downloads, the [companion GitHub repository](https://github.com/Chandki/open-source-drilling-data-Post1) ships with a synthetic Volve-schema twin well (**`15/9-F-SYN1`**, stored in [`data/15_9-F-1B_LWD.las`](https://github.com/Chandki/open-source-drilling-data-Post1/blob/main/data/15_9-F-1B_LWD.las) and [`data/15_9-F-1B_trajectory.xml`](https://github.com/Chandki/open-source-drilling-data-Post1/blob/main/data/15_9-F-1B_trajectory.xml)—explicitly named `SYN1` so it is never confused with Equinor's real `15/9-F-1B` water injector). Swap the file paths to real Equinor Volve exports and the exact same parsers and plotters run unchanged.

In this first post of the series, we will:
1. Map the four major open drilling data repositories (with direct links) and show **working Python commands to connect and download** from each.
2. Clarify **how the four core drilling data types are indexed** (station, time, depth, and daily event) and inspect a real **Daily Drilling Report (DDR)** structure.
3. Parse LAS 2.0 and WITSML v1.4.1.1 files into `pandas` (plus when to graduate to `lasio`, `dlisio`, and `welleng`).
4. Walk through a **4-track quad-combo LWD log (`GR`, `RT`, `RHOB`, `TNPH`, `PEF`, `DRHO`)** and **1D, 2D, and 3D wellbore trajectory plots** using clean, Medium-friendly core Python snippets.

The architecture below summarizes how all four open repositories feed into four parallel Python DataFrame pipelines:

![Open-Source Drilling Data Ecosystem](../diagrams/fig1_open_source_drilling_data_map.png)

With the end-to-end data flow mapped out, let's look at where each dataset lives and how to access it programmatically.

---

## 1. The Four Open Repositories (Direct Links & Python Access)

If you are building drilling analytics pipelines, training machine learning models, or learning petrophysics and directional engineering, start with these four public archives:

- **[Equinor Volve Data Portal](https://data.equinor.com)** — Complete decommissioned Norwegian North Sea field (~40,000+ files): time-indexed **EDR** rig telemetry, MWD/LWD `.las`/`.dlis` logs, WITSML `.xml` surveys and daily drilling reports, plus seismic and production data. *Python access:* `azure-storage-blob` (`ContainerClient`) using a free Data Village SAS URL.
- **[Open Source Drilling Community (OSDC)](https://opensourcedrilling.org)** ([GitHub Organization](https://github.com/Open-Source-Drilling-Community)) — Originated with the SPE Drilling Systems Automation Technical Section (DSATS); hosts MIT-licensed drilling physics models (torsional stick-slip, bit-rock mechanics, fluid rheology), `.NET` microservices, OpenAPI JSON schemas, and validation benchmarks (`1–100 Hz`). *Python/Git access:* `git clone` for physics models and JSON schemas.
- **[Utah FORGE (OpenEI GDR)](https://gdr.openei.org/submissions/1283)** — US Department of Energy geothermal field laboratory in Milford, Utah drilling deep deviated wells (`58-32`, `16A(78)-32`, `16B(78)-32`) into crystalline granite (`>180–228 °C`): 1 Hz & 10 s Pason EDR `.csv` logs, `.las` mud/geophysical logs, stimulation data, and fiber DAS/DTS. *Python access:* `requests` (OpenEI GDR CKAN API) and anonymous `boto3` S3 (`gdr-data-lake`).
- **[NLOG — Dutch Oil & Gas Portal](https://www.nlog.nl)** — Managed by TNO (Geological Survey of the Netherlands), releasing North Sea and onshore well headers, stratigraphic tops, deviation surveys, wireline `.las`/`.dlis` logs, and end-of-well `.pdf` reports once the 5-year confidentiality period expires. *Python access:* Zero-auth OGC WFS queries straight into `pandas` + direct `.las`/`.pdf` downloads.

> **Bonus Regional Open Archives:** Once you master these four, expand your test suite with **[NOPIMS](https://nopims.industry.gov.au/)** (Australia's massive free offshore well-log and DDR archive), **[Sodir FactPages](https://factpages.sodir.no/)** (Norwegian Continental Shelf well metadata), the **[UK National Data Repository (NDR)](https://ndr.nstauthority.co.uk/)**, and the **[BSEE Data Center](https://www.data.bsee.gov/)** (US Gulf of Mexico). Always check each portal's license before commercial redistribution.

### Working Python Snippets to Connect Directly

You do not need to click through thousands of web folders manually—each repository exposes programmatic access.

**1. Equinor Volve (Azure Blob Storage + SAS URL):** After registering on Equinor's portal for a free Data Village SAS URL, pass it to `ContainerClient.from_container_url()` to stream individual well logs cleanly:

```python
# pip install azure-storage-blob
from azure.storage.blob import ContainerClient

SAS_URL = "https://<acct>.blob.core.windows.net/<ctr>?<sas-token>"
container = ContainerClient.from_container_url(SAS_URL)

blob_path = "Well_logs/15_9-F-1B/LWD_log.las"
with open("volve_lwd.las", "wb") as f:
    f.write(container.download_blob(blob_path).readall())
```

**2. OSDC (GitHub Physics Models & Schemas):** Because OSDC publishes C#/.NET Core microservices (`WellBoreArchitecture`, `YPLCalibrationFromRheometer`), OpenAPI JSON schemas, and MATLAB dynamics simulators (`Aarsnes-and-Shor-Torsional-Model`) rather than raw field CSV dumps, clone the repository directly:

```bash
git clone https://github.com/Open-Source-Drilling-Community/WellBore.git
```

**3. Utah FORGE (OpenEI GDR REST API + Anonymous AWS S3):** Search submissions via the OpenEI CKAN API or browse and download raw files anonymously from AWS S3 (`gdr-data-lake`) without an AWS account:

```python
# pip install requests boto3
import boto3, requests
from botocore import UNSIGNED
from botocore.config import Config

resp = requests.get(
    "https://gdr.openei.org/api/3/action/package_search",
    params={"q": "Utah FORGE 16A(78)-32 drilling", "rows": 5},
).json()
for pkg in resp["result"]["results"]:
    print(pkg["title"], len(pkg["resources"]), "files")

s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))
objs = s3.list_objects_v2(
    Bucket="gdr-data-lake", Prefix="FORGE/", MaxKeys=10
)
```

**4. NLOG (Zero-Auth TNO GeoServer WFS to Pandas):** Query Dutch borehole metadata directly into a `DataFrame` in a few lines of standard `pandas`:

```python
import pandas as pd

wfs_csv = (
    "https://www.gdngeoservices.nl/geoserver/nlog/ows"
    "?service=WFS&version=1.1.0&request=GetFeature"
    "&typeName=nlog:gdw_ng_wll_all_utm"
    "&maxFeatures=10&outputFormat=csv"
)
nlog_wells = pd.read_csv(wfs_csv)
print(nlog_wells.head())
```

Now that you can connect to all four portals, let's look at what the data inside each repository actually looks like in practice.

---

### What Does the Data Inside Each Repository Look Like?

To make the differences concrete before downloading multi-gigabyte archives, the four panels below show **synthetic schematic signatures** modeled after the typical channels inside **Equinor Volve**, **OSDC**, **Utah FORGE**, and **NLOG**:

![Representative Data Signatures Across All Four Repositories](../diagrams/fig1b_repository_samples.png)

- **(A) Equinor Volve — What EDR Data Actually Is:** **EDR** stands for **Electronic Drilling Recorder**. Unlike depth-indexed LWD formation logs, Volve EDR files are **time-indexed surface rig sensor streams** sampled every 1–5 seconds across *all* rig operations—drilling, reaming, circulating, tripping, and connections. Common Volve mnemonics include `DMEA` (hole depth), `DBTM` (bit depth), `HKLA` (hookload), `SWOB` (surface weight on bit), `RPMA` (surface RPM), `TQA` (surface torque), `SPPA` (standpipe pressure), `MFIA` (mud flow in), and `ROPA` (rate of penetration). Panel A shows a 15-minute stand connection: drilling at `~118 kdaN` hookload and `125 rpm`, picking up off bottom, setting slips (`HKLA` drops to `~24 kdaN` block weight, `RPM = 0`), and resuming drilling.
- **(B) OSDC — Dysfunction Validation Signatures:** OSDC benchmarks focus on high-frequency (`1–100 Hz`) drillstring mechanics—such as torsional **stick-slip**, where surface top-drive RPM holds steady at `120 rpm` while downhole bit RPM stalls to `0 rpm` ("stick") and snaps past `250 rpm` ("slip").
- **(C) Utah FORGE — Hard-Rock Geothermal Drilling:** Drilling crystalline granitoid above `180–228 °C` yields low ROP (`~4–9 m/hr`) and high Mechanical Specific Energy (`MSE ~ 300–550 MPa`) tracked alongside 1 Hz Pason surface telemetry and mud-out temperature.
- **(D) NLOG — Dutch Subsurface Wireline Logs:** Once confidentiality expires, NLOG `.las` logs capture classic Southern North Sea and onshore sequences—such as Cretaceous **Chalk**, **Zechstein** evaporites (ultra-low Gamma Ray `~12 GAPI` halite with constant `~67 us/ft` sonic transit time), and **Rotliegend** gas sandstone.

Seeing those four distinct signatures explains why format choice matters—each dataset lives on a different engineering axis.

---

## 2. Why Four Formats? How Drilling Data Is Indexed (and a Real DDR Example)

When engineers combine open drilling files in Python, the biggest challenge is not file syntax—it is that **each of the four drilling data types lives on a completely different indexing axis**:

1. **Directional Surveys (`.xml` WITSML, `.csv`) — Station-Indexed (`~30 m` intervals):** Discrete survey stations (`MD`, `INCL`, `AZI`, `TVD`, `dispNs`, `dispEw`) taken every stand (~`27–30 m`).
2. **EDR Surface Sensor Logs (`.csv`, `.xml` WITSML) — Time-Indexed (`1–5 s` intervals):** Continuous time series (`HKLA`, `SWOB`, `RPMA`, `TQA`, `SPPA`, `ROPA`). Crucially, time continues ticking while circulating off bottom or making connections—so merging EDR with formation depth requires filtering for on-bottom drilling (`DBTM == DMEA`). *(We tackle this in Post 2!)*
3. **MWD / LWD Logs (`.las`, `.dlis`) — Depth-Indexed (`0.15–0.5 m` intervals):** Formation measurements (`GR`, `RT`, `RHOB`, `TNPH`, `PEF`, `DRHO`) pinned strictly to Measured Depth (`DEPT`).
4. **Daily Drilling Reports (`.pdf`, `.xml` WITSML `<opsReport>`) — 24-Hour Operational Events:** Narrative summaries, BHA tallies, mud rheology, and Non-Productive Time (NPT) logs.

### Example: What a Daily Drilling Report (DDR) Contains

In **NLOG** and **Utah FORGE**, DDRs are distributed as structured `.pdf` sheets. In **Equinor Volve**, the same daily report is also published as machine-readable WITSML `<opsReport>` `.xml` files:

> **Sample Daily Drilling Report — Synthetic Well `15/9-F-SYN1` (Report `#28`)**
> - **24-Hr Depth Interval:** `3,010 m` to `3,125 m` MD (`+115 m` drilled; `TVD 2,168 m`)
> - **BHA #4:** `8.5"` PDC Bit + Rotary Steerable System (RSS) + LWD Quad-Combo (`GR/RT/RHOB/TNPH/PEF`)
> - **Mud Properties:** Oil-Based Mud (OBM), `1.32 sg`, PV/YP `24 cP / 18 lbf/100ft²`, Flow `2,150 L/min`, SPP `235 bar`
> - **Time Breakdown (24 hr):** `16.5 hr` Drilling · `3.0 hr` Connections & Surveys · `2.5 hr` Reaming (`3,065 m`) · `2.0 hr` **NPT (MWD telemetry reset)**
> - **Operational Summary:** *"Drilled out Draupne shale into Hugin sandstone at 3,065 m MD. Gas peaks 1.8% -> 6.4% C1–C4. Troubleshot MWD pulser battery; resumed drilling at 14:30."*

Inside Volve's WITSML archive, that same daily report is structured hierarchically so `xml.etree.ElementTree` can extract NPT hours and mud weights across hundreds of days without PDF OCR:

```xml
<opsReports xmlns="http://www.witsml.org/schemas/1series"
            version="1.4.1.1">
  <opsReport uid="DDR-028">
    <nameWell>15/9-F-SYN1</nameWell>
    <dTim>2026-01-28T06:00:00.000Z</dTim>
    <mdReport uom="m">3125.00</mdReport>
    <mud><density uom="g/cm3">1.32</density></mud>
    <activity>
      <duration uom="h">2.0</duration>
      <typeActivity>NPT - MWD Telemetry Reset</typeActivity>
    </activity>
  </opsReport>
</opsReports>
```

Once you understand those four indexing axes, loading the numerical depth and survey files into `pandas` takes only a few dozen lines of standard-library Python.

---

## 3. Parsing LAS 2.0 and WITSML v1.4.1.1 into Pandas

Before pulling in specialized packages, writing a compact standard-library parser shows exactly how CWLS LAS 2.0 headers and WITSML XML namespaces work under the hood. The concise snippet below loads both sample files into clean `DataFrame` objects and handles the Volve `-999.25` null sentinel and radians-to-degrees conversion:

```python
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import pandas as pd

def parse_las(path: Path) -> pd.DataFrame:
    sec, null_val, curves, rows = None, -999.25, [], []
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("~"):
            sec = s[1].upper()
            continue
        if sec == "W" and s.upper().startswith("NULL"):
            null_val = float(s.split(".", 1)[1].split(":")[0].split()[0])
        elif sec == "C":
            curves.append(s.split(".", 1)[0].strip().upper())
        elif sec == "A":
            rows.append([float(x) for x in s.split()])
    return pd.DataFrame(rows, columns=curves).replace(null_val, np.nan)

def parse_witsml(path: Path) -> pd.DataFrame:
    root = ET.parse(path).getroot()
    uri = root.tag.split("}")[0].strip("{") if "}" in root.tag else ""
    ns, p = ({"w": uri}, "w:") if uri else ({}, "")
    rows = []
    for st in root.iterfind(f".//{p}trajectoryStation", ns):
        def val(tag, is_ang=False):
            el = st.find(f"{p}{tag}", ns)
            if el is None or not el.text:
                return np.nan
            v = float(el.text.strip())
            uom = (el.get("uom") or "").strip().lower()
            return np.degrees(v) if is_ang and uom.startswith("rad") else v
        rows.append({
            "MD": val("md"), "TVD": val("tvd"),
            "INCL": val("incl", True), "AZI": val("azi", True),
            "DISP_NS": val("dispNs"), "DISP_EW": val("dispEw"),
        })
    return pd.DataFrame(rows).sort_values("MD").reset_index(drop=True)
```

> **Production Features in the Repo Script:** For readability, this snippet omits `WRAP=YES` line unwrapping, vendor mnemonic normalization (`RDEP -> RT`, `RHOZ -> RHOB`, `NPHI -> TNPH`, `PEFZ -> PEF`, `HDRA -> DRHO`), and the `_fill_minimum_curvature()` fallback when a WITSML survey lacks pre-computed `TVD`/`dispNs`/`dispEw`. See [`src/generate_post1_assets.py`](https://github.com/Chandki/open-source-drilling-data-Post1/blob/main/src/generate_post1_assets.py) in the companion repo for the full production parser.

Calling both functions on `data/15_9-F-1B_LWD.las` and `data/15_9-F-1B_trajectory.xml` produces ready-to-plot `DataFrame` tables—notice how the `-999.25` sentinel gap at the top of `GR` becomes clean `NaN` cells:

```text
  DEPT     GR    RT  RHOB  TNPH   PEF   DRHO
2601.5    NaN 6.666 2.583 0.074 4.695  0.008
2602.0    NaN 6.841 2.580 0.077 4.701 -0.002
2602.5    NaN 7.351 2.571 0.069 4.744  0.008
2603.0 40.271 7.564 2.576 0.078 4.767  0.005
2603.5 43.116 6.575 2.574 0.084 4.804  0.006
2604.0 42.461 5.994 2.570 0.084 4.802 -0.003

   MD   TVD  INCL    AZI  DISP_NS  DISP_EW
  0.0   0.0  0.00 132.00     0.00     0.00
 30.0  30.0  0.32 132.22    -0.06     0.06
 60.0  60.0  0.20 132.34    -0.15     0.16
 90.0  90.0  0.45 132.90    -0.26     0.29
120.0 120.0  0.51 132.61    -0.43     0.47
```

### Real-World Volve Pitfalls & When to Upgrade Libraries

- **Sentinel Nulls & Mnemonic Aliases:** Unconverted `-999.25` values corrupt summary statistics and squash log plots, while vendor headers frequently swap `DEPT` for `DEPTH` or `RT` for `RDEP`/`AT90`.
- **The WITSML Radians Gotcha (`uom="rad"`):** Many raw Equinor Volve WITSML survey files store `incl` and `azi` in **radians** (`uom="rad"`). Always check `uom` before plotting—otherwise a `60°` deviated wellbore plots as `1.05°`.
- **Production Ecosystem Note (`lasio`, `dlisio`, `welleng`):** Once you scale across dozens of wells, reach for battle-tested open-source Python packages: **`lasio`** for messy legacy LAS headers, Equinor's **`dlisio`** for binary `.dlis` log files (common in Volve and NLOG), and **`welleng`** for 3D survey uncertainty ellipsoids and anti-collision.

With clean `logs` and `traj` DataFrames verified in memory, we are ready to visualize the subsurface formation evaluation curves.

---

## 4. Quad-Combo LWD Display: `GR`, `RT`, `RHOB`, `TNPH`, `PEF` & `DRHO`

### Wait—What Is `RT`?

**`RT`** (often written *R_t*) stands for **True Formation Resistivity**, measured in ohm-meters (`ohm.m`) by **Deep Resistivity** LWD or wireline tools (electromagnetic propagation or array induction). "Deep" means the sensor probes radially *past* the shallow mud-filtrate invasion zone around the borehole wall into the **uninvaded virgin formation**.

Dry mineral grains (quartz, calcite, clay) are electrical insulators, so rock conducts electricity almost exclusively through salty connate formation water inside its pores (`RT ~ 0.5–3 ohm.m` in shales and brine sands). When non-conductive **oil or gas** displaces brine in the pore space, `RT` jumps by one to two orders of magnitude (`40–162+ ohm.m`), governed by **Archie's equation** (`Sw^n = (a * Rw) / (phi^m * Rt)`). On real Equinor Volve LAS files, `RT` is commonly aliased as `RDEP`, `RD`, `AT90`, or `A40H`.

Plotting all seven LWD curves across four aligned tracks reveals the entire stratigraphic and fluid story of `15/9-F-SYN1` at a glance:

![LWD 4-Track Quad-Combo Display](../diagrams/fig2_lwd_log_display.png)

### How to Read This Log

- **Density–Neutron (`RHOB`/`TNPH`) Crossover Shading (Track 3):** Pairing bulk density (`RHOB`, `1.95 → 2.95 g/cc`) with reversed thermal neutron porosity (`TNPH`, `0.45 → -0.15 v/v` on the **Limestone `2.71 g/cc` matrix scale**) aligns zero-porosity limestone at ~`75%` track width; in the porous **Hugin** sandstone (`3,065–3,260 m`), light oil lowers `RHOB` (`~2.20 g/cc`) and hydrogen index (`TNPH ~ 0.165 v/v`), pulling `RHOB` left of `TNPH` to form the bright **yellow crossover**—whereas clay-bound water in overlying shales (`2,820–3,065 m`) drives `TNPH` left of `RHOB` into wide **green shale separation**, and `PEF` (`Track 4`) cleanly separates quartz sand (`~1.8 b/e`), the `3,175 m` calcite stringer (`~4.6 b/e`), and the `3,395 m` coal seam (`~0.9 b/e`).
- **Borehole Washout QC via `DRHO` (`2,922 m`):** The density correction curve (`DRHO`, dotted `±0.10 g/cc` thresholds in Track 4) tracks pad-contact compensation; spiking to **`+0.16 g/cc`** at **`2,922 m` (`Washout QC Flag`)** warns that the local `RHOB` drop in the Heather shale is a rugose borehole washout artifact rather than real porosity, whereas flat `DRHO` (`~+0.02 g/cc`) across the `3,395 m` coal confirms genuine low rock density.
- **Caprock-to-Reservoir Transition (`2,985 m` → `3,065 m`):** Gamma Ray jumps sharply (`~140–177 GAPI`) across the organic-rich **`Draupne Hot Shale` (`2,985 m`)** top seal before dropping abruptly (`~26 GAPI`) as Deep Resistivity (`RT`) surges from `< 10` to `40–162 ohm.m` entering the **`Top Hugin Reservoir` (`3,065 m`)**—holding high hydrocarbon resistivity until the `3,260 m` Oil-Water Contact (`OWC`).

The concise Python function below reproduces the core 4-track layout and Limestone-scale crossover logic in under 40 lines:

```python
import matplotlib.pyplot as plt

def plot_lwd_core(las_path: Path) -> plt.Figure:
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
    tnph_eq = 1.95 + (0.45 - tnph) / 0.60 * (2.95 - 1.95)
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
```

> **Styling Details:** To keep this snippet focused on the core data mapping, stacked top axis spines (`outward=38`), minor log grids, amber `RT` pay fills, and formatted badge callouts are omitted here—see `fig2()` inside [`src/generate_post1_assets.py`](https://github.com/Chandki/open-source-drilling-data-Post1/blob/main/src/generate_post1_assets.py) for the full 300-DPI publication script.

Now that we know *where* the reservoir sits along Measured Depth (`3,065–3,260 m` MD), we need the directional survey to place that target in 3D subsurface space.

---

## 5. Directional Trajectory: 1D Survey Curves + 2D & 3D Wellpath

From `data/15_9-F-1B_trajectory.xml` (`116` stations from `0.0` to `3,450.0 m` MD), we first inspect **Inclination** and **Azimuth** against Measured Depth:

![Directional Trajectory Preview](../diagrams/fig3_trajectory_preview.png)

The 1D survey curves divide cleanly into four drilling phases: a **Vertical section (`0–450 m`)** where shallow azimuth (`< 1°` inclination) is plotted dashed due to directional uncertainty, a smooth **Kick-Off & Build (`450–1,650 m`)** reaching `~60°` while turning southeast (`134° → 156°`), a **Tangent Hold (`1,650–2,760 m`)**, and a gentle **Reservoir Drop (`2,760–3,450 m`, `60.5° → 48.5°`)**.

Reading the pre-computed `(TVD, DISP_NS, DISP_EW)` coordinates from WITSML (or computing them via `_fill_minimum_curvature()` when only `MD`, `INCL`, and `AZI` are supplied) lets us project the wellbore into **3D**, a **2D Vertical Section**, and a **2D Plan View**:

![3D Wellpath, 2D Vertical Section and Plan View](../diagrams/fig4_well_trajectory_3d_2d.png)

Viewing all three projections together shows how the borehole steps out **`776 m` East and `1,926 m` South** (`~2,076 m` total horizontal departure at `2,378 m` TVD), piercing the Draupne seal and landing cleanly through the Hugin oil and water legs.

The core plotting logic below renders the color-mapped 3D trajectory alongside the 2D vertical section in 20 lines:

```python
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection

def plot_trajectory_core(xml_path: Path) -> plt.Figure:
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
```

> **Full Styling & 2D Plan View:** For the 2-panel `INCL`/`AZI` phase-shaded preview (`fig3()`), the 2D Plan View map, and target formation band shading (`fig4_well_trajectory_3d_2d()`), inspect [`src/generate_post1_assets.py`](https://github.com/Chandki/open-source-drilling-data-Post1/blob/main/src/generate_post1_assets.py) in the repository.

With all four data types parsed, verified, and visualized, you now have a complete starter template you can point at any Volve or NLOG well.

---

## 6. Reproduce This Workspace Yourself

All sample files, parsers, core helpers, and 300-DPI publication scripts are open-source and ready to run in the companion GitHub repository:

**[github.com/Chandki/open-source-drilling-data-Post1](https://github.com/Chandki/open-source-drilling-data-Post1)**

```text
.
├── README.md
├── requirements.txt
├── data/
│   ├── 15_9-F-1B_LWD.las
│   └── 15_9-F-1B_trajectory.xml
├── diagrams/
│   ├── fig1_open_source_drilling_data_map.png
│   ├── fig1b_repository_samples.png
│   ├── fig2_lwd_log_display.png
│   ├── fig3_trajectory_preview.png
│   └── fig4_well_trajectory_3d_2d.png
├── posts/
│   └── post_1_open_source_drilling_data.md
└── src/
    ├── generate_post1_assets.py
    └── make_sample_data.py
```

Clone the repository and run the entire pipeline from the root directory:

```bash
git clone https://github.com/Chandki/open-source-drilling-data-Post1.git
cd open-source-drilling-data-Post1
pip install -r requirements.txt
python src/generate_post1_assets.py
```

The script verifies monotonic depths, physical curve ranges, and null conversion before writing all five 300-DPI PNGs to `diagrams/`.

---

## What's Next

In **Post 2**, we move from static depth logs into **Equinor Volve EDR time-series data**—handling irregular timestamps, resampling high-frequency sensor channels, filtering on-bottom drilling (`DBTM == DMEA`), and writing Python state classifiers to automatically separate rotary drilling, sliding, connections, and tripping.

---

*Disclaimer: The sample files included in `data/` (`15/9-F-SYN1`) and schematic curves in `fig1b` are 100% synthetic, Volve-schema-inspired datasets created strictly for educational demonstration and code reproducibility.*
