# Open-Source Drilling Data with Python

Companion repository for the Medium series on finding, parsing, validating, and visualizing open-source oil & gas and geothermal drilling datasets with Python.

![Open-Source Drilling Data Ecosystem](diagrams/fig1_open_source_drilling_data_map.png)

## Quick Start

```bash
git clone https://github.com/Chandki/open-source-drilling-data.git
cd open-source-drilling-data
pip install -r requirements.txt
python src/generate_post1_assets.py
```

The script validates the bundled synthetic Volve-schema files and regenerates all five 300-DPI figures in `diagrams/`.

## Repository Structure

```text
.
├── .gitignore
├── README.md
├── requirements.txt
├── data/
│   ├── 15_9-F-1B_LWD.las          # Synthetic Volve-schema 7-curve LAS 2.0 log
│   └── 15_9-F-1B_trajectory.xml   # Synthetic WITSML v1.4.1.1 directional survey
├── diagrams/
│   ├── fig1_open_source_drilling_data_map.png
│   ├── fig1b_repository_samples.png
│   ├── fig2_lwd_log_display.png
│   ├── fig3_trajectory_preview.png
│   └── fig4_well_trajectory_3d_2d.png
├── posts/
│   ├── post_1_open_source_drilling_data.md
│   └── post_1_open_source_drilling_data.html
└── src/
    ├── generate_post1_assets.py   # Layer 1 core helpers + Layer 2 300-DPI plots
    └── make_sample_data.py        # Reproducible synthetic sample generator
```

## Series Index

- **Post 1:** [Where to Find Free, Real-World Oil & Gas Drilling Data](posts/post_1_open_source_drilling_data.md)
  - Direct links & Python access patterns for **Equinor Volve**, **OSDC**, **Utah FORGE**, and **NLOG**.
  - Pure-Python `parse_las()` (handles `-999.25` nulls, `WRAP=YES/NO`, and Volve mnemonic aliases) and `parse_witsml()` (handles namespaces, `uom="rad"` conversion, and minimum-curvature fallback).
  - 4-track Quad-Combo LWD display (`GR`, `RT`, `RHOB`, `TNPH` on Limestone matrix scale, `PEF`, `DRHO`) and 1D/2D/3D trajectory plots.

## Disclaimer

The sample files in `data/` (`15/9-F-SYN1`) are 100% synthetic, Volve-schema-inspired datasets created for offline reproducibility and educational demonstration. Swap the file paths in `src/generate_post1_assets.py` to run directly on real Equinor Volve exports.
