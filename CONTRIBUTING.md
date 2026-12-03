# Contributing to CanopyGIS

Thank you for your interest in contributing to **CanopyGIS**!

## Development Setup (CPU-Only, No GPU Required)

```bash
git clone https://github.com/napattan/CanopyGIS.git
cd CanopyGIS
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -e ".[dev]"
```

To install optional SAM 3 `transformers` weights support (requires GPU + Hugging Face access token for `facebook/sam3`):

```bash
pip install -e ".[sam3,web,dev]"
```

## Running Tests & Linting

All pull requests must pass the pure-CPU test suite and linter with zero errors:

```bash
pytest -v tests/
flake8 src scripts tests
```

## Core Repository Policies

1. **Planar Topology Invariants (`Euler == 1`, `overlap_px == 0`)**: Changes touching crown partitioning or resizing must preserve zero pixel overlap (`overlap_px == 0`), hole-free 4-connected masks (`Euler == 1`), and MillionTrees `v1.8.1` benchmark parity.
2. **Open-Licensed & User-Supplied Imagery Only**: Do **not** add undocumented third-party commercial tile scrapers (e.g., Google Maps tile endpoints) or redistribute proprietary satellite imagery previews in Git or archival releases. Use user-uploaded GeoTIFFs, UAV orthomosaics, or open-licensed public datasets (e.g., NEON AOP, OpenAerialMap).
3. **Clean Public History**: Keep pull requests scoped to the open-source MIT codebase (`main`) without committing large binary caches, local `.env` secrets, or absolute filesystem paths.
