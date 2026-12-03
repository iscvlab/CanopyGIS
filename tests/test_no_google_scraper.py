"""ToS compliance, GeoTIFF /upload integrity, and public/private IP-isolation tests."""

from __future__ import annotations

import io
import json
import os
import pathlib
import re
import sys

import numpy as np
import rasterio
from fastapi.testclient import TestClient
from rasterio.transform import from_bounds

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import main as canopy_main  # noqa: E402


def _make_synthetic_geotiff_bytes() -> bytes:
    buf = io.BytesIO()
    h, w = 64, 64
    rgb = np.zeros((3, h, w), dtype=np.uint8)
    rgb[0, :, :] = 40
    rgb[1, :, :] = 140
    rgb[2, :, :] = 45
    transform = from_bounds(100.618, 13.878, 100.620, 13.880, w, h)
    with rasterio.open(
        buf,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=3,
        dtype="uint8",
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(rgb)
    return buf.getvalue()


def test_upload_geotiff_endpoint_works_and_fetch_imagery_removed(tmp_path, monkeypatch):
    monkeypatch.setattr(canopy_main, "UPLOAD_DIR", str(tmp_path))
    client = TestClient(canopy_main.app)

    # /fetch_imagery must be completely removed
    r_fetch = client.post(
        "/fetch_imagery",
        data={"center_lat": "13.879", "center_lon": "100.619", "width_m": "200", "length_m": "200"},
    )
    assert r_fetch.status_code in (404, 405)

    # /upload with a synthetic georeferenced GeoTIFF must succeed in GEO mode
    tif_bytes = _make_synthetic_geotiff_bytes()
    r_up = client.post(
        "/upload",
        files={"file": ("synthetic_site.tif", tif_bytes, "image/tiff")},
    )
    assert r_up.status_code == 200, r_up.text
    meta = r_up.json()
    assert meta["is_geotiff"] is True
    assert meta["pipeline_mode"] == "geo"
    assert meta["width"] == 64 and meta["height"] == 64
    assert "bounds" in meta and meta["bounds"]["east"] > meta["bounds"]["west"]
    assert isinstance(meta["gsd_m"], float) and meta["gsd_m"] > 0.0
    assert os.path.isfile(tmp_path / "synthetic_site.tif")


def test_zero_google_tile_scraper_references_in_src():
    pattern = re.compile(
        r"mt[0-3]\.google|download_google_tile|stitch_google_satellite|/fetch_imagery|token-google|GOOGLE_NATIVE_MAX",
        re.IGNORECASE,
    )
    hits: list[str] = []
    for p in SRC_DIR.rglob("*"):
        if p.suffix.lower() in (".py", ".js", ".html"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if pattern.search(txt):
                hits.append(str(p.relative_to(REPO_ROOT)))
    assert hits == [], f"Unexpected Google tile scraper references found: {hits}"


def test_zero_google_preview_jpegs_or_google_metadata_in_uploads():
    uploads_dir = SRC_DIR / "uploads"
    google_jpgs = list(uploads_dir.glob("vhr_*_preview.jpg"))
    assert google_jpgs == [], f"Google-derived preview JPEGs must not be redistributed: {google_jpgs}"

    for jf in uploads_dir.glob("*.json"):
        data = json.loads(jf.read_text(encoding="utf-8"))
        raw = json.dumps(data).lower()
        assert "google.satellite" not in raw, f"Google imagery_source metadata left in {jf.name}"


def test_zero_private_v19_to_v24_or_strata3d_symbols_in_public_src():
    leak_pat = re.compile(r"\b(v19|v20|v21|v22|v23|v24|strata3d)\b", re.IGNORECASE)
    hits: list[str] = []
    for p in SRC_DIR.rglob("*"):
        if p.suffix.lower() in (".py", ".js", ".html"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if leak_pat.search(txt):
                hits.append(str(p.relative_to(REPO_ROOT)))
    assert hits == [], f"Private branch symbol leak detected in public src/: {hits}"
