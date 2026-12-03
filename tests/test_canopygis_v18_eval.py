"""Pure-CPU unit tests for the locked CanopyGIS v1.8 planar evaluation core.

Runs without GPU, Hugging Face credentials, or SAM 3 model weights.
"""

from __future__ import annotations

import pathlib
import sys

import cv2
import numpy as np
import pytest
import torch
from PIL import Image
from scipy.ndimage import binary_fill_holes
from skimage.measure import euler_number

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import canopygis_v18_eval as cge  # noqa: E402
import verify_v181_parity_and_ap as v181_verify  # noqa: E402


def _make_disk_item(
    H: int,
    W: int,
    cy: int,
    cx: int,
    radius: int,
    score: float,
    meta: dict | None = None,
) -> tuple[tuple[int, int, int, int], np.ndarray, float, dict]:
    y0 = max(0, cy - radius)
    y1 = min(H, cy + radius + 1)
    x0 = max(0, cx - radius)
    x1 = min(W, cx + radius + 1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    crop = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (radius ** 2)
    m = {"pre_circ": 0.90, "pre_sol": 0.95, "tier": "Tier1_sam3", "src_group": "ff_tree"}
    if meta:
        m.update(meta)
    return (y0, y1, x0, x1), crop.astype(bool), float(score), m


def _make_synthetic_canopy_tile(
    H: int = 256,
    W: int = 256,
    seed: int = 42,
) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), [96, 92, 86], dtype=np.uint8)
    crowns = [(68, 72, 26), (72, 168, 24), (174, 86, 28), (178, 178, 25)]
    yy, xx = np.ogrid[0:H, 0:W]
    for cy, cx, r in crowns:
        dist = np.hypot(xx - cx, yy - cy)
        inside = dist <= r
        dome = np.clip(1.0 - (dist / float(r)) ** 1.5, 0.0, 1.0)
        tex = rng.integers(-18, 19, size=(H, W), dtype=np.int16)
        r_ch = np.clip(32.0 + 46.0 * dome + tex, 10, 180).astype(np.uint8)
        g_ch = np.clip(78.0 + 110.0 * dome + tex, 24, 235).astype(np.uint8)
        b_ch = np.clip(24.0 + 36.0 * dome + tex, 8, 150).astype(np.uint8)
        img[:, :, 0][inside] = r_ch[inside]
        img[:, :, 1][inside] = g_ch[inside]
        img[:, :, 2][inside] = b_ch[inside]
    return img, crowns


def _assert_planar_euler1(pred_sparse, H: int, W: int) -> None:
    occ = np.zeros((H, W), dtype=np.int32)
    for (y0, y1, x0, x1), crop_b, area in pred_sparse:
        crop = np.asarray(crop_b, dtype=bool)
        assert area == int(crop.sum()) and area > 0
        # Zero pixel overlap between distinct crowns
        assert int(np.count_nonzero(occ[y0:y1, x0:x1][crop])) == 0
        occ[y0:y1, x0:x1][crop] = 1
        # Zero interior holes
        filled = binary_fill_holes(crop)
        assert np.array_equal(filled, crop)
        # Single 4-connected component
        n_cc, _ = cv2.connectedComponents(crop.astype(np.uint8), connectivity=4)
        assert n_cc == 2
        # Euler characteristic == 1 (4-connectivity)
        padded = np.pad(crop, 1, mode="constant", constant_values=False)
        assert int(euler_number(padded, connectivity=1)) == 1


def test_coerce_rgb_uint8_variants():
    arr_u8 = np.full((32, 40, 3), 120, dtype=np.uint8)
    assert cge._coerce_rgb_uint8(arr_u8).dtype == np.uint8
    assert cge._coerce_rgb_uint8(arr_u8).shape == (32, 40, 3)

    arr_f = np.full((32, 40, 3), 0.5, dtype=np.float32)
    out_f = cge._coerce_rgb_uint8(arr_f)
    assert out_f.dtype == np.uint8 and 126 <= int(out_f[0, 0, 0]) <= 128

    t_chw = torch.full((3, 32, 40), 0.25, dtype=torch.float32)
    out_chw = cge._coerce_rgb_uint8(t_chw)
    assert out_chw.shape == (32, 40, 3) and out_chw.dtype == np.uint8

    t_hwc = torch.full((32, 40, 3), 200, dtype=torch.uint8)
    assert cge._coerce_rgb_uint8(t_hwc).shape == (32, 40, 3)

    pil_img = Image.fromarray(arr_u8, mode="RGB")
    assert cge._coerce_rgb_uint8(pil_img).shape == (32, 40, 3)


def test_enhance_shadow_luminance_cielab_clear_and_hazy():
    img, _ = _make_synthetic_canopy_tile(128, 128)
    enh_clear = cge.enhance_shadow_luminance_cielab(img, scene_gray_p1=10.0)
    enh_haze = cge.enhance_shadow_luminance_cielab(img, scene_gray_p1=48.0)
    assert enh_clear.shape == img.shape and enh_clear.dtype == np.uint8
    assert enh_haze.shape == img.shape and enh_haze.dtype == np.uint8
    assert not np.array_equal(enh_clear, enh_haze)


def test_pack_and_unpack_sparse_masks_roundtrip():
    empty = cge.pack_sparse_masks([])
    assert empty["bboxes"].shape == (0, 4)
    assert empty["packed"].shape == (0,)

    m1 = np.zeros((17, 19), dtype=bool)
    m1[2:14, 3:16] = True
    m2 = np.zeros((11, 13), dtype=bool)
    m2[1:10, 2:11] = True
    items = [
        ((10, 27, 20, 39), m1, 0.87, 0),
        ((50, 61, 60, 73), m2, 0.64, 1),
    ]
    packed = cge.pack_sparse_masks(items)
    npz_like = {f"ff_tree_{k}": v for k, v in packed.items()}
    unpacked = cge.unpack_cached_group(npz_like, "ff_tree")
    assert len(unpacked) == 2
    assert unpacked[0][0] == (10, 27, 20, 39)
    assert np.array_equal(unpacked[0][1], m1)
    assert pytest.approx(unpacked[0][2], abs=1e-6) == 0.87
    assert unpacked[0][3] == 0 and unpacked[0][4] == int(m1.sum())
    assert np.array_equal(unpacked[1][1], m2)
    assert unpacked[1][3] == 1 and unpacked[1][4] == int(m2.sum())


def test_compute_adaptive_sam_windows():
    w_small = cge.compute_adaptive_sam_windows(256, 256, gsd_m=0.10)
    assert len(w_small) >= 1
    w_large = cge.compute_adaptive_sam_windows(1280, 1280, gsd_m=0.10)
    assert len(w_large) >= 4
    for x0, y0, x1, y1 in w_large:
        assert 0 <= x0 < x1 <= 1280 and 0 <= y0 < y1 <= 1280


def test_compute_mask_shape_metrics_circle_vs_bar():
    yy, xx = np.ogrid[0:64, 0:64]
    circle = ((yy - 32) ** 2 + (xx - 32) ** 2) <= 22 ** 2
    circ_c, sol_c, asp_c, area_c = cge.compute_mask_shape_metrics(circle)
    assert area_c == int(circle.sum())
    assert circ_c > 0.78 and sol_c > 0.95 and asp_c < 1.2

    bar = np.zeros((64, 64), dtype=bool)
    bar[28:34, 4:60] = True
    circ_b, _, asp_b, _ = cge.compute_mask_shape_metrics(bar)
    assert circ_b < 0.40 and asp_b > 5.0


def test_compute_radial_dome_gradient_convex_vs_hollow():
    yy, xx = np.ogrid[0:61, 0:61]
    dist = np.hypot(xx - 30.0, yy - 30.0)
    mask = dist <= 24.0
    l_dome = (180.0 - 90.0 * (dist / 24.0)).astype(np.float32)
    l_bowl = (90.0 + 90.0 * (dist / 24.0)).astype(np.float32)
    assert cge.compute_radial_dome_gradient(l_dome, mask) > 10.0
    assert cge.compute_radial_dome_gradient(l_bowl, mask) < -10.0


def test_strtree_dedup_with_meta():
    bb_a, m_a, sc_a, _ = _make_disk_item(160, 160, 50, 50, 22, 0.92)
    bb_dup, m_dup, sc_dup, _ = _make_disk_item(160, 160, 52, 51, 21, 0.70)
    bb_far, m_far, sc_far, _ = _make_disk_item(160, 160, 120, 120, 20, 0.85)
    cands = [
        (bb_a, m_a, sc_a, 0, int(m_a.sum()), {"id": "a"}),
        (bb_dup, m_dup, sc_dup, 0, int(m_dup.sum()), {"id": "dup"}),
        (bb_far, m_far, sc_far, 0, int(m_far.sum()), {"id": "far"}),
    ]
    kept = cge.strtree_dedup_with_meta(cands, iou_thr=0.50, iom_thr=0.65)
    ids = [k[5]["id"] for k in kept]
    assert ids == ["a", "far"]


def test_count_inner_window_seam_touches():
    wins = [(0, 0, 140, 140), (116, 0, 256, 140), (0, 116, 140, 256), (116, 116, 256, 256)]
    n0, t0 = cge.count_inner_window_seam_touches((20, 60, 20, 60), wins, 256, 256)
    assert n0 == 0 and t0 == []
    n1, t1 = cge.count_inner_window_seam_touches((10, 60, 100, 140), wins, 256, 256)
    assert n1 >= 1 and len(t1) == n1


def test_is_valid_foliage_patch_cf_accepts_canopy_rejects_flat_grey():
    img, crowns = _make_synthetic_canopy_tile(256, 256)
    empty_groups = {k: [] for k in ("ff_tree", "ff_ind", "ff_can", "ff_enh", "ti_tree", "ti_ind", "ti_can")}
    pre = cge.prepare_tile_precomp_from_groups(img, empty_groups, gsd_m=0.10)
    green_px = pre["exg_full"] > 12.0

    cy, cx, r = crowns[0]
    bbox_g, crop_g, _, _ = _make_disk_item(256, 256, cy, cx, r, 0.85)
    ok_green = cge.is_valid_foliage_patch_cf(
        img, pre["lab_l"], pre["lap_full"], green_px,
        pre["scene_l_p12"], pre["scene_l_p25"],
        bbox_g, crop_g, score=0.85, cf_green_only=False, cf_umbra_veto=True,
    )
    assert ok_green is True

    # Flat grey concrete patch at bottom-left corner
    bbox_grey, crop_grey, _, _ = _make_disk_item(256, 256, 128, 128, 16, 0.85)
    ok_grey = cge.is_valid_foliage_patch_cf(
        img, pre["lab_l"], pre["lap_full"], green_px,
        pre["scene_l_p12"], pre["scene_l_p25"],
        bbox_grey, crop_grey, score=0.85, cf_green_only=False, cf_umbra_veto=True,
    )
    assert ok_grey is False


def test_crop_solidity_and_clean4_removes_holes_and_disconnected_island():
    m = np.zeros((40, 40), dtype=bool)
    m[5:30, 5:30] = True
    m[14:19, 14:19] = False  # interior hole
    m[35:38, 35:38] = True   # disconnected island
    sol, aspect, clean, area = cge.crop_solidity_and_clean4(m)
    assert sol > 0.90 and aspect == pytest.approx(1.0, abs=1e-6)
    assert area == 25 * 25
    assert bool(clean[16, 16]) is True
    assert bool(clean[36, 36]) is False


def test_estimate_physical_crown_radius_and_crevice_topography():
    img, crowns = _make_synthetic_canopy_tile(256, 256)
    proto = []
    support = np.zeros((256, 256), dtype=bool)
    for cy, cx, r in crowns:
        bb, crop, sc, _ = _make_disk_item(256, 256, cy, cx, r, 0.85)
        proto.append((bb, crop, sc, 0, int(crop.sum())))
        y0, y1, x0, x1 = bb
        support[y0:y1, x0:x1] |= crop
    r_min, r_med, r_max = cge.estimate_physical_crown_radius_px(256, 256, gsd_m=0.10, proto_pool=proto)
    assert 5.0 <= r_min < r_med < r_max
    assert 10.0 <= r_med <= 45.0

    topo = cge.compute_si_shadow_crevice_topography(img, support, r_med_px=r_med, foliage_ref_mask=support)
    assert isinstance(topo, tuple) and len(topo) >= 2
    assert topo[0].shape == (256, 256)


def test_rag_coalesce_1d_lut_merges_micro_shard():
    ws = np.zeros((80, 80), dtype=np.int32)
    ws[10:50, 10:50] = 1
    ws[25:30, 50:54] = 2  # tiny 20-px shoulder shard touching basin 1
    crevices = np.zeros((80, 80), dtype=bool)
    merged = cge._rag_coalesce_1d_lut(
        ws, crevices, coalesce_min_px=40, max_crown_px=5000, use_shadow_barrier=True
    )
    unique_pos = [int(v) for v in np.unique(merged) if v > 0]
    assert len(unique_pos) == 1


def test_build_planar_euler1_v18_enforces_zero_overlap_and_euler1():
    H, W = 256, 256
    # Overlapping anchors + secondary crescent + concentric ring enclosing an anchor
    a1 = _make_disk_item(H, W, 90, 90, 32, 0.92, {"tier": "Tier1_sam3"})
    a2 = _make_disk_item(H, W, 90, 130, 30, 0.84, {"tier": "Tier1_sam3"})
    s1 = _make_disk_item(H, W, 165, 110, 28, 0.72, {"tier": "Tier2_sam3"})
    s2 = _make_disk_item(H, W, 90, 90, 52, 0.55, {"tier": "Tier3_ws", "src_group": "watershed"})

    pred_sparse, pred_scores, pred_metas = cge.build_planar_euler1_v18(
        H, W,
        anchor_items=[a1, a2],
        secondary_items=[s1, s2],
        min_area_px=30,
        iom_reject_anchor=0.50,
        iom_reject_secondary=0.52,
    )
    assert len(pred_sparse) >= 3
    assert len(pred_sparse) == len(pred_scores) == len(pred_metas)
    _assert_planar_euler1(pred_sparse, H, W)


def test_run_canopygis_v18_tile_synthetic_end_to_end_cpu():
    img, crowns = _make_synthetic_canopy_tile(256, 256)
    group_items = []
    for cy, cx, r in crowns:
        bbox, crop, sc, _ = _make_disk_item(256, 256, cy, cx, r, 0.88)
        group_items.append((bbox, crop, sc, 0, int(crop.sum())))
    groups = {
        "ff_tree": list(group_items),
        "ff_ind": list(group_items),
        "ff_can": [],
        "ff_enh": [],
        "ti_tree": [],
        "ti_ind": [],
        "ti_can": [],
    }
    precomp = cge.prepare_tile_precomp_from_groups(img, groups, gsd_m=0.10)
    pred_sparse, pred_scores, pred_metas, diag = cge.run_canopygis_v18_tile(img, precomp, gsd_m=0.10)
    assert isinstance(diag, dict)
    assert len(pred_sparse) >= 3
    assert len(pred_sparse) == len(pred_scores) == len(pred_metas)
    _assert_planar_euler1(pred_sparse, 256, 256)


def test_remap_post_carve_scores_zero_delta_mask_and_tier3_bounds():
    H, W = 160, 160
    a1 = _make_disk_item(H, W, 50, 50, 22, 0.91, {"tier": "Tier1_sam3", "src_group": "ff_tree"})
    ws_meta = {"tier": "Tier3_ws", "src_group": "watershed", "pre_sol": 0.80, "pre_circ": 0.55}
    s1 = _make_disk_item(H, W, 115, 115, 22, 0.65, ws_meta)
    pred_sparse, pred_scores, pred_metas = cge.build_planar_euler1_v18(
        H, W, [a1], [s1], min_area_px=25, iom_reject_anchor=0.50, iom_reject_secondary=0.52
    )
    before_masks = [(bb, m.copy(), a) for bb, m, a in pred_sparse]
    remapped = cge.remap_post_carve_scores(pred_scores, pred_metas)
    assert len(remapped) == len(pred_scores)
    # Masks are completely untouched (DeltaMask == 0 px)
    delta_px = v181_verify.compute_sparse_mask_delta_px(before_masks, pred_sparse, H, W)
    assert delta_px == 0
    for sc_old, sc_new, meta in zip(pred_scores, remapped, pred_metas):
        if meta.get("tier") == "Tier3_ws" or meta.get("src_group") == "watershed":
            assert 0.15 <= sc_new <= 0.37
        else:
            assert sc_new == pytest.approx(sc_old, abs=1e-7)


def test_resize_planar_predictions_downscale_and_upscale_preserves_euler1():
    H, W = 256, 256
    a1 = _make_disk_item(H, W, 80, 80, 30, 0.90)
    a2 = _make_disk_item(H, W, 80, 142, 30, 0.85)
    a3 = _make_disk_item(H, W, 170, 110, 32, 0.80)
    pred_sparse, pred_scores, pred_metas = cge.build_planar_euler1_v18(
        H, W, [a1, a2, a3], [], min_area_px=25
    )

    down_sp, down_sc, down_mt = cge.resize_planar_predictions(
        pred_sparse, pred_scores, pred_metas, src_hw=(256, 256), dst_hw=(128, 128), min_area_px=16
    )
    assert len(down_sp) == len(down_sc) == len(down_mt) >= 3
    _assert_planar_euler1(down_sp, 128, 128)

    up_sp, up_sc, up_mt = cge.resize_planar_predictions(
        down_sp, down_sc, down_mt, src_hw=(128, 128), dst_hw=(224, 224), min_area_px=16
    )
    assert len(up_sp) == len(up_sc) == len(up_mt) >= 3
    _assert_planar_euler1(up_sp, 224, 224)


def test_sparse_predictions_to_tensor_dict_shapes_and_dtypes():
    H, W = 128, 128
    a1 = _make_disk_item(H, W, 40, 40, 18, 0.85)
    a2 = _make_disk_item(H, W, 90, 90, 18, 0.05)
    sp, sc, _ = cge.build_planar_euler1_v18(H, W, [a1, a2], [], min_area_px=16)
    out = cge.sparse_predictions_to_tensor_dict(sp, sc, hw=(H, W), score_threshold=0.10)
    assert out["y"].dtype == torch.uint8 and out["y"].shape == (1, H, W)
    assert out["scores"].dtype == torch.float32 and out["scores"].shape == (1,)
    assert out["labels"].dtype == torch.int64 and out["labels"].shape == (1,)
    assert int(out["labels"][0].item()) == 0


def test_mocked_predictor_predict_tile_and_cached_npz(tmp_path):
    img, crowns = _make_synthetic_canopy_tile(256, 256)
    raw_items = []
    for cy, cx, r in crowns:
        bbox, crop, sc, _ = _make_disk_item(256, 256, cy, cx, r, 0.88)
        raw_items.append((bbox, crop, sc, 0))
    group_tuples = cge.CanopyGISv18Predictor._raw_to_group_tuples(raw_items)
    mock_groups = {
        "ff_tree": list(group_tuples),
        "ff_ind": list(group_tuples),
        "ff_can": [],
        "ff_enh": [],
        "ti_tree": [],
        "ti_ind": [],
        "ti_can": [],
    }

    class _DummyModel:
        def eval(self):
            return self

    predictor = cge.CanopyGISv18Predictor(_DummyModel(), sam_processor=object(), device="cpu")
    predictor.extract_proposals = lambda _img, gsd_m=None: mock_groups

    pred_dict = predictor.predict_tile(img, gsd_m=0.10, score_threshold=0.10, output_hw=(224, 224))
    assert pred_dict["y"].shape[1:] == (224, 224)
    assert pred_dict["y"].shape[0] >= 3
    assert pred_dict["y"].dtype == torch.uint8

    # Save equivalent .npz cache and test predict_from_cached_npz
    npz_payload = {}
    for k in ("ff_tree", "ff_ind", "ff_can", "ff_enh", "ti_tree", "ti_ind", "ti_can"):
        items_for_pack = [(bb, m, sc, sm) for bb, m, sc, sm, _ in mock_groups[k]]
        pk = cge.pack_sparse_masks(items_for_pack)
        for sub_k, arr in pk.items():
            npz_payload[f"{k}_{sub_k}"] = arr
    npz_path = tmp_path / "cached_tile.npz"
    np.savez_compressed(npz_path, **npz_payload)

    with np.load(npz_path) as cached:
        cached_dict = cge.CanopyGISv18Predictor.predict_from_cached_npz(
            img, cached, gsd_m=0.10, score_threshold=0.10, output_hw=(224, 224)
        )
    assert cached_dict["y"].shape == pred_dict["y"].shape
    assert torch.equal(cached_dict["y"], pred_dict["y"])


def test_verify_v181_parity_exact_and_mt224_iou_and_topology():
    H, W = 224, 224
    # Two 40x40 squares: identical, disjoint, and 50%-overlapping (exact IoU = 1/3)
    sq_a = np.ones((40, 40), dtype=bool)
    gt_sparse = [
        ((20, 60, 20, 60), sq_a, 1600),
        ((120, 160, 120, 160), sq_a, 1600),
    ]
    pred_sparse = [
        ((20, 60, 20, 60), sq_a, 1600),   # identical to gt[0] -> IoU = 1.0
        ((120, 160, 140, 180), sq_a, 1600),  # 50% shift vs gt[1] -> inter=800, union=2400 -> IoU=1/3
    ]

    exact_iou = v181_verify._compute_exact_sparse_pixel_iou_matrix(pred_sparse, gt_sparse)
    assert exact_iou.shape == (2, 2)
    assert exact_iou[0, 0] == pytest.approx(1.0, abs=1e-6)
    assert exact_iou[0, 1] == pytest.approx(0.0, abs=1e-6)
    assert exact_iou[1, 0] == pytest.approx(0.0, abs=1e-6)
    assert exact_iou[1, 1] == pytest.approx(1.0 / 3.0, abs=1e-6)

    gt_boxes, gt_224 = v181_verify.sparse_to_224_and_boxes(gt_sparse, H, W, target_size=224)
    p_boxes, p_224 = v181_verify.sparse_to_224_and_boxes(pred_sparse, H, W, target_size=224)
    mt_iou = v181_verify.compute_mt224_iou_from_sparse(gt_boxes, gt_224, p_boxes, p_224)
    assert float(mt_iou[0, 0].item()) == pytest.approx(1.0, abs=1e-5)
    assert float(mt_iou[1, 1].item()) == pytest.approx(1.0 / 3.0, abs=1e-4)

    topo = v181_verify.audit_overlap_and_topology(pred_sparse, H, W)
    assert topo["overlap_px"] == 0
    assert topo["n_euler_neq_1"] == 0
    assert topo["n_with_holes"] == 0
    assert topo["n_multi_component"] == 0


def test_prepare_tile_precomp_from_groups_channels_and_percentiles():
    img, _ = _make_synthetic_canopy_tile(128, 128)
    empty_groups = {k: [] for k in ("ff_tree", "ff_ind", "ff_can", "ff_enh", "ti_tree", "ti_ind", "ti_can")}
    pre = cge.prepare_tile_precomp_from_groups(img, empty_groups, gsd_m=0.10)
    assert pre["H"] == 128 and pre["W"] == 128
    assert pre["lab_l"].shape == (128, 128)
    assert pre["exg_full"].shape == (128, 128)
    assert pre["scene_l_p12"] <= pre["scene_l_p25"] <= pre["scene_l_p50"]
    assert pre["valid_img_px"] == 128 * 128


def test_greedy_iou_match_and_mask_aware_precision_threshold():
    # Shape (n_gt=2, n_pred=3): gt0->pred0 (0.92), gt1->pred2 (0.48), pred1 (0.35 < 0.40) unmatched FP
    iou = torch.tensor([[0.92, 0.0, 0.0], [0.0, 0.35, 0.48]], dtype=torch.float32)
    gt_to_pred = v181_verify._greedy_iou_match(iou, iou_threshold=0.40)
    assert gt_to_pred.tolist() == [0, 2]
    tp = int((gt_to_pred >= 0).sum().item())
    precision = tp / float(iou.shape[1])
    assert precision == pytest.approx(2.0 / 3.0, abs=1e-6)
