"""Тесты технологий бесшовности: метрика шва, все режимы, авто-выбор."""

import numpy as np
import pytest

from bot.seams import (
    SEAM_LABELS,
    SEAM_MODES,
    best_of,
    cut_seam,
    feather_blend,
    flatten_luminance,
    make_seamless_tile,
    mirror_tile,
    offset_blend,
    periodic_component,
    seam_score,
)


def _seamy(size=48):
    """Тайл с сильным низкочастотным перекосом: слева темно, справа светло."""
    rng = np.random.default_rng(4)
    yy, xx = np.mgrid[0:size, 0:size]
    base = rng.normal(0, 18, (size, size, 3))
    gradient = (xx[..., None] / size) * 120 + (yy[..., None] / size) * 40
    return np.clip(80 + base + gradient, 0, 255).astype(np.uint8)


def test_modes_and_labels_complete():
    assert "auto" in SEAM_MODES and "off" in SEAM_MODES
    for mode in SEAM_MODES:
        assert mode in SEAM_LABELS


@pytest.mark.parametrize("mode", SEAM_MODES)
def test_each_mode_returns_same_shape_and_range(mode):
    arr = _seamy(32)
    out = make_seamless_tile(arr, mode)
    assert out.shape == arr.shape
    assert out.dtype == np.uint8
    assert out.min() >= 0 and out.max() <= 255


@pytest.mark.parametrize("mode", ["blend", "feather", "cut", "periodic", "auto"])
def test_advanced_modes_reduce_seam_score(mode):
    arr = _seamy(64)
    before = seam_score(arr)
    after = seam_score(make_seamless_tile(arr, mode))
    assert after <= before + 1e-9, (mode, before, after)


def test_periodic_component_removes_edge_bias():
    arr = _seamy(32)
    out = periodic_component(arr)
    assert seam_score(out) < seam_score(arr)


def test_flatten_luminance_keeps_range():
    arr = _seamy(32)
    out = flatten_luminance(arr)
    assert out.shape == arr.shape and 0 <= out.min() <= out.max() <= 255


def test_cut_and_feather_are_deterministic():
    arr = _seamy(32)
    for func in (cut_seam, feather_blend):
        assert np.array_equal(func(arr), func(arr))


def test_mirror_is_symmetric():
    out = mirror_tile(_seamy(32))
    assert np.array_equal(out[:, 0], out[:, -1])
    assert np.array_equal(out[0], out[-1])


def test_off_is_identity_and_unknown_raises():
    arr = _seamy(16)
    assert np.array_equal(make_seamless_tile(arr, "off"), arr)
    with pytest.raises(ValueError):
        make_seamless_tile(arr, "unknown")


def test_best_of_picks_lowest_score():
    arr = _seamy(48)
    mode, out, score = best_of(arr)
    assert score <= seam_score(arr)
    assert out.shape == arr.shape
    assert mode in ("off", "blend", "feather", "periodic", "cut")


def test_offset_blend_edges_are_wrapped():
    arr = np.random.RandomState(3).randint(0, 255, (32, 32, 3)).astype(np.float64)
    out = offset_blend(arr)
    rolled = np.roll(arr, (16, 16), axis=(0, 1))
    assert np.array_equal(out[0], rolled[0])
    assert np.array_equal(out[:, -1], rolled[:, -1])


def test_random_mode_is_deterministic_and_seamless():
    arr = _seamy(48)
    first = make_seamless_tile(arr, "random")
    second = make_seamless_tile(arr, "random")
    assert np.array_equal(first, second)
    assert seam_score(first) <= seam_score(arr)
    assert not np.array_equal(first, make_seamless_tile(arr, "auto"))


def test_quilt_is_deterministic_and_reduces_seam():
    arr = _seamy(64)
    first = make_seamless_tile(arr, "quilt")
    second = make_seamless_tile(arr, "quilt")
    assert np.array_equal(first, second)
    assert seam_score(first) <= seam_score(arr)
