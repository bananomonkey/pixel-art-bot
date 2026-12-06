"""Тесты генераторов ассетов: ZIP-состав, карты, спрайты, спрайт-листы, TTL."""

import io
import json
import time
import zipfile

import numpy as np
from PIL import Image, ImageDraw

from bot.assets import (
    SheetSettings,
    SpriteSettings,
    build_quick_asset,
    build_sprite_bundle,
    build_spritesheet_bundle,
)
from bot.config import SESSION_TTL_HOURS, STATE_TTL_SECONDS
from bot.pack import PackSettings, build_asset_pack, purge_pack_sessions, sessions


def _photo(size=240, seed=1):
    img = Image.new("RGB", (size, size), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    colors = [(200, 40, 60), (40, 160, 80), (40, 80, 200)]
    rng = np.random.RandomState(seed)
    for _ in range(10):
        x, y = rng.randint(20, size - 60, 2)
        draw.rectangle((x, y, x + 40, y + 40), fill=tuple(int(c) for c in colors[_ % 3]))
    buffer = io.BytesIO()
    img.save(buffer, "PNG")
    return buffer.getvalue()


def _object_photo():
    img = Image.new("RGB", (200, 160), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.ellipse((60, 30, 140, 130), fill=(200, 30, 40))
    draw.ellipse((80, 55, 95, 70), fill=(255, 255, 255))
    buffer = io.BytesIO()
    img.save(buffer, "PNG")
    return buffer.getvalue()


def _gif(frames=4, size=64):
    images = [Image.new("RGB", (size, size), (i * 40, 100, 150)) for i in range(frames)]
    buffer = io.BytesIO()
    images[0].save(buffer, "GIF", save_all=True, append_images=images[1:], duration=80, loop=0)
    return buffer.getvalue()


def _names(payload):
    return zipfile.ZipFile(io.BytesIO(payload)).namelist()


def test_session_ttl_is_long_by_default():
    assert SESSION_TTL_HOURS >= 24
    assert STATE_TTL_SECONDS == SESSION_TTL_HOURS * 3600


def test_pack_archive_has_maps_metadata_and_tileset():
    zip_bytes, preview = build_asset_pack(
        [(None, _photo())], PackSettings(grid=32, seam="auto", extended=True)
    )
    archive = zipfile.ZipFile(io.BytesIO(zip_bytes))
    names = archive.namelist()
    for suffix in (
        "tileset.png",
        "tileset.tsx",
        "tileset.json",
        "atlas_preview.png",
        "seam_preview.png",
        "extras/tiles/tile_01_32x32.png",
        "extras/maps/tile_01_normal.png",
        "extras/maps/tile_01_height.png",
        "extras/maps/tile_01_roughness.png",
        "extras/maps/tile_01_ao.png",
        "extras/color/tile_01_4x4.png",
        "extras/palette.gpl",
        "extras/palette.hex",
        "extras/palette.json",
        "extras/manifest.json",
        "README.txt",
    ):
        assert suffix in names, suffix
    manifest = json.loads(archive.read("extras/manifest.json"))
    assert manifest["grid"] == 32 and manifest["seam"] == "auto"
    assert manifest["tiles"][0]["maps"]["normal"].endswith("_normal.png")
    tiled = json.loads(archive.read("tileset.json"))
    assert tiled["type"] == "tileset" and tiled["tilewidth"] == 32
    assert Image.open(io.BytesIO(preview)).size[0] > 0


def test_maps_are_wrap_safe_and_correct_modes():
    zip_bytes, _ = build_asset_pack(
        [(None, _photo())], PackSettings(grid=32, extended=True)
    )
    archive = zipfile.ZipFile(io.BytesIO(zip_bytes))
    normal = Image.open(io.BytesIO(archive.read("extras/maps/tile_01_normal.png")))
    height = Image.open(io.BytesIO(archive.read("extras/maps/tile_01_height.png")))
    assert normal.mode == "RGB" and height.mode == "L"


def test_sprite_bundle_has_scales_transparency_and_maps():
    zip_bytes, preview = build_sprite_bundle(
        _object_photo(), SpriteSettings(grid=32, extended=True)
    )
    archive = zipfile.ZipFile(io.BytesIO(zip_bytes))
    names = archive.namelist()
    maps = {
        "extras/maps/sprite_normal.png",
        "extras/maps/sprite_height.png",
        "extras/maps/sprite_roughness.png",
        "extras/maps/sprite_ao.png",
    }
    base = [n for n in names if n.startswith("sprite_") and n.endswith(".png")
            and "@" not in n and n not in maps]
    assert len(base) == 1
    assert any("@2x" in n for n in names) and any("@8x" in n for n in names)
    for suffix in ("extras/maps/sprite_normal.png", "extras/maps/sprite_height.png",
                   "extras/maps/sprite_roughness.png", "extras/maps/sprite_ao.png",
                   "sprite.json", "extras/palette.gpl"):
        assert suffix in names
    sprite = np.asarray(Image.open(io.BytesIO(archive.read(base[0]))))
    assert sprite.shape[-1] == 4
    assert sprite[0, 0, 3] == 0  # угол прозрачный
    assert sprite[sprite.shape[0] // 2, sprite.shape[1] // 2, 3] == 255
    meta = json.loads(archive.read("sprite.json"))
    assert meta["pivot"] == [0.5, 0.5] and meta["grid"] == 32
    assert Image.open(io.BytesIO(preview)).mode == "RGB"


def test_spritesheet_bundle_has_frames_json_and_layouts():
    zip_bytes, preview = build_spritesheet_bundle(_gif(4, 48), SheetSettings(grid=32))
    archive = zipfile.ZipFile(io.BytesIO(zip_bytes))
    names = archive.namelist()
    assert "sheet.png" in names and "sheet@2x.png" in names
    assert "sheet.json" in names and "atlas.json" in names
    sheet = Image.open(io.BytesIO(archive.read("sheet.png")))
    assert sheet.size == (4 * 32, 32)
    meta = json.loads(archive.read("sheet.json"))
    assert len(meta["frames"]) == 4
    atlas = json.loads(archive.read("atlas.json"))
    assert len(atlas["frames"]) == 4
    assert Image.open(io.BytesIO(preview)).size[0] > 0


def test_spritesheet_grid_layout():
    zip_bytes, _ = build_spritesheet_bundle(
        _gif(4, 32), SheetSettings(grid=16, layout="grid")
    )
    archive = zipfile.ZipFile(io.BytesIO(zip_bytes))
    sheet = Image.open(io.BytesIO(archive.read("sheet.png")))
    assert sheet.size == (32, 32)  # 2×2 ячейки


def test_quick_asset_one_photo():
    zip_bytes, preview = build_quick_asset(_photo(), grid=32, seam="auto")
    archive = zipfile.ZipFile(io.BytesIO(zip_bytes))
    assert "tileset.png" in archive.namelist() and "tileset.tsx" in archive.namelist()
    assert Image.open(io.BytesIO(preview)).size[0] > 0


def test_settings_preview_returns_image():
    from bot.pack import build_settings_preview

    for settings in (PackSettings(), PackSettings(autotile=True), PackSettings(variants=2)):
        payload = build_settings_preview(settings)
        assert Image.open(io.BytesIO(payload)).format == "PNG"


def test_pack_sessions_expire_by_ttl():
    ui = 99001
    sessions.clear()
    sessions[ui] = [(None, b"x")]
    from bot.pack import _touched_at

    _touched_at[ui] = time.monotonic() - 10_000
    assert purge_pack_sessions(ttl=3600) >= 1
    assert ui not in sessions


def test_palette_methods_all_work():
    from bot.pixelart import PALETTE_METHODS, _palette_from_pixels

    pixels = np.random.RandomState(2).randint(0, 255, (200, 3)).astype(np.uint8)
    for method in PALETTE_METHODS:
        palette = _palette_from_pixels(pixels, 12, method)
        assert 1 <= len(palette) <= 12
        assert all(len(rgb) == 3 for rgb in palette)


def test_autotile_bit_combinations_are_valid():
    from bot.pixelart import build_autotile_set

    a = np.zeros((32, 32, 3), dtype=np.uint8)
    b = np.full((32, 32, 3), 255, dtype=np.uint8)
    tiles = build_autotile_set(a, b)
    assert len(tiles) == 16
    assert tiles[0].max() == 0  # 0000 — чистый A
    assert tiles[15].min() == 255  # 1111 — чистый B
    # одиночный угол: B в углу, A в противоположном
    assert tiles[1][0, 0].mean() == 255 and tiles[1][-1, -1].mean() == 0
    assert tiles[2][0, -1].mean() == 255 and tiles[2][-1, 0].mean() == 0
    assert tiles[4][-1, 0].mean() == 255 and tiles[4][0, -1].mean() == 0
    assert tiles[8][-1, -1].mean() == 255 and tiles[8][0, 0].mean() == 0


def test_autotile_archive_has_corner_map_and_json():
    zip_bytes, preview = build_asset_pack(
        [(None, _photo(seed=1)), (None, _photo(seed=2))],
        PackSettings(grid=32, seam="off", autotile=True, autotile_style="corner"),
    )
    archive = zipfile.ZipFile(io.BytesIO(zip_bytes))
    names = archive.namelist()
    assert "autotile_map.png" in names and "autotile.json" in names
    meta = json.loads(archive.read("autotile.json"))
    assert meta["style"] == "corner" and meta["order"] == ["TL", "TR", "BL", "BR"]
    assert len(meta["tiles"]) == 16
    assert meta["tiles"][1]["flags"] == {"TL": True, "TR": False, "BL": False, "BR": False}
    assert meta["tiles"][1]["bits"] == "1000"
    assert Image.open(io.BytesIO(preview)).size[0] > 0


def test_pack_variants_produce_distinct_tiles():
    zip_bytes, _ = build_asset_pack(
        [(None, _photo())], PackSettings(grid=32, seam="random", variants=2, extended=True)
    )
    archive = zipfile.ZipFile(io.BytesIO(zip_bytes))
    names = [n for n in archive.namelist()
             if n.startswith("extras/tiles/") and n.endswith("_32x32.png")]
    assert names == [
        "extras/tiles/tile_01_v1_32x32.png",
        "extras/tiles/tile_01_v2_32x32.png",
    ]
    first = np.asarray(Image.open(io.BytesIO(archive.read(names[0]))))
    second = np.asarray(Image.open(io.BytesIO(archive.read(names[1]))))
    assert not np.array_equal(first, second)
    manifest = json.loads(archive.read("extras/manifest.json"))
    assert manifest["variants"] == 2


def test_autotile_variants_multiply_tile_count():
    zip_bytes, _ = build_asset_pack(
        [(None, _photo(seed=1)), (None, _photo(seed=2))],
        PackSettings(grid=32, seam="off", autotile=True, variants=2, extended=True),
    )
    archive = zipfile.ZipFile(io.BytesIO(zip_bytes))
    names = [n for n in archive.namelist()
             if n.startswith("extras/tiles/blob_") and n.endswith("_32x32.png")]
    assert len(names) == 32
    meta = json.loads(archive.read("autotile.json"))
    assert meta["variants"] == 2 and len(meta["tiles"]) == 32


def test_simple_sprite_has_no_maps_until_extended():
    simple, _ = build_sprite_bundle(_object_photo(), SpriteSettings(grid=32))
    names = zipfile.ZipFile(io.BytesIO(simple)).namelist()
    assert "sprite.json" in names
    assert not any("normal" in name for name in names)
    assert not any(name.startswith("extras/") for name in names)
    extended, _ = build_sprite_bundle(
        _object_photo(), SpriteSettings(grid=32, extended=True)
    )
    names = zipfile.ZipFile(io.BytesIO(extended)).namelist()
    assert "extras/maps/sprite_normal.png" in names
