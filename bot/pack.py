"""Ассет-паки: фото -> игровые бесшовные тайлы и полный набор карт.

Пакетный режим: фото собираются в память, затем ``build_asset_pack`` делает
ZIP с тайлами нативного размера, PBR-картами, палитрой и метаданными для
движков. Технологии бесшовности — в ``bot/seams.py``.

Всё в памяти процесса; сессии пользователей истекают по TTL (по умолчанию
сутки), чтобы незавершённые паки не занимали RAM вечно.
"""

import io
import json
import re
import time
import zipfile
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .config import ASSET_MAX_PHOTOS, PACK_SESSION_TTL_SECONDS
from .palettes import FIXED_PALETTES, PALETTE_LABELS
from .pixelart import (
    DITHER_LABELS,
    PALETTE_METHODS,
    build_autotile_set,
    contact_sheet,
    decode_source,
    make_seamless,
    mosaic_sheet,
    pbr_maps,
    render_pack_tile,
    shared_palette_from_grids,
    square_crop,
)
from .seams import SEAM_LABELS, SEAM_MODES, seam_score

MAX_PACK_PHOTOS = ASSET_MAX_PHOTOS
PACK_GRIDS: tuple[int, ...] = (16, 32, 64, 128)
PACK_COLORS = 32

# user_id -> [(имя, байты)]; touched_at нужен для TTL-очистки
sessions: dict[int, list[tuple[str | None, bytes]]] = {}
_touched_at: dict[int, float] = {}


@dataclass
class PackSettings:
    """Настройки ассет-пака; сохраняются на пользователя (PerUserStore)."""

    grid: int = 64
    seam: str = "auto"
    palette: str = "auto"
    palette_method: str = "kmeans"
    dither: str = "off"
    autotile: bool = False
    autotile_style: str = "corner"  # corner | edge

    def palette_label(self) -> str:
        if self.palette == "auto":
            return f"Авто (общая, {PACK_COLORS} цветов)"
        if self.palette == "custom":
            return "Свои"
        return PALETTE_LABELS.get(self.palette, self.palette)

    def dither_label(self) -> str:
        return DITHER_LABELS.get(self.dither, self.dither)

    def seam_label(self) -> str:
        return SEAM_LABELS.get(self.seam, self.seam)


def add_photo(user_id: int, data: bytes, name: str | None = None) -> int | None:
    """Добавить фото в сессию; None — достигнут лимит."""
    bucket = sessions.setdefault(user_id, [])
    if len(bucket) >= MAX_PACK_PHOTOS:
        return None
    bucket.append((name, data))
    _touched_at[user_id] = time.monotonic()
    return len(bucket)


def pop_photos(user_id: int) -> list[tuple[str | None, bytes]]:
    """Забрать и закрыть сессию."""
    _touched_at.pop(user_id, None)
    return sessions.pop(user_id, [])


def purge_pack_sessions(now: float | None = None, ttl: float = PACK_SESSION_TTL_SECONDS) -> int:
    """Удалить незавершённые сессии старше TTL; вернуть количество."""
    now = time.monotonic() if now is None else now
    expired = [uid for uid, ts in _touched_at.items() if now - ts > ttl]
    for uid in expired:
        sessions.pop(uid, None)
        _touched_at.pop(uid, None)
    return len(expired)


def _safe_stem(name: str | None, index: int) -> str:
    """Имя тайла: из имени файла (если было) или tile_NN; без дублей."""
    stem = ""
    if name:
        stem = re.sub(r"[^a-z0-9_-]+", "_", name.rsplit(".", 1)[0].lower()).strip("_")[:32]
    return stem or f"tile_{index:02d}"


def _png_bytes(arr: np.ndarray) -> bytes:
    """PNG из RGB/RGBA-тайла или одноканальной карты (L)."""
    buffer = io.BytesIO()
    Image.fromarray(arr).save(buffer, "PNG", optimize=True)
    return buffer.getvalue()


def _palette_json(palette: tuple) -> str:
    return json.dumps(
        {"colors": [f"#{r:02X}{g:02X}{b:02X}" for r, g, b in palette]},
        ensure_ascii=False,
    )


def _gpl(palette: tuple, name: str = "asset-forge") -> str:
    return "GIMP Palette\nName: " + name + "\nColumns: 3\n#\n" + "\n".join(
        f"{r:3d} {g:3d} {b:3d}\t#{r:02X}{g:02X}{b:02X}" for r, g, b in palette
    )


def _hex(palette: tuple) -> str:
    return "\n".join(f"{r:02X}{g:02X}{b:02X}" for r, g, b in palette) + "\n"


def _tiled_tileset(entries: list[dict], grid: int) -> str:
    """Tiled JSON (image collection) — тайлсет открывается в Tiled сразу."""
    return json.dumps(
        {
            "type": "tileset",
            "name": "asset-forge-pack",
            "tilewidth": grid,
            "tileheight": grid,
            "tilecount": len(entries),
            "columns": 0,
            "imagecollection": {
                "images": [
                    {
                        "id": index,
                        "image": entry["base"],
                        "width": grid,
                        "height": grid,
                    }
                    for index, entry in enumerate(entries)
                ]
            },
        },
        ensure_ascii=False,
        indent=1,
    )


def build_asset_pack(
    sources: list[tuple[str | None, bytes]],
    settings: PackSettings,
    custom_palette: tuple | None = None,
) -> tuple[bytes, bytes]:
    """Собрать пак: (zip_bytes, preview_png_bytes).

    На тайл: decode (альфа сохраняется) -> квадратный кроп 1:1 -> resize до
    сетки -> бесшовность (до квантизации/дизеринга) -> общая палитра ->
    тайловый дизеринг -> PNG нативного размера + normal/height/roughness/ao.
    """
    if settings.palette == "custom" and not custom_palette:
        raise ValueError("своя палитра не задана")
    if settings.seam not in SEAM_MODES:
        raise ValueError(f"неизвестный режим бесшовности: {settings.seam}")
    if settings.palette_method not in PALETTE_METHODS:
        settings = PackSettings(**{**settings.__dict__, "palette_method": "kmeans"})

    raw_tiles: list[np.ndarray] = []
    scores: list[float] = []
    for _name, data in sources:
        img = square_crop(decode_source(data, keep_alpha=True)).resize(
            (settings.grid, settings.grid), Image.Resampling.BOX
        )
        arr = np.asarray(img, dtype=np.float64)
        has_alpha = arr.shape[-1] == 4
        rgb = make_seamless(arr[..., :3], settings.seam)
        if has_alpha:
            arr = np.dstack([np.clip(rgb, 0, 255), arr[..., 3]])
        else:
            arr = np.clip(rgb, 0, 255)
        raw_tiles.append(arr.astype(np.uint8))
        scores.append(seam_score(arr))

    # общая палитра по видимым пикселям: прозрачные не должны «белить» цвета
    visible = []
    for tile in raw_tiles:
        rgb = tile[..., :3]
        if tile.shape[-1] == 4:
            mask = tile[..., 3] >= 64
            if mask.any():
                rgb = rgb[mask]
        visible.append(rgb.reshape(-1, 3))
    palette_pixels = np.concatenate(visible, axis=0)
    if settings.palette == "auto":
        palette = shared_palette_from_grids(
            [palette_pixels], PACK_COLORS, settings.palette_method
        )
    elif settings.palette == "custom":
        palette = custom_palette
    else:
        palette = FIXED_PALETTES[settings.palette]

    autotile = settings.autotile and len(raw_tiles) == 2
    if autotile:
        raw = build_autotile_set(
            raw_tiles[0][..., :3], raw_tiles[1][..., :3], style=settings.autotile_style
        )
        stems = [f"blob_{bits:04b}" for bits in range(16)]
        tiles = [render_pack_tile(tile, palette, settings.dither) for tile in raw]
        tile_scores = [seam_score(tile) for tile in tiles]
    else:
        stems = []
        tiles = []
        tile_scores = []
        for index, tile in enumerate(raw_tiles):
            stems.append(_safe_stem(sources[index][0], index + 1))
            rendered = render_pack_tile(tile, palette, settings.dither)
            tiles.append(rendered)
            tile_scores.append(seam_score(rendered))

    counts: dict[str, int] = {}
    entries: list[dict] = []
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for index, tile in enumerate(tiles):
            base = stems[index]
            number = counts.get(base, 0) + 1
            counts[base] = number
            stem = base if number == 1 else f"{base}_{number}"
            base_name = f"{stem}_{settings.grid}x{settings.grid}.png"
            archive.writestr(base_name, _png_bytes(tile))
            rgb_tile = tile[..., :3]
            maps = pbr_maps(rgb_tile)
            map_names = {}
            for map_name, map_arr in maps.items():
                file_name = f"{stem}_{map_name}.png"
                archive.writestr(file_name, _png_bytes(map_arr))
                map_names[map_name] = file_name
            # сверхсжатая версия 4×4 — миникарты и дальние LOD
            cmap = Image.fromarray(rgb_tile, "RGB").resize((4, 4), Image.Resampling.BOX)
            cmap_buf = io.BytesIO()
            cmap.save(cmap_buf, "PNG", optimize=True)
            archive.writestr(f"{stem}_4x4.png", cmap_buf.getvalue())
            entries.append(
                {
                    "name": stem,
                    "base": base_name,
                    "maps": map_names,
                    "color_4x4": f"{stem}_4x4.png",
                    "seam_score_before": round(scores[index] if not autotile else scores[0], 5),
                    "seam_score_after": round(tile_scores[index], 5),
                }
            )

        archive.writestr("palette.gpl", _gpl(palette))
        archive.writestr("palette.hex", _hex(palette))
        archive.writestr("palette.json", _palette_json(palette))
        archive.writestr("tileset.tiled.json", _tiled_tileset(entries, settings.grid))
        manifest = {
            "format": "asset-forge/pack",
            "version": 1,
            "grid": settings.grid,
            "seam": settings.seam,
            "seam_label": settings.seam_label(),
            "palette": settings.palette,
            "palette_method": settings.palette_method,
            "dither": settings.dither,
            "autotile": bool(autotile),
            "autotile_style": settings.autotile_style if autotile else None,
            "tiles": entries,
        }
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=1))
        archive.writestr(
            "README.txt",
            "Asset Forge pack\n"
            f"grid: {settings.grid}x{settings.grid}\n"
            f"seam: {settings.seam}\n"
            "files: <tile>_<grid>.png, <tile>_normal.png, <tile>_height.png,\n"
            "       <tile>_roughness.png, <tile>_ao.png, <tile>_4x4.png\n"
            "also: palette.gpl/.hex/.json, tileset.tiled.json, manifest.json\n",
        )

    # превью: каждый тайл мозаикой 3×3 (стыки видно сразу); авто-тайлы отдельно
    preview = (
        contact_sheet(
            [np.where(t[..., 3:4] >= 128, t[..., :3], 255).astype(np.uint8) if t.shape[-1] == 4 else t for t in tiles],
            scale=max(1, 512 // settings.grid),
        )
        if autotile
        else mosaic_sheet(tiles)
    )
    preview_buffer = io.BytesIO()
    preview.save(preview_buffer, "PNG", optimize=True)
    return buffer.getvalue(), preview_buffer.getvalue()
