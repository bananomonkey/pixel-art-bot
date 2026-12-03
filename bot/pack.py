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


AUTOTILE_CORNERS = ("TL", "TR", "BL", "BR")
AUTOTILE_EDGES = ("top", "right", "bottom", "left")


def autotile_metadata(bits: int, style: str = "corner") -> dict:
    """Описание одного из 16 переходов: биты и человекочитаемые стороны."""
    names = AUTOTILE_CORNERS if style == "corner" else AUTOTILE_EDGES
    flags = {name: bool(bits >> index & 1) for index, name in enumerate(names)}
    bit_string = "".join("1" if flags[name] else "0" for name in names)
    return {"bits": bit_string, "flags": flags, "order": list(names)}


def _autotile_preview(tiles: list[np.ndarray], grid: int, style: str = "corner") -> Image.Image:
    """Карта 4×4 с подписями битов — сразу видно, где угловые переходы."""
    scale = max(1, 512 // (grid * 4))
    cell = grid * scale
    gap = 6
    sheet = Image.new("RGB", (4 * cell + 5 * gap, 4 * cell + 5 * gap), (245, 245, 245))
    from PIL import ImageDraw, ImageFont

    font = ImageFont.load_default(size=max(9, cell // 7))
    for index, tile in enumerate(tiles[:16]):
        row, col = divmod(index, 4)
        rgb = tile[..., :3]
        if tile.shape[-1] == 4:
            rgb = np.where(tile[..., 3:4] >= 128, rgb, 255)
        up = np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1)
        piece = Image.fromarray(up.astype(np.uint8), "RGB")
        x, y = gap + col * (cell + gap), gap + row * (cell + gap)
        sheet.paste(piece, (x, y))
        draw = ImageDraw.Draw(sheet)
        meta = autotile_metadata(index, style)
        active = [name for name, on in meta["flags"].items() if on]
        short = {"top": "T", "right": "R", "bottom": "B", "left": "L"}
        label = "+".join(short.get(name, name) for name in active) or "none"
        if len(active) == 4:
            label = "all"
        box = draw.textbbox((0, 0), label, font=font)
        width, height = box[2] - box[0], box[3] - box[1]
        draw.rectangle((x, y, x + width + 4, y + height + 4), fill=(20, 20, 20))
        draw.text((x + 2, y + 2), label, fill=(255, 255, 255), font=font)
    return sheet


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
        # имя файла = биты в том же порядке, что и autotile.json (TL TR BL BR)
        stems = [
            "blob_" + "".join("1" if bits >> bit & 1 else "0" for bit in range(4))
            for bits in range(16)
        ]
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
                    **(
                        {"autotile": autotile_metadata(index, settings.autotile_style)}
                        if autotile
                        else {}
                    ),
                }
            )

        archive.writestr("palette.gpl", _gpl(palette))
        archive.writestr("palette.hex", _hex(palette))
        archive.writestr("palette.json", _palette_json(palette))
        archive.writestr("tileset.tiled.json", _tiled_tileset(entries, settings.grid))
        if autotile:
            autotile_map = _autotile_preview(tiles, settings.grid, settings.autotile_style)
            map_buffer = io.BytesIO()
            autotile_map.save(map_buffer, "PNG", optimize=True)
            archive.writestr("autotile_map.png", map_buffer.getvalue())
            archive.writestr(
                "autotile.json",
                json.dumps(
                    {
                        "style": settings.autotile_style,
                        "order": list(AUTOTILE_CORNERS if settings.autotile_style == "corner" else AUTOTILE_EDGES),
                        "rule": "bits: 1 = край/угол относится ко второму материалу",
                        "tiles": [
                            {
                                "index": index,
                                **autotile_metadata(index, settings.autotile_style),
                                "file": f"{stems[index]}_{settings.grid}x{settings.grid}.png",
                            }
                            for index in range(16)
                        ],
                    },
                    ensure_ascii=False,
                    indent=1,
                ),
            )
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
        _autotile_preview(tiles, settings.grid, settings.autotile_style)
        if autotile
        else mosaic_sheet(tiles)
    )
    preview_buffer = io.BytesIO()
    preview.save(preview_buffer, "PNG", optimize=True)
    return buffer.getvalue(), preview_buffer.getvalue()
