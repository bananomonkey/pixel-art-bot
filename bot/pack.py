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
import zlib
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
PACK_VARIANTS: tuple[int, ...] = (1, 2, 3, 4)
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
    variants: int = 1  # 1..4 — сколько случайных кропов каждого исходника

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
    return {"index": bits, "bits": bit_string, "flags": flags, "order": list(names)}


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


def _variant_crop(img: Image.Image, seed: int, variant: int, total: int) -> Image.Image:
    """Квадратный кроп: центр для одного варианта, случайное окно для 2–4."""
    if total <= 1:
        return square_crop(img)
    side = min(img.size)
    rng = np.random.default_rng(seed + variant * 1_000_003)
    max_left = max(0, img.width - side)
    max_top = max(0, img.height - side)
    left = int(rng.integers(0, max_left + 1)) if max_left else 0
    top = int(rng.integers(0, max_top + 1)) if max_top else 0
    cropped = img.crop((left, top, left + side, top + side))
    # даже у квадратного исходника не остаётся «нулевого» варианта:
    # циклический сдвиг меняет композицию, не меняя текстуру
    arr = np.asarray(cropped)
    dy = int(rng.integers(1, side)) if side > 1 else 0
    dx = int(rng.integers(1, side)) if side > 1 else 0
    return Image.fromarray(np.roll(arr, (dy, dx), axis=(0, 1)))


def build_asset_pack(
    sources: list[tuple[str | None, bytes]],
    settings: PackSettings,
    custom_palette: tuple | None = None,
) -> tuple[bytes, bytes]:
    """Собрать пак: (zip_bytes, preview_png_bytes).

    На тайл: decode (альфа сохраняется) -> кроп 1:1 (центр или случайное окно)
    -> resize до сетки -> бесшовность -> общая палитра -> дизеринг -> PNG
    нативного размера + normal/height/roughness/ao. При variants > 1 каждый
    исходник даёт несколько вариантов, чтобы карта не повторялась.
    """
    if settings.palette == "custom" and not custom_palette:
        raise ValueError("своя палитра не задана")
    if settings.seam not in SEAM_MODES:
        raise ValueError(f"неизвестный режим бесшовности: {settings.seam}")
    if settings.palette_method not in PALETTE_METHODS:
        settings = PackSettings(**{**settings.__dict__, "palette_method": "kmeans"})
    variants = max(1, min(4, int(settings.variants or 1)))

    decoded: list[tuple[str | None, Image.Image, int]] = []
    for name, data in sources:
        img = decode_source(data, keep_alpha=True)
        seed = zlib.crc32(np.asarray(img).tobytes())
        decoded.append((name, img, seed))

    raw_items: list[dict] = []
    for source_index, (name, img, seed) in enumerate(decoded):
        for variant in range(1, variants + 1):
            cropped = _variant_crop(img, seed, variant, variants).resize(
                (settings.grid, settings.grid), Image.Resampling.BOX
            )
            arr = np.asarray(cropped, dtype=np.float64)
            has_alpha = arr.shape[-1] == 4
            before = seam_score(arr)
            rgb = make_seamless(arr[..., :3], settings.seam)
            if has_alpha:
                arr = np.dstack([np.clip(rgb, 0, 255), arr[..., 3]])
            else:
                arr = np.clip(rgb, 0, 255)
            raw_items.append(
                {
                    "name": name,
                    "source_index": source_index + 1,
                    "variant": variant,
                    "arr": arr.astype(np.uint8),
                    "seam_before": before,
                }
            )

    raw_tiles = [item["arr"] for item in raw_items]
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

    autotile = settings.autotile and len(decoded) == 2
    records: list[dict] = []
    if autotile:
        for variant in range(1, variants + 1):
            pair = [item for item in raw_items if item["variant"] == variant]
            if len(pair) < 2:
                continue
            raw = build_autotile_set(
                pair[0]["arr"][..., :3],
                pair[1]["arr"][..., :3],
                style=settings.autotile_style,
            )
            before = (pair[0]["seam_before"] + pair[1]["seam_before"]) / 2
            for bits, tile in enumerate(raw):
                stem = "blob_" + "".join(
                    "1" if bits >> bit & 1 else "0" for bit in range(4)
                )
                if variants > 1:
                    stem += f"_v{variant}"
                records.append(
                    {
                        "stem": stem,
                        "name": stem,
                        "tile": tile,
                        "variant": variant,
                        "seam_before": before,
                        "autotile": autotile_metadata(bits, settings.autotile_style),
                    }
                )
    else:
        for item in raw_items:
            stem = _safe_stem(item["name"], item["source_index"])
            if variants > 1:
                stem += f"_v{item['variant']}"
            records.append(
                {
                    "stem": stem,
                    "name": stem,
                    "tile": item["arr"],
                    "variant": item["variant"],
                    "seam_before": item["seam_before"],
                    "autotile": None,
                }
            )

    for record in records:
        record["rendered"] = render_pack_tile(record["tile"], palette, settings.dither)
        record["seam_after"] = seam_score(record["rendered"])
    tiles = [record["rendered"] for record in records]

    counts: dict[str, int] = {}
    entries: list[dict] = []
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for record in records:
            base = record["stem"]
            number = counts.get(base, 0) + 1
            counts[base] = number
            stem = base if number == 1 else f"{base}_{number}"
            base_name = f"{stem}_{settings.grid}x{settings.grid}.png"
            tile = record["rendered"]
            archive.writestr(base_name, _png_bytes(tile))
            rgb_tile = tile[..., :3]
            maps = pbr_maps(rgb_tile)
            map_names = {}
            for map_name, map_arr in maps.items():
                file_name = f"{stem}_{map_name}.png"
                archive.writestr(file_name, _png_bytes(map_arr))
                map_names[map_name] = file_name
            cmap = Image.fromarray(rgb_tile, "RGB").resize((4, 4), Image.Resampling.BOX)
            cmap_buf = io.BytesIO()
            cmap.save(cmap_buf, "PNG", optimize=True)
            archive.writestr(f"{stem}_4x4.png", cmap_buf.getvalue())
            entries.append(
                {
                    "name": stem,
                    "base": base_name,
                    "variant": record["variant"],
                    "maps": map_names,
                    "color_4x4": f"{stem}_4x4.png",
                    "seam_score_before": round(record["seam_before"], 5),
                    "seam_score_after": round(record["seam_after"], 5),
                    **({"autotile": record["autotile"]} if record["autotile"] else {}),
                }
            )

        archive.writestr("palette.gpl", _gpl(palette))
        archive.writestr("palette.hex", _hex(palette))
        archive.writestr("palette.json", _palette_json(palette))
        archive.writestr("tileset.tiled.json", _tiled_tileset(entries, settings.grid))
        if autotile:
            first_variant = [
                record["rendered"] for record in records if record["variant"] == 1
            ]
            autotile_map = _autotile_preview(
                first_variant, settings.grid, settings.autotile_style
            )
            map_buffer = io.BytesIO()
            autotile_map.save(map_buffer, "PNG", optimize=True)
            archive.writestr("autotile_map.png", map_buffer.getvalue())
            archive.writestr(
                "autotile.json",
                json.dumps(
                    {
                        "style": settings.autotile_style,
                        "order": list(
                            AUTOTILE_CORNERS
                            if settings.autotile_style == "corner"
                            else AUTOTILE_EDGES
                        ),
                        "rule": "bits: 1 = край/угол относится ко второму материалу",
                        "variants": variants,
                        "map": "autotile_map.png (вариант 1)",
                        "tiles": [
                            {
                                **record["autotile"],
                                "variant": record["variant"],
                                "file": entry["base"],
                            }
                            for record, entry in zip(records, entries)
                            if record["autotile"]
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
            "variants": variants,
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
            f"variants: {variants}\n"
            "files: <tile>_<grid>.png, <tile>_normal.png, <tile>_height.png,\n"
            "       <tile>_roughness.png, <tile>_ao.png, <tile>_4x4.png\n"
            "also: palette.gpl/.hex/.json, tileset.tiled.json, manifest.json\n",
        )

    preview = (
        _autotile_preview(
            [record["rendered"] for record in records if record["variant"] == 1],
            settings.grid,
            settings.autotile_style,
        )
        if autotile
        else mosaic_sheet(tiles)
    )
    preview_buffer = io.BytesIO()
    preview.save(preview_buffer, "PNG", optimize=True)
    return buffer.getvalue(), preview_buffer.getvalue()
