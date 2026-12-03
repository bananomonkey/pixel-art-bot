"""Готовые ассеты: спрайт из фото и спрайт-лист из анимации.

Модуль собирает ZIP-архивы, которые сразу открываются в Aseprite, Tiled,
Unity и Godot: нативные PNG, увеличения, PBR-карты, палитра и метаданные.
Всё считается в памяти, без сети и без нейросетей.
"""

import io
import json
import math
import zipfile
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from .pack import PackSettings, _gpl, _hex, _palette_json, build_asset_pack
from .palettes import FIXED_PALETTES, PALETTE_LABELS
from .pixelart import (
    PALETTE_METHODS,
    DITHER_LABELS,
    decode_source,
    extract_animation,
    make_pixel_art,
    pbr_maps,
    render_pack_tile,
    shared_palette_from_grids,
)
from .seams import SEAM_MODES

SPRITE_SCALES: tuple[int, ...] = (1, 2, 4, 8)


@dataclass
class SpriteSettings:
    """Настройки спрайта: сетка, палитра, обводка, экспортные масштабы."""

    grid: int = 64
    palette: str = "auto"
    palette_method: str = "kmeans"
    dither: str = "off"
    outline: str = "dark"  # off | dark | volume
    padding: int = 8
    scales: tuple[int, ...] = SPRITE_SCALES
    extended: bool = False  # extras/: PBR-карты и палитра

    def palette_label(self) -> str:
        if self.palette == "auto":
            return "Авто"
        return PALETTE_LABELS.get(self.palette, self.palette)

    def dither_label(self) -> str:
        return DITHER_LABELS.get(self.dither, self.dither)


@dataclass
class SheetSettings:
    """Настройки спрайт-листа."""

    grid: int = 64
    palette: str = "auto"
    palette_method: str = "kmeans"
    dither: str = "off"
    max_frames: int = 24
    layout: str = "horizontal"  # horizontal | grid
    cut_bg: bool = False

    def palette_label(self) -> str:
        if self.palette == "auto":
            return "Авто (общая)"
        return PALETTE_LABELS.get(self.palette, self.palette)


def _png(arr: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(arr).save(buffer, "PNG", optimize=True)
    return buffer.getvalue()


def _checker_preview(rgba: np.ndarray, scale: int = 4) -> Image.Image:
    """Превью спрайта на шахматке, чтобы видеть прозрачность."""
    up = np.kron(rgba, np.ones((scale, scale, 1), dtype=np.uint8))
    cell = max(4, scale * 2)
    yy, xx = np.mgrid[0 : up.shape[0], 0 : up.shape[1]]
    checker = np.where((((yy // cell) + (xx // cell)) % 2)[..., None] == 0, 210, 245)
    canvas = np.dstack([checker, checker, checker]).astype(np.uint8)
    alpha = up[..., 3:4].astype(np.float64) / 255.0
    canvas = (up[..., :3] * alpha + canvas * (1 - alpha)).astype(np.uint8)
    # рамка вокруг содержимого
    image = Image.fromarray(canvas, "RGB")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width - 1, image.height - 1), outline=(80, 80, 80))
    return image


def _palette_for(tiles: list[np.ndarray], palette: str, method: str, custom: tuple | None) -> tuple:
    if palette == "custom":
        if not custom:
            raise ValueError("своя палитра не задана")
        return custom
    if palette != "auto":
        return FIXED_PALETTES[palette]
    pixels = []
    for tile in tiles:
        rgb = tile[..., :3]
        if tile.shape[-1] == 4:
            mask = tile[..., 3] >= 64
            if mask.any():
                rgb = rgb[mask]
        pixels.append(rgb.reshape(-1, 3))
    return shared_palette_from_grids([np.concatenate(pixels, axis=0)], 32, method)


def build_sprite_bundle(
    data: bytes,
    settings: SpriteSettings | None = None,
    custom_palette: tuple | None = None,
) -> tuple[bytes, bytes]:
    """Один спрайт: вырезать фон, пикселизировать, отдать ZIP + превью."""
    settings = settings or SpriteSettings()
    if settings.grid not in (16, 32, 64, 128):
        settings = SpriteSettings(**{**settings.__dict__, "grid": 64})
    if settings.palette_method not in PALETTE_METHODS:
        settings = SpriteSettings(**{**settings.__dict__, "palette_method": "kmeans"})

    img = decode_source(data, keep_alpha=False).convert("RGB")
    rgb, solid = make_pixel_art(
        img,
        pixel_size="custom",
        custom_grid=settings.grid,
        palette=settings.palette,
        palette_method=settings.palette_method,
        n_colors=32,
        dither=settings.dither,
        palette_colors=custom_palette,
        cut_bg=True,
        crop_object=True,
        padding=settings.padding,
        outline=settings.outline,
        return_grid=True,
    )
    rgba = np.dstack([rgb, np.where(solid, 255, 0).astype(np.uint8)])
    if rgba.shape[0] < 2 or rgba.shape[1] < 2:
        raise ValueError("не удалось выделить объект")

    # палитра уже применена; для архива берём реально использованные цвета
    visible = rgb[solid] if solid.any() else rgb.reshape(-1, 3)
    used = sorted({tuple(int(v) for v in px) for px in visible})
    palette = tuple(used) or ((0, 0, 0),)
    maps = pbr_maps(rgb)

    entries = {}
    for scale in settings.scales:
        up = np.kron(rgba, np.ones((scale, scale, 1), dtype=np.uint8))
        name = f"sprite_{rgba.shape[1]}x{rgba.shape[0]}" + (f"@{scale}x" if scale > 1 else "") + ".png"
        entries[name] = _png(up)

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, payload in entries.items():
            archive.writestr(name, payload)
        if settings.extended:
            for map_name, map_arr in maps.items():
                archive.writestr(f"extras/maps/sprite_{map_name}.png", _png(map_arr))
            archive.writestr("extras/palette.gpl", _gpl(palette, "asset-forge-sprite"))
            archive.writestr("extras/palette.hex", _hex(palette))
            archive.writestr("extras/palette.json", _palette_json(palette))
        manifest = {
            "format": "asset-forge/sprite",
            "version": 1,
            "width": int(rgba.shape[1]),
            "height": int(rgba.shape[0]),
            "grid": settings.grid,
            "pivot": [0.5, 0.5],
            "scales": list(settings.scales),
            "outline": settings.outline,
            "palette_mode": settings.palette,
            "palette_method": settings.palette_method,
            "dither": settings.dither,
            "extended": settings.extended,
            "palette": [f"#{r:02X}{g:02X}{b:02X}" for r, g, b in palette],
            "files": list(entries)
            + (["extras/maps/sprite_" + name + ".png" for name in maps]
               if settings.extended else []),
        }
        archive.writestr("sprite.json", json.dumps(manifest, ensure_ascii=False, indent=1))
        archive.writestr(
            "README.txt",
            "Asset Forge sprite\n"
            "sprite_<w>x<h>.png — native RGBA, @2x/@4x/@8x — NEAREST upscales.\n"
            "sprite.json — pivot, scales, palette.\n"
            + ("extras/maps/ — normal/height/roughness/ao; extras/palette.*\n"
               if settings.extended else
               "Advanced PBR maps are off; enable extended in /packset.\n"),
        )

    preview = _checker_preview(rgba, scale=max(1, 512 // max(rgba.shape[:2])))
    preview_buffer = io.BytesIO()
    preview.save(preview_buffer, "PNG", optimize=True)
    return buffer.getvalue(), preview_buffer.getvalue()


def _frame_cell(frame: Image.Image, grid: int, cut_bg: bool) -> np.ndarray:
    """Кадр -> квадратная сетка RGBA (прозрачный фон по краям)."""
    img = frame.convert("RGB")
    alpha = np.full((img.height, img.width), 255, dtype=np.uint8)
    if cut_bg:
        from .pixelart import _background_mask

        arr = np.asarray(img, dtype=np.float64)
        mask, _share = _background_mask(arr)
        if mask.any():
            alpha = np.where(mask, 0, 255).astype(np.uint8)
    rgba = np.dstack([np.asarray(img), alpha])
    # вписываем в квадрат с сохранением пропорций, поля прозрачные
    scale = min(grid / rgba.shape[1], grid / rgba.shape[0])
    new_w = max(1, round(rgba.shape[1] * scale))
    new_h = max(1, round(rgba.shape[0] * scale))
    small = np.asarray(
        Image.fromarray(rgba, "RGBA").resize((new_w, new_h), Image.Resampling.BOX),
        dtype=np.uint8,
    )
    out = np.zeros((grid, grid, 4), dtype=np.uint8)
    top = (grid - new_h) // 2
    left = (grid - new_w) // 2
    out[top : top + new_h, left : left + new_w] = small
    return out


def build_spritesheet_bundle(
    data: bytes,
    settings: SheetSettings | None = None,
    custom_palette: tuple | None = None,
) -> tuple[bytes, bytes]:
    """GIF/MP4 -> спрайт-лист PNG + JSON-метаданные + превью."""
    settings = settings or SheetSettings()
    frames, durations = extract_animation(data, settings.max_frames)
    if not frames:
        raise ValueError("кадры не найдены")
    if settings.grid not in (16, 32, 64, 128):
        settings = SheetSettings(**{**settings.__dict__, "grid": 64})

    cells = [_frame_cell(frame, settings.grid, settings.cut_bg) for frame in frames]
    if settings.palette == "custom" and not custom_palette:
        raise ValueError("своя палитра не задана")
    if settings.palette == "custom":
        palette = custom_palette
    elif settings.palette != "auto":
        palette = FIXED_PALETTES[settings.palette]
    else:
        flat = [c[..., :3] for c in cells]
        palette = shared_palette_from_grids(flat, 32, settings.palette_method)

    rendered = [render_pack_tile(cell, palette, settings.dither) for cell in cells]
    count = len(rendered)
    if settings.layout == "grid":
        columns = max(1, math.ceil(math.sqrt(count)))
        rows = math.ceil(count / columns)
    else:
        columns, rows = count, 1
    cell = settings.grid
    sheet = np.zeros((rows * cell, columns * cell, 4), dtype=np.uint8)
    frame_meta = []
    for index, tile in enumerate(rendered):
        row, col = divmod(index, columns)
        if tile.shape[-1] == 3:
            alpha = np.full(tile.shape[:2] + (1,), 255, dtype=np.uint8)
            tile = np.dstack([tile, alpha])
        x, y = col * cell, row * cell
        sheet[y : y + cell, x : x + cell] = tile
        frame_meta.append(
            {
                "name": f"frame_{index:02d}",
                "frame": {"x": x, "y": y, "w": cell, "h": cell},
                "duration": int(durations[index]) if index < len(durations) else 100,
            }
        )

    sheet_png = _png(sheet)
    # увеличенное превью только целиком, с ограничением по стороне
    preview_scale = max(1, min(4, 1024 // max(sheet.shape[:2])))
    preview = _checker_preview(sheet, scale=preview_scale)

    manifest = {
        "format": "asset-forge/spritesheet",
        "version": 1,
        "grid": cell,
        "layout": settings.layout,
        "columns": columns,
        "rows": rows,
        "frames": frame_meta,
        "meta": {
            "size": {"w": columns * cell, "h": rows * cell},
            "scale": "1",
        },
    }
    atlas = {
        "frames": {
            item["name"]: {
                "frame": item["frame"],
                "sourceSize": {"w": cell, "h": cell},
                "duration": item["duration"],
            }
            for item in frame_meta
        },
        "meta": {
            "app": "asset-forge-bot",
            "version": "1",
            "image": "sheet.png",
            "format": "RGBA8888",
            "size": {"w": columns * cell, "h": rows * cell},
            "scale": "1",
        },
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("sheet.png", sheet_png)
        archive.writestr("sheet@2x.png", _png(np.kron(sheet, np.ones((2, 2, 1), dtype=np.uint8))))
        archive.writestr("sheet.json", json.dumps(manifest, ensure_ascii=False, indent=1))
        archive.writestr("atlas.json", json.dumps(atlas, ensure_ascii=False, indent=1))
        archive.writestr("palette.gpl", _gpl(palette, "asset-forge-sheet"))
        archive.writestr("palette.hex", _hex(palette))
        archive.writestr("palette.json", _palette_json(palette))
        archive.writestr(
            "README.txt",
            "Asset Forge spritesheet\n"
            f"{count} frames, {columns}x{rows} cells of {cell}x{cell}px.\n"
            "sheet.json (Aseprite-like), atlas.json (Phaser/TexturePacker-like),\n"
            "sheet.png native, sheet@2x.png NEAREST 2x, palette.*\n",
        )
    preview_buffer = io.BytesIO()
    preview.save(preview_buffer, "PNG", optimize=True)
    return buffer.getvalue(), preview_buffer.getvalue()


def build_quick_asset(
    source: bytes,
    *,
    grid: int = 64,
    seam: str = "auto",
    palette: str = "auto",
    palette_method: str = "kmeans",
    dither: str = "off",
    variants: int = 1,
    extended: bool = False,
) -> tuple[bytes, bytes]:
    """Один тап: одно фото -> готовый ассет-пак с картами и палитрой."""
    if seam not in SEAM_MODES:
        seam = "auto"
    settings = PackSettings(
        grid=grid,
        seam=seam,
        palette=palette,
        palette_method=palette_method,
        dither=dither,
        variants=variants,
        extended=extended,
    )
    return build_asset_pack([(None, source)], settings)
