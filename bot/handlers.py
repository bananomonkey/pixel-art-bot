"""Хэндлеры aiogram 3.x: фото/GIF -> игровые ассеты, спрайты и тайлы.

Сценарий по умолчанию: пришло фото -> превью с кнопками, один тап по
«Собрать ассет» отдаёт ZIP с бесшовным атласом и TSX/JSON для Tiled и
NotTiled. PBR-карты, палитра и отдельные тайлы — в extras/ по кнопке
«Расширенный». Режимы «Быстрый ассет», «Спрайт» и «Спрайт-лист» собирают
архив сразу после присланного файла. Всё в памяти, на диск не пишется.
"""

import asyncio
import io
import logging
import random
import time
import zipfile

from collections import OrderedDict
from dataclasses import replace

from aiogram import Bot, F, Router
from aiogram.dispatcher.event.bases import SkipHandler
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import Command, CommandObject, CommandStart
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    ErrorEvent,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InputMediaPhoto,
    Message,
)

from .admin import (
    cancel_admin_flow,
    chats,
    is_banned,
    record_photo,
    register_admin_handlers,
)
from .assets import (
    SheetSettings,
    SpriteSettings,
    build_quick_asset,
    build_sprite_bundle,
    build_spritesheet_bundle,
)
from .config import (
    ADJUSTMENT_STEP,
    MAX_SHEET_FRAMES,
    CONTRAST_RANGE,
    DEFAULT_CONTRAST,
    DEFAULT_SATURATION,
    DEFAULT_SHARPNESS,
    GRID_MAX,
    GRID_MIN,
    MAX_CONCURRENT_JOBS,
    MAX_FILE_SIZE,
    PALETTE_MAX_COLORS,
    RATE_LIMIT_SECONDS,
    SATURATION_RANGE,
    SHARPNESS_RANGE,
    SHARPNESS_STEP,
    SESSION_TTL_HOURS,
    STATE_MAX_ENTRIES,
    STATE_TTL_SECONDS,
    USER_STORE_MAX_ENTRIES,
)
from .pack import (
    MAX_PACK_PHOTOS,
    PACK_GRIDS,
    PACK_VARIANTS,
    PackSettings,
    add_photo,
    build_asset_pack,
    build_settings_preview,
    pop_photos,
    purge_pack_sessions,
    sessions as pack_sessions,
)
from .seams import SEAM_LABELS, SEAM_MODES
from .palettes import FIXED_PALETTES, PALETTE_LABELS, PALETTE_ORDER, parse_hex_colors
from .pixelart import (
    DITHER_LABELS,
    DITHER_MODES,
    GRID_BY_SIZE,
    PALETTE_METHODS,
    PALETTE_METHOD_LABELS,
    ImageTooLargeError,
    UnsupportedMediaError,
    build_demo_image,
    decode_source,
    encode_source,
    extract_first_frame,
    extract_palette,
    parse_grid,
    render,
    resize_for_sticker,
    tiled_preview,
)
from .state import COLOR_STEPS, PerUserStore, SIZE_LABELS, SIZE_ORDER, Settings, StateStore

logger = logging.getLogger(__name__)
router = Router()
# админ-хэндлеры (/admin, /ban, перехват поста) — в начале цепочки,
# чтобы фото админа во время создания рассылки не уходило в пикселизацию
register_admin_handlers(router)

# --- общие singleton'ы в памяти процесса ---
store = StateStore(max_entries=STATE_MAX_ENTRIES, ttl_seconds=STATE_TTL_SECONDS)
favorites = PerUserStore(max_entries=USER_STORE_MAX_ENTRIES)  # user_id -> Settings
custom_palettes = PerUserStore(max_entries=USER_STORE_MAX_ENTRIES)  # user_id -> палитра
my_grids = PerUserStore(max_entries=USER_STORE_MAX_ENTRIES)  # user_id -> свой уровень сетки
pack_settings = PerUserStore(max_entries=USER_STORE_MAX_ENTRIES)  # user_id -> PackSettings
_pack_history: dict[int, list[PackSettings]] = {}  # user_id -> стек для «Отменить»
_palette_flow: set[int] = set()  # пользователи, ожидающие ввода своей палитры
_grid_flow: dict[int, tuple[int, int]] = {}  # user_id -> (chat_id, message_id) цели
_sheet_sessions: set[int] = set()  # пользователи, собирающие спрайт-лист
_sheet_file: dict[int, str] = {}  # user_id -> file_id присланой анимации
_quick_mode: dict[int, str] = {}  # user_id -> asset | sprite | sheet (один следующий файл)
_recent_entry: dict[int, tuple[int, int]] = {}  # chat_id -> последнее (chat_id, message_id)
_jobs = asyncio.Semaphore(MAX_CONCURRENT_JOBS)  # не более 2 одновременных обработок
_last_photo_at: dict[int, float] = {}
_albums_seen: "OrderedDict[str, None]" = OrderedDict()

_demo_source: bytes | None = None

# --- реплики ---
TEXT_NOT_A_PHOTO = "Пришли фото — сделаю ассет"
TEXT_ANIMATED = "Этот формат не поддержан: пришли фото или GIF"
TEXT_STALE = f"Сессия истекла (храним {SESSION_TTL_HOURS} ч), пришли файл заново"
TEXT_TOO_BIG_FILE = "Файл слишком большой — до 20 МБ"
TEXT_TOO_BIG_DIMS = "Изображение слишком большое — максимум 4000×4000"
TEXT_RATE_LIMIT = "Слишком часто — подожди пару секунд"
TEXT_ERROR = "Что-то пошло не так. Попробуй ещё раз."
TEXT_COLORS_ONLY_AUTO = "Число цветов меняется только в режиме «Авто»"
TEXT_COLORS_MAX = "Максимум — 64 цвета"
TEXT_COLORS_MIN = "Минимум — 8 цветов"
TEXT_PACK_DONE = "Ассет готов"

QUICK_HINTS = {
    "asset": "⚡ Быстрый ассет: пришли фото — сразу соберу tileset.png + TSX/JSON для Tiled/NotTiled.",
    "sprite": "🖼 Спрайт: пришли фото — вырежу фон, пикселизую и отдам PNG 1×–8×.",
    "sheet": "🎞 Спрайт-лист: пришли GIF или MP4 — соберу ленту кадров с JSON для движка.",
}

# кнопка -> (поле Settings, диапазон, шаг, значение по умолчанию)
_ADJUSTMENTS = {
    "con": ("contrast", CONTRAST_RANGE, ADJUSTMENT_STEP, DEFAULT_CONTRAST),
    "sat": ("saturation", SATURATION_RANGE, ADJUSTMENT_STEP, DEFAULT_SATURATION),
    "shp": ("sharpness", SHARPNESS_RANGE, SHARPNESS_STEP, DEFAULT_SHARPNESS),
}
# корректируемые кнопками ± целочисленные параметры кадра
_GRID_STEP = 8  # шаг кнопок «Сетка −/+»
_CROP_MODES = ("off", "fill", "pad")  # весь кадр | объект крупно | объект с полем
_OUTLINE_LABELS = {"off": "выкл", "dark": "тёмная", "volume": "объёмная"}
_SEAM_LABELS = {"off": "выкл", "blend": "блендинг", "mirror": "зеркало"}
_VIEWS = ("main", "palettes", "adjust", "effects", "frame", "export", "grid", "seam", "start")


def _effective_grid(settings: Settings) -> int:
    """Текущий размер сетки: пресет или свой уровень."""
    if settings.pixel_size == "custom":
        return settings.custom_grid
    return GRID_BY_SIZE[settings.pixel_size]


# ---------------------------------------------------------------- команды


@router.message(Command("cancel"))
async def cmd_cancel(message: Message) -> None:
    """Отмена активного флоу (и админского, и создания своей палитры, и сетки)."""
    if message.from_user is None:
        return
    uid = message.from_user.id
    cancelled = cancel_admin_flow(uid)
    if uid in _palette_flow:
        _palette_flow.discard(uid)
        cancelled = True
    if uid in _grid_flow:
        _grid_flow.pop(uid, None)
        cancelled = True
    if _quick_mode.pop(uid, None) is not None:
        cancelled = True
    if uid in _sheet_sessions:
        _sheet_sessions.discard(uid)
        _sheet_file.pop(uid, None)
        cancelled = True
    await message.answer("Действие отменено." if cancelled else "Нет активного действия.")


@router.message(CommandStart())
async def cmd_start(message: Message) -> None:
    chats.touch(message.chat.id)
    await message.answer(
        "🎮 Asset Forge — генератор игровых ассетов.\n\n"
        "Фото → бесшовные текстуры, спрайты и тайлсеты. GIF/MP4 → спрайт-листы.\n"
        "По умолчанию — простой набор для Tiled/NotTiled: tileset.png + "
        "tileset.tsx и tileset.json. PBR-карты и палитра — по кнопке "
        "«Расширенный» в /packset.\n\n"
        "Начни с одной кнопки — дальше просто пришли файл.\n"
        "Сессия хранения исходников: " + str(SESSION_TTL_HOURS) + " ч.",
        reply_markup=_start_keyboard(),
    )


@router.message(Command("help"))
async def cmd_help(message: Message) -> None:
    await message.answer(
        "Быстрый старт (один тап):\n"
        "⚡ Быстрый ассет — фото → ZIP с бесшовным атласом и TSX/JSON.\n"
        "🖼 Спрайт — фото → вырезанный спрайт PNG 1×/2×/4×/8×.\n"
        "🎞 Спрайт-лист — GIF/MP4 → лента кадров + JSON.\n"
        "📦 Пак — несколько фото → общий тайлсет.\n\n"
        "Под результатом:\n"
        "📦 Собрать ассет — архив с tileset.png + tileset.tsx/.json.\n"
        "🧵 Швы — 9 технологий: авто, рандом, пэчворк, блендинг, кросс-фейд, "
        "мин-шов, периодизация, зеркало, выкл. Зеркало намеренно симметрично; "
        "рандом и quilting убирают заметный повтор.\n"
        "🎨 Палитры — Авто, Game Boy, NES, PICO-8, C64, Ч/Б, 1-bit, ZX, "
        "Sweetie, CGA, Свои; метод: K-means, медианное сечение, октодерево.\n"
        "🧪 /packset → «Расширенный пак»: PBR normal/height/roughness/ao, "
        "палитра, отдельные тайлы и manifest в extras/.\n"
        "🎛 Дизеринг — FS, Аткинсон, Байер 8×8/4×4, шум IGN.\n"
        "🖼 Кадр — вырезать фон, объект крупно, отступ, проверка стыков 3×3.\n\n"
        "Команды: /quick, /sprite, /sheet, /pack, /packdone, /packset, "
        "/autotile, /tile, /palette, /mystyle, /demo, /grid N, /cancel.\n"
        "Справка по архиву — в README.txt внутри ZIP."
    )


@router.message(Command("palette"))
async def cmd_palette(message: Message) -> None:
    if message.from_user is None:
        return
    chats.touch(message.chat.id)
    _palette_flow.add(message.from_user.id)
    _grid_flow.pop(message.from_user.id, None)
    await message.answer(
        "🎨 Пришли следующим сообщением:\n"
        "• hex-цвета через пробел/запятую: #FF004D 00E436 7E2553\n"
        "• или фото — возьму основные цвета (до 64).\n"
        "/cancel — отмена."
    )


@router.message(Command("mystyle"))
async def cmd_mystyle(message: Message) -> None:
    if message.from_user is None:
        return
    chats.touch(message.chat.id)
    settings = favorites.get(message.from_user.id)
    if settings is None:
        await message.answer("Сохранённого стиля нет. Настрой стиль и нажми «🔖 Запомнить».")
        return
    await message.answer(
        f"🔖 Сохранённый стиль: {_describe_settings(settings)}\n"
        "Он применяется ко всем новым фото.",
        reply_markup=InlineKeyboardMarkup(
            inline_keyboard=[[InlineKeyboardButton(text="🗑 Сбросить", callback_data="fav_clear")]]
        ),
    )


@router.message(Command("grid"))
async def cmd_grid(message: Message, bot: Bot, command: CommandObject | None = None) -> None:
    """Свой уровень пикселизации: /grid 48 применяет к последнему результату."""
    uid = _user_ok(message)
    if uid is None:
        return
    chats.touch(message.chat.id)
    target = _recent_entry.get(message.chat.id)
    args = (command.args if command else None) or ""
    grid = parse_grid(args)
    if grid is not None and target is not None:
        entry = store.get(*target)
        if entry is None:
            await bot.send_message(message.chat.id, TEXT_STALE)
            return
        settings = replace(entry.settings, pixel_size="custom", custom_grid=grid)
        ok = await _render_and_edit(bot, *target, entry, settings)
        await bot.send_message(
            message.chat.id, f"✅ Свой уровень: сетка {grid} px." if ok else TEXT_ERROR
        )
        return
    if target is not None and store.get(*target) is not None:
        _grid_flow[uid] = target
        _palette_flow.discard(uid)
        await bot.send_message(
            message.chat.id,
            f"📏 Пришли числом размер сетки {GRID_MIN}–{GRID_MAX} px "
            "(меньше = крупнее пиксели). /cancel — отмена.",
        )
        return
    await bot.send_message(
        message.chat.id,
        "Сначала пришли фото, затем /grid 48 — или кнопка «📏 Свой» под результатом.",
    )


@router.message(Command("quick"))
async def cmd_quick(message: Message) -> None:
    """Один тап: следующее фото сразу станет ассет-паком."""
    await _start_quick(message, "asset")


@router.message(Command("tile"))
async def cmd_tile(message: Message) -> None:
    """Следующее фото -> один бесшовный тайл со всеми картами."""
    await _start_quick(message, "asset")


@router.message(Command("sprite"))
async def cmd_sprite(message: Message) -> None:
    """Следующее фото -> вырезанный спрайт с экспортом 1×–8×."""
    await _start_quick(message, "sprite")


@router.message(Command("autotile"))
async def cmd_autotile(message: Message) -> None:
    """Ровно 2 фото -> 16 переходов A/B (4×4 карта + JSON)."""
    uid = _user_ok(message)
    if uid is None:
        return
    chats.touch(message.chat.id)
    settings = pack_settings.get(uid) or PackSettings()
    settings.autotile = True
    pack_settings.put(uid, settings)
    pack_sessions[uid] = []
    await message.answer(
        "🧩 Авто-тайлы включены. Пришли ровно 2 фото-текстуры (A и B) — "
        "получишь 16 переходов, карту 4×4 и autotile.json.\n"
        "ВЛ = верхний левый, ВП = верхний правый, НЛ = нижний левый, "
        "НП = нижний правый.\n"
        "/packdone — собрать, /packset — стиль (углы/стороны)."
    )


async def _start_quick(message: Message, kind: str) -> None:
    uid = _user_ok(message)
    if uid is None:
        return
    chats.touch(message.chat.id)
    _quick_mode[uid] = kind
    _sheet_sessions.discard(uid)
    _sheet_file.pop(uid, None)
    await message.answer(QUICK_HINTS.get(kind, QUICK_HINTS["asset"]) + "\n/cancel — отмена.")


@router.message(Command("sheet"))
async def cmd_sheet(message: Message) -> None:
    """GIF/MP4 -> спрайт-лист с JSON; собирается сразу после анимации."""
    uid = _user_ok(message)
    if uid is None:
        return
    chats.touch(message.chat.id)
    _sheet_sessions.add(uid)
    _quick_mode[uid] = "sheet"
    settings = pack_settings.get(uid) or PackSettings()
    await message.answer(
        "🎞 Пришли GIF или MP4 — сразу соберу спрайт-лист и JSON.\n"
        f"До {MAX_SHEET_FRAMES} кадров, ячейка {settings.grid}×{settings.grid}, "
        "одна палитра на все кадры.\n"
        "/packset — размер и палитра, /cancel — отмена."
    )


@router.message(Command("sheetdone"))
async def cmd_sheetdone(message: Message, bot: Bot) -> None:
    uid = _user_ok(message)
    if uid is None:
        return
    file_id = _sheet_file.get(uid)
    if not file_id:
        await message.answer("Анимация не прислана. /sheet — начать.")
        return
    _sheet_sessions.discard(uid)
    _quick_mode.pop(uid, None)
    settings = pack_settings.get(uid) or PackSettings()
    custom = custom_palettes.get(uid) if settings.palette == "custom" else None
    await bot.send_message(message.chat.id, "🎞 Раскладываю на кадры…")
    data = await _download(bot, file_id)
    await _send_sheet_bundle(message.chat.id, bot, data, settings, custom)


@router.message(Command("sheetcancel"))
async def cmd_sheetcancel(message: Message) -> None:
    uid = _user_ok(message)
    if uid is None:
        return
    dropped = uid in _sheet_sessions or uid in _quick_mode
    _sheet_sessions.discard(uid)
    _sheet_file.pop(uid, None)
    _quick_mode.pop(uid, None)
    await message.answer("Сессия спрайт-листа отменена." if dropped else "Активной сессии нет.")


async def _send_sheet_bundle(chat_id: int, bot: Bot, data: bytes, settings: PackSettings,
                             custom: tuple | None) -> None:
    """Собрать и отправить спрайт-лист (ZIP + превью)."""
    palette = settings.palette
    if palette == "custom" and not custom:
        palette = "auto"
    sheet_settings = SheetSettings(
        grid=settings.grid,
        palette=palette,
        palette_method=settings.palette_method,
        dither=settings.dither,
        max_frames=MAX_SHEET_FRAMES,
        cut_bg=False,
    )
    async with _jobs:
        zip_bytes, preview = await asyncio.to_thread(
            build_spritesheet_bundle, data, sheet_settings, custom
        )
    await bot.send_document(
        chat_id=chat_id,
        document=BufferedInputFile(zip_bytes, filename=f"spritesheet_{settings.grid}px.zip"),
        caption=(
            f"🎞 Спрайт-лист {settings.grid}×{settings.grid} · {settings.palette_label()} · "
            "sheet.png + JSON для Aseprite/Phaser + палитра"
        ),
    )
    await bot.send_photo(
        chat_id=chat_id,
        photo=BufferedInputFile(preview, filename="sheet_preview.png"),
        caption="Превью: кадры, прозрачность и стыки",
    )


@router.message(Command("demo"))
async def cmd_demo(message: Message, bot: Bot) -> None:
    uid = _user_ok(message)
    if uid is None:
        return
    chats.touch(message.chat.id)
    if not _allow_rate(uid):
        await message.answer(TEXT_RATE_LIMIT)
        return
    source = await _get_demo_source()
    settings = Settings(
        pixel_size=random.choice(SIZE_ORDER),
        palette=random.choice(PALETTE_ORDER),
        dither=random.random() < 0.3,
    )
    async with _jobs:
        png = await asyncio.to_thread(render, source, settings, None)
    sent = await bot.send_photo(
        message.chat.id,
        BufferedInputFile(png, filename="pixel_demo.png"),
        caption="🎲 Демо: " + _caption(settings),
        reply_markup=_keyboard(settings),
    )
    store.put(message.chat.id, sent.message_id, source, settings)
    _recent_entry[message.chat.id] = (message.chat.id, sent.message_id)


# ---------------------------------------------------------------- свои палитры (флоу)


async def palette_capture(message: Message, bot: Bot) -> None:
    """Перехватывает ввод пользователя, создающего свою палитру."""
    uid = message.from_user.id if message.from_user else None
    if uid is None or uid not in _palette_flow:
        raise SkipHandler  # вне флоу — обычная обработка

    if message.media_group_id is not None:
        await message.answer("Пришли одним сообщением (без альбома).")
        return

    colors = None
    if message.text:
        colors = parse_hex_colors(message.text)
        if len(colors) < 2:
            await message.answer(
                "Не нашёл цветов (нужно хотя бы два). Пример: #FF004D 00E436 7E2553 — или /cancel."
            )
            return
    elif message.photo or (message.document and _is_image_doc(message.document)):
        try:
            if message.photo:
                data = await _download(bot, message.photo[-1].file_id)
            else:
                data = await _download(bot, message.document.file_id)
            async with _jobs:
                img = await asyncio.to_thread(decode_source, data)
                colors = await asyncio.to_thread(extract_palette, img, PALETTE_MAX_COLORS)
        except (UnsupportedMediaError, ImageTooLargeError):
            await message.answer(TEXT_NOT_A_PHOTO)
            return
        except TelegramBadRequest as exc:
            logger.warning("скачивание для палитры не удалось: %s", exc)
            await message.answer(TEXT_ERROR)
            return
    elif message.document and (message.document.file_name or "").lower().endswith((".hex", ".txt")):
        # палитра файлом (формат lospec .hex / обычный список hex)
        try:
            data = await _download(bot, message.document.file_id)
        except TelegramBadRequest as exc:
            logger.warning("скачивание файла палитры не удалось: %s", exc)
            await message.answer(TEXT_ERROR)
            return
        colors = parse_hex_colors(data.decode("utf-8", errors="ignore"))
        if len(colors) < 2:
            await message.answer(
                "В файле не нашлось цветов (нужно хотя бы два, по одному в строке) — или /cancel."
            )
            return
    else:
        await message.answer("Пришли текст с hex-цветами, файл .hex или фото — или /cancel.")
        return

    custom_palettes.put(uid, colors[:PALETTE_MAX_COLORS])
    _palette_flow.discard(uid)
    await message.answer(
        f"✅ Своя палитра: {len(colors[:PALETTE_MAX_COLORS])} цветов. "
        "Нажми «Свои» под любым результатом."
    )


def _is_image_doc(document) -> bool:
    mime = document.mime_type or ""
    name = (document.file_name or "").lower()
    return mime.startswith("image/") or name.endswith((".jpg", ".jpeg", ".png", ".webp"))


async def grid_capture(message: Message, bot: Bot) -> None:
    """Перехватывает число — свой уровень пикселизации."""
    uid = message.from_user.id if message.from_user else None
    if uid is None or uid not in _grid_flow:
        raise SkipHandler  # вне флоу — обычная обработка
    grid = parse_grid(message.text or "")
    if grid is None:
        await message.answer(
            f"Нужно целое число {GRID_MIN}–{GRID_MAX}. Попробуй ещё раз или /cancel."
        )
        return
    target = _grid_flow.pop(uid)
    entry = store.get(*target)
    if entry is None:
        await message.answer(TEXT_STALE)
        return
    settings = replace(entry.settings, pixel_size="custom", custom_grid=grid)
    if await _render_and_edit(bot, *target, entry, settings):
        await message.answer(f"✅ Свой уровень: сетка {grid} px.")


# перехват до on_photo/on_document: сообщения пользователей в флоу своей палитры
router.message.register(
    palette_capture,
    F.photo | F.document | (F.text & ~F.text.startswith("/")),
)
# перехват ввода своего уровня пикселизации (текст-число)
router.message.register(
    grid_capture,
    F.text & ~F.text.startswith("/"),
)


# ---------------------------------------------------------------- приём фото/стикеров/GIF


def _user_ok(message: Message) -> int | None:
    """ID пользователя, если можно обрабатывать (не бан, не канал)."""
    if message.from_user is None or is_banned(message.from_user.id):
        return None
    return message.from_user.id


@router.message(F.photo)
async def on_photo(message: Message, bot: Bot) -> None:
    uid = _user_ok(message)
    if uid is None:
        return
    chats.touch(message.chat.id)
    if uid in _quick_mode:
        if _quick_mode[uid] == "sheet":
            await message.answer("Для спрайт-листа пришли GIF или MP4.")
            return
        if not _allow_rate(uid):
            await message.answer(TEXT_RATE_LIMIT)
            return
        data = await _download(bot, message.photo[-1].file_id)
        await _process_quick(message, bot, data, _quick_mode[uid])
        return
    if uid in pack_sessions:  # режим ассет-пака: фото в буфер, без пикселизации
        data = await _download(bot, message.photo[-1].file_id)
        count = add_photo(uid, data, name=None)
        if count is None:
            await bot.send_message(
                message.chat.id, f"🧱 Лимит пака — {MAX_PACK_PHOTOS} фото. /packdone — собрать."
            )
        else:
            await bot.send_message(message.chat.id, f"🧱 В паке: {count}/{MAX_PACK_PHOTOS}")
        return
    album = False
    if message.media_group_id is not None:
        album = _claim_album(message.media_group_id)
        if not album:
            return  # остальные фото альбома молча пропускаем
    if not _allow_rate(uid):
        await message.answer(TEXT_RATE_LIMIT)
        return
    photo = message.photo[-1]  # наибольший размер
    data = await _download(bot, photo.file_id)
    await _process_new(message, bot, data, album=album)


@router.message(F.document)
async def on_document(message: Message, bot: Bot) -> None:
    uid = _user_ok(message)
    if uid is None:
        return
    chats.touch(message.chat.id)
    document = message.document
    name = (document.file_name or "").lower()
    mime = document.mime_type or ""
    is_gif = mime == "image/gif" or name.endswith(".gif")
    if not is_gif and not _is_image_doc(document):
        await message.answer(TEXT_NOT_A_PHOTO)
        return
    if document.file_size is not None and document.file_size > MAX_FILE_SIZE:
        await message.answer(TEXT_TOO_BIG_FILE)
        return
    if uid in _quick_mode:
        if _quick_mode[uid] == "sheet" and not is_gif:
            await message.answer("Для спрайт-листа пришли GIF или MP4.")
            return
        if not _allow_rate(uid):
            await message.answer(TEXT_RATE_LIMIT)
            return
        data = await _download(bot, document.file_id)
        kind = _quick_mode[uid]
        if is_gif and kind == "sheet":
            _quick_mode.pop(uid, None)
            await _send_sheet_bundle(message.chat.id, bot, data,
                                     pack_settings.get(uid) or PackSettings(),
                                     custom_palettes.get(uid))
        else:
            await _process_quick(message, bot, data, kind, first_frame=is_gif)
        return
    if uid in pack_sessions:  # режим ассет-пака: файл в буфер
        data = await _download(bot, document.file_id)
        count = add_photo(uid, data, name=document.file_name)
        if count is None:
            await bot.send_message(
                message.chat.id, f"🧱 Лимит пака — {MAX_PACK_PHOTOS} фото. /packdone — собрать."
            )
        else:
            await bot.send_message(message.chat.id, f"🧱 В паке: {count}/{MAX_PACK_PHOTOS}")
        return
    if not _allow_rate(uid):
        await message.answer(TEXT_RATE_LIMIT)
        return
    data = await _download(bot, document.file_id)
    if len(data) > MAX_FILE_SIZE:
        await message.answer(TEXT_TOO_BIG_FILE)
        return
    await _process_new(message, bot, data, first_frame=is_gif)


@router.message(F.sticker)
async def on_sticker(message: Message, bot: Bot) -> None:
    uid = _user_ok(message)
    if uid is None:
        return
    chats.touch(message.chat.id)
    sticker = message.sticker
    if sticker.is_animated or sticker.is_video:
        await message.answer(TEXT_ANIMATED)
        return
    if not _allow_rate(uid):
        await message.answer(TEXT_RATE_LIMIT)
        return
    data = await _download(bot, sticker.file_id)
    await _process_new(message, bot, data)


@router.message(F.animation)
async def on_animation(message: Message, bot: Bot) -> None:
    uid = _user_ok(message)
    if uid is None:
        return
    chats.touch(message.chat.id)
    if uid in _quick_mode or uid in _sheet_sessions:
        kind = _quick_mode.get(uid) or "sheet"
        if kind != "sheet":
            await message.answer("Для этого режима пришли фото, не анимацию.")
            return
        if not _allow_rate(uid):
            await message.answer(TEXT_RATE_LIMIT)
            return
        _quick_mode.pop(uid, None)
        _sheet_sessions.discard(uid)
        _sheet_file.pop(uid, None)
        data = await _download(bot, message.animation.file_id)
        await _send_sheet_bundle(message.chat.id, bot, data,
                                 pack_settings.get(uid) or PackSettings(),
                                 custom_palettes.get(uid))
        return
    if uid in pack_sessions:
        await message.answer("Для пака нужны фото, не анимации.")
        return
    if not _allow_rate(uid):
        await message.answer(TEXT_RATE_LIMIT)
        return
    data = await _download(bot, message.animation.file_id)
    await _process_new(message, bot, data, first_frame=True)


async def _download(bot: Bot, file_id: str) -> bytes:
    """Скачать файл Telegram целиком в память."""
    file = await bot.get_file(file_id)
    buffer = io.BytesIO()
    await bot.download_file(file.file_path, destination=buffer)
    return buffer.getvalue()


async def _process_quick(
    message: Message, bot: Bot, data: bytes, kind: str, *, first_frame: bool = False
) -> None:
    """Один тап после файла: сразу собрать и отправить готовый архив."""
    uid = message.from_user.id if message.from_user else None
    settings = pack_settings.get(uid) if uid is not None else None
    settings = settings or PackSettings()
    custom = custom_palettes.get(uid) if uid is not None else None
    if kind == "sheet":
        await message.answer("Для спрайт-листа нужен GIF или MP4.")
        _quick_mode.pop(uid, None) if uid is not None else None
        return
    palette = settings.palette
    if palette == "custom" and not custom:
        palette = "auto"
    try:
        if first_frame and kind != "sheet":
            data = await asyncio.to_thread(extract_first_frame, data)
        if kind == "sprite":
            fav = favorites.get(uid) if uid is not None else None
            sprite_settings = SpriteSettings(
                grid=settings.grid,
                palette=palette,
                palette_method=settings.palette_method,
                dither=settings.dither,
                outline=(fav.outline if fav and fav.outline != "off" else "dark"),
                padding=8,
                extended=settings.extended,
            )
            async with _jobs:
                zip_bytes, preview = await asyncio.to_thread(
                    build_sprite_bundle, data, sprite_settings, custom
                )
            filename = f"sprite_{settings.grid}px.zip"
            caption = (
                f"🖼 Спрайт {sprite_settings.grid}px · вырезан фон · "
                "PNG 1×/2×/4×/8×"
                + (" + PBR-карты и палитра в extras/" if settings.extended else "")
            )
        else:
            async with _jobs:
                zip_bytes, preview = await asyncio.to_thread(
                    build_quick_asset,
                    data,
                    grid=settings.grid,
                    seam=settings.seam,
                    palette=palette,
                    palette_method=settings.palette_method,
                    dither=settings.dither,
                    variants=settings.variants,
                    extended=settings.extended,
                )
            filename = f"asset_pack_{settings.grid}px.zip"
            caption = (
                f"📦 Ассет {settings.grid}×{settings.grid} · шов: {settings.seam_label()} · "
                "tileset.png + TSX/JSON для Tiled/NotTiled"
            )
        await bot.send_document(
            chat_id=message.chat.id,
            document=BufferedInputFile(zip_bytes, filename=filename),
            caption=caption,
        )
        await bot.send_photo(
            chat_id=message.chat.id,
            photo=BufferedInputFile(preview, filename="atlas_preview.png"),
            caption="Атлас: номера/углы совпадают с tileset.png.",
        )
        seam_preview = _zip_entry(zip_bytes, "seam_preview.png")
        if seam_preview is not None:
            await bot.send_photo(
                chat_id=message.chat.id,
                photo=BufferedInputFile(seam_preview, filename="seam_preview.png"),
                caption="Проверка шва 3×3: один тайл повторён, это не набор углов.",
            )
        if uid is not None:
            record_photo(uid)
    except ImageTooLargeError:
        await message.answer(TEXT_TOO_BIG_DIMS)
    except UnsupportedMediaError:
        await message.answer(TEXT_ANIMATED)
    except ValueError as exc:
        await message.answer(f"Не получилось: {exc}")
    except Exception as exc:  # noqa: BLE001 — пользователю без трейсбека
        logger.error("быстрый ассет не собрался: %s: %s", type(exc).__name__, exc)
        await message.answer(TEXT_ERROR)
    finally:
        if uid is not None:
            _quick_mode.pop(uid, None)


async def _process_new(
    message: Message, bot: Bot, data: bytes, *, album: bool = False, first_frame: bool = False
) -> None:
    """Обработать новое фото и отправить результат с кнопками."""
    uid = message.from_user.id if message.from_user else None
    settings = favorites.get(uid) if uid is not None else None
    custom = None
    if settings is not None and settings.palette == "custom":
        custom = custom_palettes.get(uid) if uid is not None else None
        if custom is None:  # любимый стиль ссылается на удалённую палитру
            settings = Settings()
    elif settings is None:
        settings = Settings()
        saved_grid = my_grids.get(uid) if uid is not None else None
        if saved_grid:  # «💾 Сделать моим»: новый уровень для новых фото
            settings = replace(settings, pixel_size="custom", custom_grid=saved_grid)
    try:
        async with _jobs:
            if first_frame:
                data = await asyncio.to_thread(extract_first_frame, data)
            source_img = await asyncio.to_thread(decode_source, data)
            source = await asyncio.to_thread(encode_source, source_img)
            del data, source_img  # память: держим только сжатый исходник
            png = await asyncio.to_thread(render, source, settings, custom)
    except ImageTooLargeError:
        await message.answer(TEXT_TOO_BIG_DIMS)
        return
    except UnsupportedMediaError:
        await message.answer(TEXT_ANIMATED if first_frame else TEXT_NOT_A_PHOTO)
        return

    caption = _caption(settings)
    if album:
        caption = "В альбоме обработал только первое фото.\n" + caption
    sent = await bot.send_photo(
        message.chat.id,
        BufferedInputFile(png, filename="pixel_art.png"),
        caption=caption,
        reply_markup=_keyboard(settings),
    )
    store.put(message.chat.id, sent.message_id, source, settings, custom_palette=custom)
    _recent_entry[message.chat.id] = (message.chat.id, sent.message_id)
    record_photo(uid)
    logger.info("новое фото обработано, сетка=%s", GRID_BY_SIZE.get(settings.pixel_size, settings.custom_grid))


# ---------------------------------------------------------------- кнопки стиля


@router.callback_query(F.data == "size:custom")
async def cb_size_custom(callback: CallbackQuery, bot: Bot) -> None:
    """«📏 Свой»: открыть подменю своего уровня (Сетка ±, «Мой», ввод числа)."""
    loaded = _load(callback)
    if loaded is None:
        await _stale(callback)
        return
    chat_id, message_id, entry = loaded
    try:
        await bot.edit_message_reply_markup(
            chat_id=chat_id, message_id=message_id, reply_markup=_keyboard(entry.settings, "grid")
        )
    except TelegramBadRequest as exc:
        if "not modified" not in str(exc).lower():
            logger.warning("edit_message_reply_markup не удался: %s", exc)
            await callback.answer(TEXT_ERROR, show_alert=True)
            return
    store.put(chat_id, message_id, entry.source, entry.settings,
              custom_palette=entry.custom_palette, view="grid")
    await callback.answer()


@router.callback_query(F.data.startswith("grid:"))
async def cb_grid(callback: CallbackQuery, bot: Bot) -> None:
    """Подменю «📏 Свой»: Сетка −/+, сделать моим, ввод числа."""
    loaded = _load(callback)
    if loaded is None:
        await _stale(callback)
        return
    chat_id, message_id, entry = loaded
    action = (callback.data or "").split(":", 1)[1]
    current = _effective_grid(entry.settings)
    if action in ("m", "p"):
        new_grid = max(GRID_MIN, min(GRID_MAX, current + (_GRID_STEP if action == "p" else -_GRID_STEP)))
        settings = replace(entry.settings, pixel_size="custom", custom_grid=new_grid)
        await _apply(callback, bot, chat_id, message_id, entry, settings, view="grid")
        return
    if action == "ask":
        uid = callback.from_user.id
        _grid_flow[uid] = (chat_id, message_id)
        _palette_flow.discard(uid)
        await callback.answer(
            f"Пришли следующим сообщением число {GRID_MIN}–{GRID_MAX} — размер сетки в px "
            "(меньше = крупнее пиксели)",
            show_alert=True,
        )
        return
    if action == "mine":
        my_grids.put(callback.from_user.id, current)
        await callback.answer(
            f"💾 Мой уровень: {current} px — новые фото будут сразу в нём (/mystyle не нужен)"
        )
        return
    await callback.answer()


@router.callback_query(F.data.startswith("size:"))
async def cb_size(callback: CallbackQuery, bot: Bot) -> None:
    value = (callback.data or "").split(":", 1)[-1]
    if value not in SIZE_ORDER:
        await callback.answer()
        return
    loaded = _load(callback)
    if loaded is None:
        await _stale(callback)
        return
    chat_id, message_id, entry = loaded
    await _apply(callback, bot, chat_id, message_id, entry, replace(entry.settings, pixel_size=value))


@router.callback_query(F.data.startswith("pal:"))
async def cb_palette(callback: CallbackQuery, bot: Bot) -> None:
    value = (callback.data or "").split(":", 1)[-1]
    if value == "method":
        loaded = _load(callback)
        if loaded is None:
            await _stale(callback)
            return
        chat_id, message_id, entry = loaded
        current = entry.settings.palette_method
        index = PALETTE_METHODS.index(current) if current in PALETTE_METHODS else 0
        method = PALETTE_METHODS[(index + 1) % len(PALETTE_METHODS)]
        await _apply(
            callback, bot, chat_id, message_id, entry,
            replace(entry.settings, palette_method=method),
            toast=f"Палитра: {PALETTE_METHOD_LABELS[method]}",
            view="palettes",
        )
        return
    if value not in PALETTE_ORDER and value != "custom":
        await callback.answer()
        return
    loaded = _load(callback)
    if loaded is None:
        await _stale(callback)
        return
    chat_id, message_id, entry = loaded
    if value == "custom":
        palette = custom_palettes.get(callback.from_user.id)
        if palette is None:
            # палитры нет — запускаем создание, картинку не трогаем
            _palette_flow.add(callback.from_user.id)
            await callback.answer(
                "Своей палитры нет. Пришли следующим сообщением hex-цвета или фото — создам.",
                show_alert=True,
            )
            return
        await _apply(
            callback, bot, chat_id, message_id, entry,
            replace(entry.settings, palette="custom"),
            custom_palette=palette,
        )
        return
    await _apply(callback, bot, chat_id, message_id, entry, replace(entry.settings, palette=value))


@router.callback_query(F.data == "dither")
async def cb_dither(callback: CallbackQuery, bot: Bot) -> None:
    loaded = _load(callback)
    if loaded is None:
        await _stale(callback)
        return
    chat_id, message_id, entry = loaded
    index = DITHER_MODES.index(entry.settings.dither) if entry.settings.dither in DITHER_MODES else 0
    settings = replace(entry.settings, dither=DITHER_MODES[(index + 1) % len(DITHER_MODES)])
    await _apply(
        callback, bot, chat_id, message_id, entry, settings,
        toast=f"Дизеринг: {DITHER_LABELS[settings.dither]}",
    )


@router.callback_query(F.data.startswith("adj:"))
async def cb_adjust(callback: CallbackQuery, bot: Bot) -> None:
    loaded = _load(callback)
    if loaded is None:
        await _stale(callback)
        return
    chat_id, message_id, entry = loaded
    if (callback.data or "") == "adj:details":
        settings = replace(entry.settings, details=not entry.settings.details)
        await _apply(callback, bot, chat_id, message_id, entry, settings,
                     toast="Чёткость деталей: вкл" if settings.details else "Чёткость деталей: выкл")
        return
    try:
        _, kind, sign = (callback.data or "").split(":")
        field, (lo, hi), step, _default = _ADJUSTMENTS[kind]
    except (KeyError, ValueError):
        await callback.answer()
        return
    current = getattr(entry.settings, field)
    new_value = round(max(lo, min(hi, current + (step if sign == "p" else -step))), 2)
    if new_value == current:
        await callback.answer("Предел достигнут", show_alert=True)
        return
    await _apply(callback, bot, chat_id, message_id, entry, replace(entry.settings, **{field: new_value}))


@router.callback_query(F.data == "adj_reset")
async def cb_adjust_reset(callback: CallbackQuery, bot: Bot) -> None:
    loaded = _load(callback)
    if loaded is None:
        await _stale(callback)
        return
    chat_id, message_id, entry = loaded
    settings = replace(
        entry.settings,
        dither="off",
        contrast=DEFAULT_CONTRAST,
        saturation=DEFAULT_SATURATION,
        sharpness=DEFAULT_SHARPNESS,
    )
    await _apply(callback, bot, chat_id, message_id, entry, settings, toast="Коррекции сброшены")


@router.callback_query(F.data == "more")
async def cb_more_colors(callback: CallbackQuery, bot: Bot) -> None:
    loaded = _load(callback)
    if loaded is None:
        await _stale(callback)
        return
    chat_id, message_id, entry = loaded
    if entry.settings.palette != "auto":
        await callback.answer(TEXT_COLORS_ONLY_AUTO, show_alert=True)
        return
    index = COLOR_STEPS.index(entry.settings.n_colors) if entry.settings.n_colors in COLOR_STEPS else 1
    if index >= len(COLOR_STEPS) - 1:
        await callback.answer(TEXT_COLORS_MAX, show_alert=True)
        return
    await _apply(
        callback, bot, chat_id, message_id, entry,
        replace(entry.settings, n_colors=COLOR_STEPS[index + 1]),
    )


@router.callback_query(F.data == "less")
async def cb_less_colors(callback: CallbackQuery, bot: Bot) -> None:
    loaded = _load(callback)
    if loaded is None:
        await _stale(callback)
        return
    chat_id, message_id, entry = loaded
    if entry.settings.palette != "auto":
        await callback.answer(TEXT_COLORS_ONLY_AUTO, show_alert=True)
        return
    index = COLOR_STEPS.index(entry.settings.n_colors) if entry.settings.n_colors in COLOR_STEPS else 1
    if index <= 0:
        await callback.answer(TEXT_COLORS_MIN, show_alert=True)
        return
    await _apply(
        callback, bot, chat_id, message_id, entry,
        replace(entry.settings, n_colors=COLOR_STEPS[index - 1]),
    )


@router.callback_query(F.data == "fav_save")
async def cb_fav_save(callback: CallbackQuery) -> None:
    loaded = _load(callback)
    if loaded is None:
        await _stale(callback)
        return
    _chat_id, _message_id, entry = loaded
    favorites.put(callback.from_user.id, replace(entry.settings))
    await callback.answer("🔖 Стиль запомнен — будет применяться к новым фото (/mystyle — сброс)")


@router.callback_query(F.data == "fav_clear")
async def cb_fav_clear(callback: CallbackQuery) -> None:
    favorites.drop(callback.from_user.id)
    await callback.answer("Стиль сброшен — новые фото снова в настройках по умолчанию.")


@router.callback_query(F.data == "demo")
async def cb_demo(callback: CallbackQuery, bot: Bot) -> None:
    uid = callback.from_user.id if callback.from_user else None
    if uid is None or is_banned(uid):
        await callback.answer()
        return
    loaded = _load(callback)
    if loaded is None:
        await _stale(callback)
        return
    _chat_id, _message_id, entry = loaded
    if not _allow_rate(uid):
        await callback.answer(TEXT_RATE_LIMIT)
        return
    source = await _get_demo_source()
    async with _jobs:
        png = await asyncio.to_thread(render, source, entry.settings, entry.custom_palette)
    sent = await bot.send_photo(
        loaded[0],
        BufferedInputFile(png, filename="pixel_demo.png"),
        caption="🎲 Демо: " + _caption(entry.settings),
        reply_markup=_keyboard(entry.settings),
    )
    store.put(loaded[0], sent.message_id, source, entry.settings, custom_palette=entry.custom_palette)
    _recent_entry[loaded[0]] = (loaded[0], sent.message_id)
    await callback.answer()


@router.callback_query(F.data == "download")
async def cb_download(callback: CallbackQuery, bot: Bot) -> None:
    loaded = _load(callback)
    if loaded is None:
        await _stale(callback)
        return
    chat_id, _message_id, entry = loaded
    async with _jobs:
        png = await asyncio.to_thread(
            render, entry.source, entry.settings, entry.custom_palette, flatten=False
        )
        if entry.settings.sticker:
            png = await asyncio.to_thread(resize_for_sticker, png)
    if entry.settings.sticker:
        await bot.send_document(
            chat_id,
            BufferedInputFile(png, filename="pixel_sticker.png"),
            caption="🧩 Стикер 512 px"
            + (" с прозрачным фоном" if entry.settings.cut_bg else ""),
        )
    else:
        await bot.send_document(
            chat_id,
            BufferedInputFile(png, filename=_filename(entry.settings)),
            caption="📎 PNG без сжатия",
        )
    await callback.answer()


@router.callback_query(F.data == "random")
async def cb_random(callback: CallbackQuery, bot: Bot) -> None:
    loaded = _load(callback)
    if loaded is None:
        await _stale(callback)
        return
    chat_id, message_id, entry = loaded
    current = entry.settings
    settings = replace(
        current,
        palette=random.choice([key for key in PALETTE_ORDER if key != current.palette]),
        pixel_size=random.choice([key for key in SIZE_ORDER if key != current.pixel_size]),
    )
    await _apply(callback, bot, chat_id, message_id, entry, settings)


# ---------------------------------------------------------------- категории клавиатуры


@router.callback_query(F.data.startswith("menu:"))
async def cb_menu(callback: CallbackQuery, bot: Bot) -> None:
    """Открыть категорию — перерисовывается только клавиатура, без рендера."""
    loaded = _load(callback)
    if loaded is None:
        await _stale(callback)
        return
    chat_id, message_id, entry = loaded
    view = (callback.data or "").split(":", 1)[1]
    if view not in _VIEWS:
        await callback.answer()
        return
    try:
        await bot.edit_message_reply_markup(
            chat_id=chat_id, message_id=message_id, reply_markup=_keyboard(entry.settings, view)
        )
    except TelegramBadRequest as exc:
        if "not modified" not in str(exc).lower():
            logger.warning("edit_message_reply_markup не удался: %s", exc)
            await callback.answer(TEXT_ERROR, show_alert=True)
            return
    store.put(chat_id, message_id, entry.source, entry.settings, custom_palette=entry.custom_palette, view=view)
    await callback.answer()


@router.callback_query(F.data.startswith("eff:"))
async def cb_effect(callback: CallbackQuery, bot: Bot) -> None:
    """Переключатели эффектов: обводка, CRT, зерно, сетка."""
    loaded = _load(callback)
    if loaded is None:
        await _stale(callback)
        return
    chat_id, message_id, entry = loaded
    kind = (callback.data or "").split(":", 1)[-1]
    if kind == "outline":  # цикл: выкл -> тёмный контур -> объёмный -> выкл
        modes = ("off", "dark", "volume")
        index = modes.index(entry.settings.outline) if entry.settings.outline in modes else 0
        settings = replace(entry.settings, outline=modes[(index + 1) % len(modes)])
        toasts = {"off": "Обводка: выкл", "dark": "Обводка: тёмный контур",
                  "volume": "Обводка объёмная (свет сверху, тень снизу)"}
        await _apply(callback, bot, chat_id, message_id, entry, settings,
                     toast=toasts[settings.outline])
        return
    field = {"crt": "crt", "grain": "grain", "grid": "show_grid"}.get(kind)
    if field is None:
        await callback.answer()
        return
    settings = replace(entry.settings, **{field: not getattr(entry.settings, field)})
    await _apply(callback, bot, chat_id, message_id, entry, settings)


@router.callback_query(F.data.startswith("frame:"))
async def cb_frame(callback: CallbackQuery, bot: Bot) -> None:
    """Кадр и фон по-человечески: «Фон: авто» и «Кадр: весь / крупно / с полем»."""
    loaded = _load(callback)
    if loaded is None:
        await _stale(callback)
        return
    chat_id, message_id, entry = loaded
    action = (callback.data or "").split(":", 1)[-1]
    if action == "bg":
        settings = replace(entry.settings, cut_bg=not entry.settings.cut_bg)
        await _apply(
            callback, bot, chat_id, message_id, entry, settings,
            toast="✂️ Фон будет вырезан (порог подберётся сам)" if settings.cut_bg
            else "Фон больше не вырезается",
        )
        return
    if action == "crop":
        index = _CROP_MODES.index(entry.settings.crop_mode) if entry.settings.crop_mode in _CROP_MODES else 0
        settings = replace(entry.settings, crop_mode=_CROP_MODES[(index + 1) % len(_CROP_MODES)])
        toasts = {
            "off": "Кадр: вся картинка целиком",
            "fill": "🎯 Кадр: объект крупно (фон за пределами объекта отрезан)",
            "pad": "🖼 Кадр: объект с небольшим полем",
        }
        await _apply(callback, bot, chat_id, message_id, entry, settings,
                     toast=toasts[settings.crop_mode])
        return
    if action == "tiled":
        # проверка бесшовности: результат, сложенный мозаикой 3×3
        async with _jobs:
            png = await asyncio.to_thread(
                tiled_preview, entry.source, entry.settings, entry.custom_palette
            )
        await bot.send_photo(
            chat_id,
            BufferedInputFile(png, filename="tile_3x3.png"),
            caption="Мозаика 3×3: если швов не видно — тайл бесшовный",
        )
        await callback.answer()
        return
    if action == "seamless":
        modes = ("off", "blend", "mirror")
        index = modes.index(entry.settings.seamless) if entry.settings.seamless in modes else 0
        settings = replace(entry.settings, seamless=modes[(index + 1) % len(modes)])
        toasts = {
            "off": "Обычный результат (без бесшовности)",
            "blend": "Бесшовный тайл: края сходятся (блендинг)",
            "mirror": "Бесшовный тайл: зеркало (для плитки и узоров)",
        }
        await _apply(callback, bot, chat_id, message_id, entry, settings,
                     toast=toasts[settings.seamless])
        return
    await callback.answer()


@router.callback_query(F.data.startswith("seam:"))
async def cb_seam(callback: CallbackQuery, bot: Bot) -> None:
    """Выбор технологии бесшовности из подменю «🧵 Швы»."""
    loaded = _load(callback)
    if loaded is None:
        await _stale(callback)
        return
    mode = (callback.data or "").split(":", 1)[-1]
    if mode not in SEAM_MODES:
        await callback.answer()
        return
    chat_id, message_id, entry = loaded
    await _apply(
        callback, bot, chat_id, message_id, entry,
        replace(entry.settings, seamless=mode),
        toast=f"Шов: {SEAM_LABELS[mode]}",
        view="seam",
    )


@router.callback_query(F.data.startswith("qa:"))
async def cb_quick_action(callback: CallbackQuery, bot: Bot) -> None:
    """Большие кнопки под результатом: собрать ассет/спрайт или включить режим."""
    uid = callback.from_user.id if callback.from_user else None
    if uid is None:
        await callback.answer()
        return
    action = (callback.data or "").split(":", 1)[1]
    if action in ("quick", "asset_next"):
        _quick_mode[uid] = "asset"
        await callback.answer()
        await callback.message.answer(QUICK_HINTS["asset"] + "\n/cancel — отмена.")
        return
    if action == "sprite_next":
        _quick_mode[uid] = "sprite"
        await callback.answer()
        await callback.message.answer(QUICK_HINTS["sprite"] + "\n/cancel — отмена.")
        return
    if action == "sheet_next":
        _sheet_sessions.add(uid)
        _quick_mode[uid] = "sheet"
        await callback.answer()
        await callback.message.answer(QUICK_HINTS["sheet"] + "\n/cancel — отмена.")
        return
    if action == "help":
        await callback.answer()
        await cmd_help(callback.message)
        return
    if action == "extended":
        settings = pack_settings.get(uid) or PackSettings()
        settings.extended = not settings.extended
        pack_settings.put(uid, settings)
        await callback.answer(
            "Расширенный пак: вкл — PBR/palette/отдельные тайлы в extras/"
            if settings.extended else "Расширенный пак: выкл — только Tiled/NotTiled атлас"
        )
        return

    loaded = _load(callback)
    if loaded is None:
        await _stale(callback)
        return
    chat_id, _message_id, entry = loaded
    settings = pack_settings.get(uid) or PackSettings()
    custom = custom_palettes.get(uid)
    palette = settings.palette
    if palette == "custom" and not custom:
        palette = "auto"
    await callback.answer("Собираю архив…")
    try:
        if action == "sprite":
            sprite_settings = SpriteSettings(
                grid=settings.grid,
                palette=palette,
                palette_method=settings.palette_method,
                dither=settings.dither,
                outline=entry.settings.outline if entry.settings.outline != "off" else "dark",
                extended=settings.extended,
            )
            async with _jobs:
                zip_bytes, preview = await asyncio.to_thread(
                    build_sprite_bundle, entry.source, sprite_settings, custom
                )
            filename = f"sprite_{settings.grid}px.zip"
            caption = (
                f"🖼 Спрайт {settings.grid}px · PNG 1×/2×/4×/8×"
                + (" + PBR-карты и палитра в extras/" if settings.extended else "")
            )
        else:
            async with _jobs:
                zip_bytes, preview = await asyncio.to_thread(
                    build_asset_pack, [(None, entry.source)], settings, custom
                )
            filename = f"asset_pack_{settings.grid}px.zip"
            caption = (
                f"📦 Ассет {settings.grid}×{settings.grid} · шов: {settings.seam_label()} · "
                "tileset.png + TSX/JSON для Tiled/NotTiled"
            )
        await bot.send_document(
            chat_id=chat_id,
            document=BufferedInputFile(zip_bytes, filename=filename),
            caption=caption,
        )
        await bot.send_photo(
            chat_id=chat_id,
            photo=BufferedInputFile(preview, filename="atlas_preview.png"),
            caption="Атлас: номера/углы совпадают с tileset.png",
        )
        seam_preview = _zip_entry(zip_bytes, "seam_preview.png")
        if seam_preview is not None:
            await bot.send_photo(
                chat_id=chat_id,
                photo=BufferedInputFile(seam_preview, filename="seam_preview.png"),
                caption="Проверка шва 3×3: один тайл повторён, это не набор углов",
            )
    except ValueError as exc:
        await callback.answer(f"Не получилось: {exc}", show_alert=True)
    except Exception as exc:  # noqa: BLE001
        logger.error("сборка ассета не удалась: %s: %s", type(exc).__name__, exc)
        await callback.answer(TEXT_ERROR, show_alert=True)


@router.callback_query(F.data.startswith("mode:"))
async def cb_mode(callback: CallbackQuery, bot: Bot) -> None:
    """Стартовый экран: быстрые режимы одним тапом."""
    uid = callback.from_user.id if callback.from_user else None
    if uid is None:
        await callback.answer()
        return
    mode = (callback.data or "").split(":", 1)[1]
    if mode == "help":
        await callback.answer()
        await cmd_help(callback.message)
        return
    if mode == "pack":
        pack_sessions.setdefault(uid, [])
        await callback.answer()
        await callback.message.answer(
            f"📦 Пак: пришли до {MAX_PACK_PHOTOS} фото одним альбомом или по одному. "
            "Потом /packdone — соберу ZIP."
        )
        return
    if mode not in ("asset", "sprite", "sheet"):
        await callback.answer()
        return
    _quick_mode[uid] = mode
    if mode == "sheet":
        _sheet_sessions.add(uid)
    await callback.answer()
    await callback.message.answer(QUICK_HINTS[mode] + "\n/cancel — отмена.")


@router.callback_query(F.data.startswith("export:"))
async def cb_export(callback: CallbackQuery, bot: Bot) -> None:
    """Экспорт: стикер (способ доставки) и водяной знак (на результат)."""
    loaded = _load(callback)
    if loaded is None:
        await _stale(callback)
        return
    chat_id, message_id, entry = loaded
    action = (callback.data or "").split(":", 1)[-1]
    if action == "sticker":
        settings = replace(entry.settings, sticker=not entry.settings.sticker)
        store.put(chat_id, message_id, entry.source, settings,
                  custom_palette=entry.custom_palette, view=entry.view)
        await bot.edit_message_reply_markup(
            chat_id=chat_id, message_id=message_id,
            reply_markup=_keyboard(settings, entry.view),
        )
        await callback.answer(
            "🧩 Стикер включён: «📎 PNG» отдаст файл 512 px"
            + (" с прозрачным фоном" if settings.cut_bg else "")
        )
        return
    if action == "watermark":
        settings = replace(entry.settings, watermark=not entry.settings.watermark)
        await _apply(callback, bot, chat_id, message_id, entry, settings)
        return
    await callback.answer()


@router.callback_query(F.data == "reset_all")
async def cb_reset_all(callback: CallbackQuery, bot: Bot) -> None:
    """Полный сброс настроек к значениям по умолчанию."""
    loaded = _load(callback)
    if loaded is None:
        await _stale(callback)
        return
    chat_id, message_id, entry = loaded
    fresh = Settings()
    await _apply(callback, bot, chat_id, message_id, entry, fresh, view="main",
                 toast="Все настройки сброшены")


# ---------------------------------------------------------------- ассет-паки


@router.message(Command("pack"))
async def cmd_pack(message: Message) -> None:
    uid = _user_ok(message)
    if uid is None:
        return
    chats.touch(message.chat.id)
    if uid in pack_sessions:
        count = len(pack_sessions[uid])
        await message.answer(
            f"🧱 Сессия пака уже идёт: {count}/{MAX_PACK_PHOTOS} фото.\n"
            "/packdone — собрать, /packcancel — отмена, /packset — настройки."
        )
        return
    pack_sessions[uid] = []
    await message.answer(
        "🧱 Режим ассет-пака включён.\n\n"
        f"Пришли фото-текстуры — альбомом или по одному (до {MAX_PACK_PHOTOS}).\n"
        "Каждое станет бесшовным тайлом; индивидуальные настройки пикселизации "
        "в этом режиме не применяются — пак собирается по общим настройкам.\n\n"
        "/packdone — собрать пак (zip + превью)\n"
        "/packset — настройки (размер, бесшовность, палитра, дизеринг)\n"
        "/packcancel — отмена"
    )


@router.message(Command("packdone"))
async def cmd_packdone(message: Message, bot: Bot) -> None:
    uid = _user_ok(message)
    if uid is None:
        return
    sources = pop_photos(uid)
    if not sources:
        await message.answer("Сессия пака пуста. /pack — начать заново.")
        return
    settings = pack_settings.get(uid) or PackSettings()
    custom = None
    if settings.palette == "custom":
        custom = custom_palettes.get(uid)
        if custom is None:
            pack_sessions[uid] = sources  # сессия не потерялась
            await message.answer("Своя палитра не задана — /palette. Сессия сохранена.")
            return
    expected = 16 * settings.variants if settings.autotile and len(sources) == 2 else len(sources) * settings.variants
    await bot.send_message(message.chat.id, f"🧱 Собираю пак: {expected} тайлов…")
    async with _jobs:
        zip_bytes, preview = await asyncio.to_thread(build_asset_pack, sources, settings, custom)
    await bot.send_document(
        chat_id=message.chat.id,
        document=BufferedInputFile(zip_bytes, filename=f"asset_pack_{settings.grid}x{settings.grid}.zip"),
        caption=(
            f"📦 {f'{16 * settings.variants} авто-тайлов (карта 4×4)' if settings.autotile and len(sources) == 2 else f'{len(sources) * settings.variants} тайлов'} · "
            f"{settings.grid}×{settings.grid} · бесшовность: {settings.seam_label()} · "
            f"{settings.palette_label()} · вариантов: {settings.variants} · "
            f"Tiled/NotTiled атлас · расширенный: {'вкл (extras/)' if settings.extended else 'выкл'}"
        ),
    )
    atlas_caption = (
        "🖼 Карта 16 переходов: ВЛ/ВП/НЛ/НП — какой угол относится к материалу B"
        if settings.autotile and len(sources) == 2
        else "🖼 Атлас: номера и имена тайлов; это содержимое tileset.png"
    )
    await bot.send_photo(
        chat_id=message.chat.id,
        photo=BufferedInputFile(preview, filename="atlas_preview.png"),
        caption=atlas_caption,
    )
    seam_preview = _zip_entry(zip_bytes, "seam_preview.png")
    if seam_preview is not None:
        await bot.send_photo(
            chat_id=message.chat.id,
            photo=BufferedInputFile(seam_preview, filename="seam_preview.png"),
            caption="🔀 Проверка шва 3×3: один и тот же тайл повторён. "
                    "Это не набор углов, а тест стыков.",
        )


@router.message(Command("packcancel"))
async def cmd_packcancel(message: Message) -> None:
    uid = _user_ok(message)
    if uid is None:
        return
    dropped = pop_photos(uid)
    await message.answer(
        f"🧱 Сессия отменена, забыты фото: {len(dropped)} шт." if dropped else "Активной сессии пака нет."
    )


@router.message(Command("packset"))
async def cmd_packset(message: Message, bot: Bot) -> None:
    uid = _user_ok(message)
    if uid is None:
        return
    chats.touch(message.chat.id)
    settings = pack_settings.get(uid) or PackSettings()
    try:
        async with _jobs:
            preview = await asyncio.to_thread(build_settings_preview, settings)
        await bot.send_photo(
            message.chat.id,
            BufferedInputFile(preview, filename="settings_preview.png"),
            caption=_pack_text(settings),
            reply_markup=_pack_keyboard(settings),
        )
    except Exception as exc:  # noqa: BLE001 — панель должна открыться даже без превью
        logger.warning("предпросмотр настроек не собрался: %s", exc)
        await message.answer(_pack_text(settings), reply_markup=_pack_keyboard(settings))


def _zip_entry(zip_bytes: bytes, name: str) -> bytes | None:
    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
            return archive.read(name)
    except (KeyError, zipfile.BadZipFile):
        return None


def _pack_text(settings: PackSettings) -> str:
    return (
        "🧱 Настройки ассет-пака\n\n"
        f"Размер тайла: {settings.grid}×{settings.grid}\n"
        f"Бесшовность: {settings.seam_label()}\n"
        f"Палитра: {settings.palette_label()} ({PALETTE_METHOD_LABELS.get(settings.palette_method, settings.palette_method)})\n"
        f"Дизеринг: {settings.dither_label()}\n"
        f"Авто-тайлы: {('16 переходов, ' + ('углы' if settings.autotile_style == 'corner' else 'стороны')) if settings.autotile else 'выкл'}\n"
        f"Варианты тайлов: {settings.variants} (случайный кроп; 1 = центр)\n"
        f"Расширенный пак: {'вкл (extras/)' if settings.extended else 'выкл'}\n"
        "Авто-тайлы требуют ровно 2 фото; в архиве карта 4×4 и autotile.json.\n"
        "В простом паке только tileset.png + tileset.tsx/.json для Tiled/NotTiled.\n\n"
        "Тайлы — квадратные PNG 1:1 натурального размера (без апскейла, "
        "движки масштабируют сами), бесшовные.\n"
        "Это живой предпросмотр: кнопки сразу меняют картинку, ↩️ Отменить "
        "возвращает прошлое значение.\n"
        "/pack — начать, /packdone — собрать, /packcancel — отмена."
    )


def _pack_keyboard(settings: PackSettings) -> InlineKeyboardMarkup:
    grid_row = [
        InlineKeyboardButton(
            text=_mark(f"{grid}×{grid}", settings.grid == grid), callback_data=f"pk:grid:{grid}"
        )
        for grid in PACK_GRIDS
    ]
    seam_buttons = [
        InlineKeyboardButton(
            text=_mark(SEAM_LABELS[key], settings.seam == key), callback_data=f"pk:seam:{key}"
        )
        for key in SEAM_MODES
    ]
    seam_rows = [seam_buttons[i:i + 3] for i in range(0, len(seam_buttons), 3)]
    palette_buttons = []
    for key in ("auto", "custom", *FIXED_PALETTES.keys()):
        if key == "auto":
            label = "Авто (общая)"
        elif key == "custom":
            label = "Свои"
        else:
            label = PALETTE_LABELS[key]
        palette_buttons.append(
            InlineKeyboardButton(
                text=_mark(label, settings.palette == key), callback_data=f"pk:pal:{key}"
            )
        )
    palette_rows = [palette_buttons[i : i + 3] for i in range(0, len(palette_buttons), 3)]
    dither_row = [
        InlineKeyboardButton(
            text=f"Дизеринг: {settings.dither_label()}", callback_data="pk:dither"
        ),
        InlineKeyboardButton(
            text=_mark("🧩 Авто-тайлы (2 фото)", settings.autotile), callback_data="pk:autotile"
        ),
    ]
    method_row = [InlineKeyboardButton(
        text=f"Метод палитры: {PALETTE_METHOD_LABELS.get(settings.palette_method, 'K-means')}",
        callback_data="pk:pmethod",
    )]
    style_row = [InlineKeyboardButton(
        text=f"Схема авто-тайлов: {'углы' if settings.autotile_style == 'corner' else 'стороны'}",
        callback_data="pk:astyle",
    )]
    variants_row = [InlineKeyboardButton(
        text=f"Варианты тайлов: {settings.variants}",
        callback_data="pk:variants",
    )]
    extended_row = [InlineKeyboardButton(
        text=f"Расширенный пак: {'вкл' if settings.extended else 'выкл'}",
        callback_data="pk:extended",
    )]
    history_row = [
        InlineKeyboardButton(text="↩️ Отменить", callback_data="pk:undo"),
        InlineKeyboardButton(text="↺ Сброс", callback_data="pk:reset"),
    ]
    return InlineKeyboardMarkup(
        inline_keyboard=[
            grid_row, *seam_rows, dither_row, method_row, style_row,
            variants_row, extended_row, *palette_rows, history_row
        ]
    )


@router.callback_query(F.data.startswith("pk:"))
async def cb_pack_set(callback: CallbackQuery) -> None:
    """Панель настроек ассет-пака: размер, бесшовность, палитра, дизеринг."""
    uid = callback.from_user.id if callback.from_user else None
    if uid is None:
        await callback.answer()
        return
    parts = (callback.data or "").split(":")
    settings = pack_settings.get(uid) or PackSettings()
    if len(parts) == 2 and parts[1] == "undo":
        stack = _pack_history.get(uid, [])
        if not stack:
            await callback.answer("Отменять нечего", show_alert=True)
            return
        settings = stack.pop()
        pack_settings.put(uid, settings)
        await callback.answer("Настройка отменена")
        await _edit_pack_panel(callback, settings)
        return
    if len(parts) == 2 and parts[1] == "reset":
        _push_pack_history(uid, settings)
        settings = PackSettings()
        pack_settings.put(uid, settings)
        await callback.answer("Настройки сброшены")
        await _edit_pack_panel(callback, settings)
        return
    _push_pack_history(uid, settings)
    if len(parts) == 3 and parts[1] == "grid" and parts[2].isdigit() and int(parts[2]) in PACK_GRIDS:
        settings.grid = int(parts[2])
    elif len(parts) == 3 and parts[1] == "seam" and parts[2] in SEAM_MODES:
        settings.seam = parts[2]
    elif len(parts) == 3 and parts[1] == "pal" and (parts[2] in ("auto", "custom") or parts[2] in FIXED_PALETTES):
        settings.palette = parts[2]
    elif len(parts) == 2 and parts[1] == "dither":
        modes = list(DITHER_MODES)
        settings.dither = modes[(modes.index(settings.dither) + 1) % len(modes)] if settings.dither in modes else modes[1]
    elif len(parts) == 2 and parts[1] == "autotile":
        settings.autotile = not settings.autotile
    elif len(parts) == 2 and parts[1] == "pmethod":
        methods = list(PALETTE_METHODS)
        index = methods.index(settings.palette_method) if settings.palette_method in methods else 0
        settings.palette_method = methods[(index + 1) % len(methods)]
    elif len(parts) == 2 and parts[1] == "astyle":
        settings.autotile_style = "edge" if settings.autotile_style == "corner" else "corner"
    elif len(parts) == 2 and parts[1] == "variants":
        values = list(PACK_VARIANTS)
        index = values.index(settings.variants) if settings.variants in values else 0
        settings.variants = values[(index + 1) % len(values)]
    elif len(parts) == 2 and parts[1] == "extended":
        settings.extended = not settings.extended
    else:
        await callback.answer()
        return
    pack_settings.put(uid, settings)
    await _edit_pack_panel(callback, settings)
    await callback.answer()


def _push_pack_history(uid: int, settings: PackSettings) -> None:
    stack = _pack_history.setdefault(uid, [])
    stack.append(replace(settings))
    del stack[:-20]


async def _edit_pack_panel(callback: CallbackQuery, settings: PackSettings) -> None:
    """Перерисовать панель: фото-превью, если оно есть, иначе текст."""
    message = callback.message
    preview = None
    try:
        preview = await asyncio.to_thread(build_settings_preview, settings)
    except Exception as exc:  # noqa: BLE001
        logger.warning("предпросмотр настроек не собрался: %s", exc)
    if preview is not None and getattr(message, "photo", None):
        try:
            await message.edit_media(
                InputMediaPhoto(
                    media=BufferedInputFile(preview, filename="settings_preview.png"),
                    caption=_pack_text(settings),
                ),
                reply_markup=_pack_keyboard(settings),
            )
            return
        except TelegramBadRequest:
            pass
    try:
        await message.edit_text(_pack_text(settings), reply_markup=_pack_keyboard(settings))
    except TelegramBadRequest:
        pass  # «message is not modified» и подобное


# ---------------------------------------------------------------- демо-исходник


async def _get_demo_source() -> bytes:
    global _demo_source
    if _demo_source is None:
        async with _jobs:
            if _demo_source is None:
                _demo_source = await asyncio.to_thread(
                    lambda: encode_source(build_demo_image())
                )
    return _demo_source


# ---------------------------------------------------------------- общие помощники


def _load(callback: CallbackQuery):
    """Найти запись состояния по сообщению с кнопками; None, если недоступна."""
    message = callback.message
    if not isinstance(message, Message):
        return None
    chats.touch(message.chat.id)
    entry = store.get(message.chat.id, message.message_id)
    if entry is None:
        return None
    return message.chat.id, message.message_id, entry


async def _stale(callback: CallbackQuery) -> None:
    await callback.answer(TEXT_STALE, show_alert=True)


async def _render_and_edit(
    bot: Bot,
    chat_id: int,
    message_id: int,
    entry,
    settings: Settings,
    custom_palette: tuple | None = None,
    view: str | None = None,
) -> bool:
    """Рендер + edit_message_media + сохранение настроек. False — не удалось."""
    if custom_palette is None:
        custom_palette = entry.custom_palette
    if view is None:
        view = entry.view
    async with _jobs:
        png = await asyncio.to_thread(render, entry.source, settings, custom_palette, flatten=True)
    try:
        await bot.edit_message_media(
            chat_id=chat_id,
            message_id=message_id,
            media=InputMediaPhoto(
                media=BufferedInputFile(png, filename="pixel_art.png"),
                caption=_caption(settings),
            ),
            reply_markup=_keyboard(settings, view),
        )
    except TelegramBadRequest as exc:
        if "not modified" in str(exc).lower():
            pass  # та же картинка и та же клавиатура — не ошибка
        else:
            logger.warning("edit_message_media не удался: %s", exc)
            return False
    store.put(chat_id, message_id, entry.source, settings, custom_palette=custom_palette, view=view)
    _recent_entry[chat_id] = (chat_id, message_id)
    return True


async def _apply(
    callback: CallbackQuery,
    bot: Bot,
    chat_id: int,
    message_id: int,
    entry,
    settings: Settings,
    custom_palette: tuple | None = None,
    toast: str | None = None,
    view: str | None = None,
) -> None:
    """Перерисовать результат по кнопке; ответить тостом или ошибкой."""
    if await _render_and_edit(bot, chat_id, message_id, entry, settings, custom_palette, view):
        await callback.answer(toast)
    else:
        await callback.answer(TEXT_ERROR, show_alert=True)


def _mark(text: str, active: bool) -> str:
    return f"{text} ✓" if active else text


def _start_keyboard() -> InlineKeyboardMarkup:
    """Стартовый экран: четыре режима и справка, всё в один тап."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="⚡ Быстрый ассет", callback_data="mode:asset"),
                InlineKeyboardButton(text="🖼 Спрайт", callback_data="mode:sprite"),
            ],
            [
                InlineKeyboardButton(text="🎞 Спрайт-лист", callback_data="mode:sheet"),
                InlineKeyboardButton(text="📦 Пак из фото", callback_data="mode:pack"),
            ],
            [InlineKeyboardButton(text="❓ Как пользоваться", callback_data="mode:help")],
        ]
    )


def _keyboard(settings: Settings, view: str = "main") -> InlineKeyboardMarkup:
    """Клавиатура-категории: главный экран и подменю с «⬅️ В меню»."""
    back = [[InlineKeyboardButton(text="⬅️ В меню", callback_data="menu:main")]]
    if view == "palettes":
        labels = []
        for key in [*PALETTE_ORDER, "custom"]:
            if key == "auto":
                label = f"Авто ({settings.n_colors})"
            elif key == "custom":
                label = "Свои"
            else:
                label = PALETTE_LABELS[key]
            labels.append((_mark(label, settings.palette == key), key))
        keyboard = [
            [InlineKeyboardButton(text=text, callback_data=f"pal:{key}") for text, key in labels[i : i + 3]]
            for i in range(0, len(labels), 3)
        ]
        keyboard.append([
            InlineKeyboardButton(
                text=f"Метод: {PALETTE_METHOD_LABELS.get(settings.palette_method, 'K-means')}",
                callback_data="pal:method"),
        ])
        keyboard.append([
            InlineKeyboardButton(text="Больше цветов", callback_data="more"),
            InlineKeyboardButton(text="Меньше цветов", callback_data="less"),
        ])
        return InlineKeyboardMarkup(inline_keyboard=keyboard + back)
    if view == "adjust":
        return InlineKeyboardMarkup(
            inline_keyboard=[
                [InlineKeyboardButton(
                    text=f"Дизеринг: {'вкл' if settings.dither else 'выкл'}", callback_data="dither")],
                [InlineKeyboardButton(text="Контраст −", callback_data="adj:con:m"),
                 InlineKeyboardButton(text="Контраст +", callback_data="adj:con:p")],
                [InlineKeyboardButton(text="Насыщ −", callback_data="adj:sat:m"),
                 InlineKeyboardButton(text="Насыщ +", callback_data="adj:sat:p")],
                [InlineKeyboardButton(text="Резк −", callback_data="adj:shp:m"),
                 InlineKeyboardButton(text="Резк +", callback_data="adj:shp:p")],
                [InlineKeyboardButton(
                    text=_mark("Чёткость деталей", settings.details),
                    callback_data="adj:details")],
                [InlineKeyboardButton(text="↺ Сброс корр.", callback_data="adj_reset")],
                *back,
            ]
        )
    if view == "grid":
        current = _effective_grid(settings)
        return InlineKeyboardMarkup(
            inline_keyboard=[
                [InlineKeyboardButton(text=f"Сетка − ({current})", callback_data="grid:m"),
                 InlineKeyboardButton(text=f"Сетка + ({current})", callback_data="grid:p")],
                [InlineKeyboardButton(text="💾 Сделать моим", callback_data="grid:mine"),
                 InlineKeyboardButton(text="⌨️ Ввести число…", callback_data="grid:ask")],
                *back,
            ]
        )
    if view == "effects":
        return InlineKeyboardMarkup(
            inline_keyboard=[
                [InlineKeyboardButton(text="Обводка: " + _OUTLINE_LABELS.get(settings.outline, "выкл"),
                                      callback_data="eff:outline"),
                 InlineKeyboardButton(text=_mark("CRT", settings.crt), callback_data="eff:crt"),
                 InlineKeyboardButton(text=_mark("Зерно", settings.grain), callback_data="eff:grain")],
                [InlineKeyboardButton(text=_mark("#️⃣ Показать сетку", settings.show_grid), callback_data="eff:grid")],
                *back,
            ]
        )
    if view == "frame":
        crop_labels = {
            "off": "Весь кадр",
            "fill": "Объект крупно",
            "pad": "Объект с полем",
        }
        return InlineKeyboardMarkup(
            inline_keyboard=[
                [InlineKeyboardButton(
                    text=_mark("✂️ Фон: " + ("вырезать" if settings.cut_bg else "не вырезать"),
                               settings.cut_bg),
                    callback_data="frame:bg")],
                [InlineKeyboardButton(
                    text=f"🎯 Кадр: {crop_labels[settings.crop_mode] if settings.crop_mode in crop_labels else 'Весь кадр'}",
                    callback_data="frame:crop")],
                [InlineKeyboardButton(text="🧱 Бесшовный: " + SEAM_LABELS.get(settings.seamless, "выкл"),
                                      callback_data="frame:seamless")],
                [InlineKeyboardButton(text="🧵 Все технологии швов", callback_data="menu:seam"),
                 InlineKeyboardButton(text="🔀 Проверка 3×3", callback_data="frame:tiled")],
                *back,
            ]
        )
    if view == "seam":
        short = (
            "auto", "random", "quilt", "blend", "feather", "cut",
            "periodic", "mirror", "off",
        )
        rows = []
        for index in range(0, len(short), 2):
            row = []
            for mode in short[index:index + 2]:
                row.append(InlineKeyboardButton(
                    text=_mark(SEAM_LABELS[mode], settings.seamless == mode),
                    callback_data=f"seam:{mode}",
                ))
            rows.append(row)
        return InlineKeyboardMarkup(
            inline_keyboard=[
                *rows,
                [InlineKeyboardButton(text="🔀 Проверка 3×3 (стыки)", callback_data="frame:tiled")],
                *back,
            ]
        )
    if view == "export":
        return InlineKeyboardMarkup(
            inline_keyboard=[
                [InlineKeyboardButton(text="🔖 Запомнить", callback_data="fav_save"),
                 InlineKeyboardButton(text="📎 PNG", callback_data="download")],
                [InlineKeyboardButton(text=_mark("🧩 Стикер 512", settings.sticker), callback_data="export:sticker"),
                 InlineKeyboardButton(text=_mark("💧 Водяной знак", settings.watermark), callback_data="export:watermark")],
                [InlineKeyboardButton(text="🧪 Расширенный пак (PBR/palette)", callback_data="qa:extended")],
                *back,
            ]
        )
    # main
    palette_done = settings.palette != "auto" or settings.n_colors != 16
    adjust_done = (
        settings.dither
        or settings.contrast != DEFAULT_CONTRAST
        or settings.saturation != DEFAULT_SATURATION
        or settings.sharpness != DEFAULT_SHARPNESS
    )
    effects_done = settings.outline != "off" or settings.crt or settings.grain or settings.show_grid
    frame_done = settings.cut_bg or settings.crop_mode != "off" or settings.seamless != "off"
    export_done = settings.sticker or settings.watermark
    size_row = [
        InlineKeyboardButton(
            text=_mark(SIZE_LABELS[key], settings.pixel_size == key),
            callback_data=f"size:{key}",
        )
        for key in SIZE_ORDER
    ]
    size_row.append(
        InlineKeyboardButton(
            text=_mark("📏 Свой", settings.pixel_size == "custom"),
            callback_data="size:custom",
        )
    )
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="📦 Собрать ассет", callback_data="qa:pack"),
                InlineKeyboardButton(text="🖼 Спрайт", callback_data="qa:sprite"),
                InlineKeyboardButton(text="⚡ Быстрый", callback_data="qa:quick"),
            ],
            size_row,
            [
                InlineKeyboardButton(text=_mark("🎨 Палитры", palette_done), callback_data="menu:palettes"),
                InlineKeyboardButton(text=_mark("🎛 Коррекции", adjust_done), callback_data="menu:adjust"),
                InlineKeyboardButton(text=_mark("✨ Эффекты", effects_done), callback_data="menu:effects"),
            ],
            [
                InlineKeyboardButton(text=_mark("🖼 Кадр", frame_done), callback_data="menu:frame"),
                InlineKeyboardButton(text="🧵 Швы", callback_data="menu:seam"),
                InlineKeyboardButton(text=_mark("📤 Экспорт", export_done), callback_data="menu:export"),
            ],
            [
                InlineKeyboardButton(text="🎲 Другой стиль", callback_data="random"),
                InlineKeyboardButton(text="🎲 Демо", callback_data="demo"),
                InlineKeyboardButton(text="↺ Сброс", callback_data="reset_all"),
            ],
        ]
    )


def _grid_label(settings: Settings) -> str:
    """Размер сетки для подписи: пресет или свой уровень."""
    if settings.pixel_size == "custom":
        return f"{settings.custom_grid} px (свой)"
    return f"{GRID_BY_SIZE[settings.pixel_size]} px"


def _caption(settings: Settings) -> str:
    palette_label = (
        f"Авто ({settings.n_colors})" if settings.palette == "auto" else (
            "Свои" if settings.palette == "custom" else PALETTE_LABELS[settings.palette]
        )
    )
    dither_short = DITHER_LABELS.get(settings.dither, settings.dither)
    method = PALETTE_METHOD_LABELS.get(settings.palette_method, "K-means")
    text = f"🎮 {_grid_label(settings)} · {palette_label} ({method}) · дизеринг: {dither_short}"
    extras = []
    if settings.cut_bg:
        extras.append("фон вырезан")
    if settings.crop_mode == "fill":
        extras.append("объект крупно")
    elif settings.crop_mode == "pad":
        extras.append("объект с полем")
    if settings.seamless != "off":
        extras.append("шов: " + SEAM_LABELS.get(settings.seamless, settings.seamless))
    if settings.outline != "off":
        extras.append("обводка " + _OUTLINE_LABELS[settings.outline])
    if settings.contrast != DEFAULT_CONTRAST:
        extras.append(f"контраст {settings.contrast:g}")
    if settings.saturation != DEFAULT_SATURATION:
        extras.append(f"насыщ {settings.saturation:g}")
    if settings.sharpness != DEFAULT_SHARPNESS:
        extras.append(f"резкость {settings.sharpness:g}")
    if extras:
        text += " · " + ", ".join(extras)
    return text


def _describe_settings(settings: Settings) -> str:
    return _caption(settings)


def _filename(settings: Settings) -> str:
    return f"asset_{settings.pixel_size}_{settings.palette}.png"


def _allow_rate(user_id: int) -> bool:
    """Антиспам в памяти: не более 1 фото в RATE_LIMIT_SECONDS на пользователя."""
    now = time.monotonic()
    last = _last_photo_at.get(user_id)
    if last is not None and now - last < RATE_LIMIT_SECONDS:
        return False
    _last_photo_at[user_id] = now
    if len(_last_photo_at) > 10_000:  # страховка от роста словаря
        cutoff = now - 300.0
        for uid in [uid for uid, ts in _last_photo_at.items() if ts < cutoff]:
            _last_photo_at.pop(uid, None)
    return True


def _claim_album(group_id: str) -> bool:
    """True для первого фото альбома, False для остальных (LRU на 100 групп)."""
    if group_id in _albums_seen:
        return False
    _albums_seen[group_id] = None
    _albums_seen.move_to_end(group_id)
    while len(_albums_seen) > 100:
        _albums_seen.popitem(last=False)
    return True


async def periodic_purge() -> None:
    """Фоновая чистка истёкших записей состояния (раз в 5 минут, экономия RAM)."""
    from .admin import prune_daily

    while True:
        await asyncio.sleep(300)
        try:
            removed = store.purge_expired()
            if removed:
                logger.info("очищено истёкших записей: %d", removed)
            pack_removed = purge_pack_sessions()
            if pack_removed:
                logger.info("очищено истёкших сессий пака: %d", pack_removed)
            prune_daily()
        except Exception:
            logger.exception("ошибка очистки состояния")


# ---------------------------------------------------------------- глобальные ошибки


@router.error()
async def on_error(event: ErrorEvent) -> None:
    """Пользователю — понятная строка без трейсбэков; в лог — только тип ошибки."""
    exception = event.exception
    logger.error("необработанная ошибка: %s: %s", type(exception).__name__, exception)
    update = event.update
    try:
        if update.callback_query is not None:
            await update.callback_query.answer(TEXT_ERROR, show_alert=True)
        elif update.message is not None:
            await update.message.answer(TEXT_ERROR)
    except Exception:  # noqa: BLE001 — не роняем диспетчер на ответе об ошибке
        logger.warning("не удалось сообщить пользователю об ошибке")
