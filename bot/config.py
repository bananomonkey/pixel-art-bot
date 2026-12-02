"""Конфигурация: переменные окружения и константы.

Обязательная переменная — BOT_TOKEN. Необязательные:
ADMIN_IDS — запятая-разделённые Telegram ID админов (панель и рассылки).
"""

import os

# --- обязательное ---
BOT_TOKEN = os.getenv("BOT_TOKEN")

# --- админы (панель /admin, рассылки) ---
def parse_admin_ids(raw: str) -> tuple[int, ...]:
    """'111, 222' -> (111, 222); мусор и дубли игнорируются."""
    ids: list[int] = []
    for part in (raw or "").replace(";", ",").replace(" ", ",").split(","):
        part = part.strip()
        if part.isdigit() and int(part) > 0:
            ids.append(int(part))
    return tuple(dict.fromkeys(ids))


ADMIN_IDS = parse_admin_ids(os.getenv("ADMIN_IDS", ""))

# --- ограничения входных файлов ---
MAX_FILE_SIZE = 20 * 1024 * 1024  # не более 20 МБ на файл
MAX_IMAGE_SIDE = 4000  # не более 4000 px по большей стороне

# --- память: всё в RAM, на диск ничего не пишем ---
SOURCE_MAX_SIDE = 1024  # исходник хранится уменьшенным до 1024 px по большей стороне
RESULT_MAX_SIDE = 1024  # большая сторона результата ~1024 px (целое кратное сетки)


def _env_int(name: str, default: int, low: int, high: int) -> int:
    """Целое из окружения с клампом; мусор -> default."""
    raw = (os.getenv(name) or "").strip()
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(low, min(high, value))


# --- состояние ---
# Сессия живёт сутки по умолчанию (раньше было 30 минут). Настраивается
# SESSION_TTL_HOURS; значение зажимается в 1..168 часов.
SESSION_TTL_HOURS = _env_int("SESSION_TTL_HOURS", 24, 1, 168)
STATE_MAX_ENTRIES = _env_int("SESSION_MAX_ENTRIES", 400, 50, 2000)
STATE_TTL_SECONDS = SESSION_TTL_HOURS * 3600  # скользящий TTL записи
PACK_SESSION_TTL_SECONDS = SESSION_TTL_HOURS * 3600  # незавершённый пак тоже не вечен

# --- устойчивость ---
RATE_LIMIT_SECONDS = 3.0  # не более 1 фото в 3 секунды на пользователя
MAX_CONCURRENT_JOBS = 2  # глобальный семафор обработки

# --- формат хранения исходника в памяти ---
STORAGE_JPEG_QUALITY = 92

# --- рассылки (админ-панель) ---
CHATS_MAX_ENTRIES = 10_000  # LRU-реестр чатов для рассылок
BROADCAST_MAX_ACTIVE = 20  # максимум одновременных рассылок
BROADCAST_MIN_INTERVAL = 60.0  # секунд (минимум — 1 минута)
BROADCAST_MAX_INTERVAL = 30 * 86400.0  # секунд (максимум — 30 дней)
BROADCAST_SEND_RATE = 20  # сообщений в секунду (лимит Telegram ~30)
BROADCAST_TICK = 5.0  # период опроса расписания воркером
TEMPLATES_MAX = 20  # шаблоны постов
TARGETED_MAX_DAYS = 30  # «разово активным за N дней»
DAILY_STATS_DAYS = 30  # глубина дневной статистики

# --- пользовательские функции ---
USER_STORE_MAX_ENTRIES = 2000  # LRU для любимых стилей и своих палитр
PALETTE_MAX_COLORS = 64  # максимум цветов в своей палитре

# --- коррекции изображения (кнопки ±) ---
DEFAULT_CONTRAST = 1.1
DEFAULT_SATURATION = 1.15
DEFAULT_SHARPNESS = 1.0
CONTRAST_RANGE = (0.6, 2.0)
SATURATION_RANGE = (0.4, 2.2)
SHARPNESS_RANGE = (0.5, 3.0)
ADJUSTMENT_STEP = 0.2  # контраст и насыщенность
SHARPNESS_STEP = 0.25  # резкость

# --- фон и кадр ---
DEFAULT_BG_TOLERANCE = 48  # евклидово RGB-расстояние до цвета фона
BG_TOLERANCE_RANGE = (16, 160)
BG_TOLERANCE_STEP = 16
DEFAULT_PADDING = 10  # отступ вокруг объекта, % от большей стороны bbox
PADDING_RANGE = (0, 40)
PADDING_STEP = 5
UNIFORM_TRIM_TOLERANCE = 16  # для авто-кадра без вырезки фона

# --- эффекты и экспорт ---
CRT_STEP = 4  # сканлайн каждые N строк результата
STICKER_MAX_SIDE = 512
WATERMARK_TEXT = os.getenv("WATERMARK_TEXT", "@pixelartphoto_bot")

# --- свой уровень пикселизации ---
GRID_MIN = 8  # минимальный размер сетки по большой стороне
GRID_MAX = 256  # максимальный
MAX_SHEET_FRAMES = 12  # кадров в спрайт-листе
DEFAULT_CUSTOM_GRID = 96  # значение до ввода своего числа

# --- генерация ассетов ---
ASSET_MAX_PHOTOS = 24  # фото в одном паке/сессии
SPRITE_EXPORT_SCALES = (1, 2, 4, 8)  # множители PNG для спрайта
PBR_STRENGTH = 2.0  # сила normal map
SPRITESHEET_MAX_FRAMES = 24  # кадров в спрайт-листе
DEFAULT_PALETTE_METHOD = "kmeans"  # kmeans | median | octree
