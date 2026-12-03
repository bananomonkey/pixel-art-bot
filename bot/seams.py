"""Бесшовность текстур: набор независимых алгоритмов на numpy, без ИИ.

Все функции работают с массивом (h, w, 3) и возвращают (h, w, 3) float/uint8.
Края тайла считаются соседними (тор), поэтому качество проверяется метрикой
``seam_score``: средним перепадом цвета через замыкание.

Режимы:
  off       — ничего не делать;
  blend     — циклический сдвиг на полтайла + ромбовидная маска (быстро);
  feather   — сдвиг + узкая полоса кросс-фейда у краёв (мягко, без «призрака»);
  mirror    — зеркальная мозаика (идеально для плитки и симметричных узоров);
  periodic  — спектральное разложение Moisan: убирает низкочастотный перекос
              яркости, оставляя текстуру (FFT, без внешних зависимостей);
  cut       — минимальный шов: полоса-донор из центра, границы которой идут
              по пути минимальной ошибки (резко, детали не размываются);
  auto      — flatten + periodic + cut по обеим осям (максимальное качество).
"""

import math
import zlib

import numpy as np

SEAM_MODES: tuple[str, ...] = (
    "auto", "random", "quilt", "blend", "feather", "cut", "periodic", "mirror", "off"
)
SEAM_LABELS: dict[str, str] = {
    "auto": "Авто (максимум)",
    "random": "Рандом (анти-симметрия)",
    "quilt": "Пэчворк (quilting)",
    "blend": "Блендинг",
    "feather": "Кросс-фейд",
    "cut": "Мин-шов",
    "periodic": "Периодизация",
    "mirror": "Зеркало (симметрия)",
    "off": "Выкл",
}


# ------------------------------------------------------------------ метрика шва


def seam_score(arr: np.ndarray) -> float:
    """Средний перепад через замыкание тайла, 0..1 (меньше — лучше).

    Учитываются четыре пары краёв: верх/низ и лево/право. Для RGBA
    прозрачность игнорируется.
    """
    a = np.asarray(arr, dtype=np.float64)[..., :3]
    h, w = a.shape[:2]
    if h < 2 or w < 2:
        return 0.0
    horizontal = np.abs(a[:, 0] - a[:, -1]).mean()
    vertical = np.abs(a[0, :] - a[-1, :]).mean()
    return float((horizontal + vertical) / 510.0)


# ------------------------------------------------------------------ базовые режимы


def offset_blend(arr: np.ndarray) -> np.ndarray:
    """Сдвиг на полтайла и ромбовидная маска: края совпадают по построению."""
    a = np.asarray(arr, dtype=np.float64)
    h, w = a.shape[:2]
    rolled = np.roll(a, (h // 2, w // 2), axis=(0, 1))
    yy, xx = np.mgrid[0:h, 0:w]
    dy = np.minimum(yy, h - 1 - yy) / max(h / 2, 1)
    dx = np.minimum(xx, w - 1 - xx) / max(w / 2, 1)
    mask = np.clip(np.minimum(dy, dx), 0.0, 1.0)[..., None]
    return np.clip(a * mask + rolled * (1.0 - mask), 0, 255)


def feather_blend(
    arr: np.ndarray, band: float = 0.2, phase: tuple[float, float] = (0.5, 0.5)
) -> np.ndarray:
    """Кросс-фейд только в краевой полосе: центр остаётся нетронутым.

    phase — доля сдвига по осям. Половина даёт заметный повтор «через центр»;
    для auto берётся золотое сечение, чтобы рисунок не выглядел симметричным.
    Края сходятся при любом сдвиге: соседние тайлы берут соседние пиксели.
    """
    a = np.asarray(arr, dtype=np.float64)
    h, w = a.shape[:2]
    rolled = np.roll(
        a,
        (max(1, int(h * phase[0])), max(1, int(w * phase[1]))),
        axis=(0, 1),
    )
    yy, xx = np.mgrid[0:h, 0:w]
    bx = max(1.0, w * band)
    by = max(1.0, h * band)
    wx = np.clip(np.minimum(xx, w - 1 - xx) / bx, 0.0, 1.0)
    wy = np.clip(np.minimum(yy, h - 1 - yy) / by, 0.0, 1.0)
    mask = np.minimum(wx, wy) ** 1.5
    return np.clip(a * mask[..., None] + rolled * (1.0 - mask[..., None]), 0, 255)


def _random_phase(arr: np.ndarray) -> tuple[float, float]:
    """Детерминированная случайная фаза сдвига для конкретного тайла.

    Не «перемешивает пиксели» (это убило бы текстуру), а меняет место, где
    сходятся края: повтор и симметрия не бросаются в глаза.
    """
    seed = zlib.crc32(np.ascontiguousarray(arr, dtype=np.uint8).tobytes()) or 1
    rng = np.random.default_rng(seed)
    return (0.28 + 0.44 * float(rng.random()), 0.28 + 0.44 * float(rng.random()))


def random_phase_blend(arr: np.ndarray) -> np.ndarray:
    """Периодизация + кросс-фейд со случайной (но стабильной) фазой."""
    phase = _random_phase(arr)
    return feather_blend(periodic_component(flatten_luminance(arr)), phase=phase)


def quilt_tile(
    arr: np.ndarray,
    patch_frac: float = 0.3,
    overlap_frac: float = 0.5,
    candidates: int = 24,
) -> np.ndarray:
    """Patch-based синтез (quilting): тайл собирается из кусков источника.

    Куски берутся из 3×3-размножения, поэтому наложение идёт с запасом по
    краям. Каждый следующий кусок выбирается из случайных кандидатов по
    минимальной ошибке в перекрытии — так рисунок не повторяется, но остаётся
    связным. Финальная периодизация гарантирует бесшовность.
    """
    a = np.asarray(arr, dtype=np.float64)
    h, w = a.shape[:2]
    if h < 12 or w < 12:
        return feather_blend(periodic_component(flatten_luminance(a)))
    patch = max(8, int(min(h, w) * patch_frac))
    patch = min(patch, min(h, w))
    overlap = max(4, int(patch * overlap_frac))
    overlap = min(overlap, patch - 1)
    step = max(1, patch - overlap)
    src = np.tile(a, (3, 3, 1))
    out = np.zeros_like(a)
    filled = np.zeros((h, w), dtype=bool)
    rng = np.random.default_rng(zlib.crc32(np.ascontiguousarray(a, dtype=np.uint8).tobytes()) or 1)
    ys = sorted(set(range(0, max(1, h - patch) + 1, step)) | {max(0, h - patch)})
    xs = sorted(set(range(0, max(1, w - patch) + 1, step)) | {max(0, w - patch)})
    for y in ys:
        for x in xs:
            y2, x2 = min(h, y + patch), min(w, x + patch)
            th, tw = y2 - y, x2 - x
            target = out[y:y2, x:x2]
            mask = filled[y:y2, x:x2]
            best = None
            best_err = np.inf
            for _ in range(candidates):
                cy = int(rng.integers(0, 3 * h - th + 1))
                cx = int(rng.integers(0, 3 * w - tw + 1))
                cand = src[cy:cy + th, cx:cx + tw]
                if mask.any():
                    err = float(((cand[mask] - target[mask]) ** 2).mean())
                else:
                    err = 0.0
                if err < best_err:
                    best_err, best = err, cand
            if best is None:
                continue
            yy, xx = np.mgrid[0:th, 0:tw]
            dist = np.minimum.reduce([yy, th - 1 - yy, xx, tw - 1 - xx])
            alpha = np.clip(dist / max(overlap, 1), 0.0, 1.0)
            alpha[~mask] = 1.0
            target[:] = target * (1 - alpha[..., None]) + best * alpha[..., None]
            filled[y:y2, x:x2] = True
    # страховка: если какой-то пиксель не накрыт — заполнить циклическим сдвигом
    if not filled.all():
        shifted = np.roll(out, (h // 2, w // 2), axis=(0, 1))
        out = np.where(filled[..., None], out, shifted)
    return feather_blend(
        periodic_component(flatten_luminance(out)),
        phase=_random_phase(a),
    )


def mirror_tile(arr: np.ndarray) -> np.ndarray:
    """Калейдоскоп: четверть отражается в 2×2."""
    a = np.asarray(arr, dtype=np.float64)
    h, w = a.shape[:2]
    quarter = a[: math.ceil(h / 2), : math.ceil(w / 2)]
    top = np.concatenate([quarter, quarter[:, ::-1]], axis=1)[:, :w]
    return np.clip(np.concatenate([top, top[::-1, :]], axis=0)[:h], 0, 255)


# ------------------------------------------------------------------ периодизация


def periodic_component(arr: np.ndarray) -> np.ndarray:
    """Периодическая составляющая (Moisan, 2011) через спектральное решение.

    Снимает гладкий «перекос» между противоположными краями. Мелкая текстура
    сохраняется; визуальный шов исчезает без кросс-фейда и без размытия.
    """
    a = np.asarray(arr, dtype=np.float64)
    h, w = a.shape[:2]
    if h < 2 or w < 2:
        return np.clip(a, 0, 255)
    out = np.empty_like(a)
    fy = np.cos(2 * np.pi * np.arange(h) / h)[:, None]
    fx = np.cos(2 * np.pi * np.arange(w) / w)[None, :]
    denom = 2 * fy + 2 * fx - 4
    denom[0, 0] = 1.0
    for channel in range(a.shape[2]):
        u = a[..., channel]
        border = np.zeros_like(u)
        border[0, :] += u[-1, :] - u[0, :]
        border[-1, :] += u[0, :] - u[-1, :]
        border[:, 0] += u[:, -1] - u[:, 0]
        border[:, -1] += u[:, 0] - u[:, -1]
        smooth = np.fft.fft2(border) / denom
        smooth[0, 0] = 0.0
        out[..., channel] = u - np.real(np.fft.ifft2(smooth))
    return np.clip(out, 0, 255)


def flatten_luminance(arr: np.ndarray, sigma_frac: float = 0.07) -> np.ndarray:
    """Выровнять крупные перепады яркости по полю (периодический low-pass)."""
    a = np.asarray(arr, dtype=np.float64)
    h, w = a.shape[:2]
    sigma = max(1.0, sigma_frac * min(h, w))
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    kernel = np.exp(-2 * (np.pi * sigma) ** 2 * (fy ** 2 + fx ** 2))
    lum = a.mean(axis=2)
    low = np.real(np.fft.ifft2(np.fft.fft2(lum) * kernel))
    correction = (low.mean() - low)[..., None]
    return np.clip(a + correction, 0, 255)


# ------------------------------------------------------------------ минимальный шов
# Идея: шов закрывается узкой полосой-донором из центра тайла. Границы полосы
# идут по путям минимальной ошибки, поэтому не режут важные детали; сама полоса
# не усредняется, картинка остаётся резкой.


def _cyclic_hcut(cost: np.ndarray, tries: int = 14) -> np.ndarray:
    """Путь сверху вниз по cost (h,w), шаг ±1, с равными концами (тор)."""
    h, w = cost.shape
    if h < 3 or w < 2:
        return np.zeros(w, dtype=int)
    starts = np.argsort(cost[:, 0] + cost[:, -1])[: max(1, min(tries, h))]
    best_cost = np.inf
    best_path = np.zeros(w, dtype=int)
    for start in starts:
        score = np.full((h, w), np.inf)
        back = np.zeros((h, w), dtype=np.int16)
        score[int(start), 0] = cost[int(start), 0]
        for col in range(1, w):
            prev = score[:, col - 1]
            up = np.concatenate(([np.inf], prev[:-1]))
            mid = prev
            down = np.concatenate((prev[1:], [np.inf]))
            candidates = np.stack([up, mid, down])
            score[:, col] = cost[:, col] + candidates.min(axis=0)
            back[:, col] = candidates.argmin(axis=0) - 1
        if score[int(start), -1] >= best_cost:
            continue
        best_cost = score[int(start), -1]
        path = np.zeros(w, dtype=int)
        path[-1] = int(start)
        for col in range(w - 1, 0, -1):
            path[col - 1] = path[col] + int(back[path[col], col])
        best_path = path
    return best_path


def _edge_energy(lum: np.ndarray) -> np.ndarray:
    return (np.abs(np.diff(lum, axis=1, prepend=lum[:, :1]))
            + np.abs(np.diff(lum, axis=0, prepend=lum[:1])))


def _cut_axis(arr: np.ndarray, overlap: float = 0.25, feather_px: int = 2) -> np.ndarray:
    """Заменить шов по оси 0 полосой-донором с минимальными границами."""
    a = np.asarray(arr, dtype=np.float64)
    n = a.shape[0]
    c = n // 2
    k = max(2, int(n * overlap / 2))
    if n < 6 or 2 * k >= n:
        return a
    rolled = np.roll(a, c, axis=0)
    band = rolled[c - k:c + k]
    candidates = [int(n * frac) for frac in (0.25, 0.33, 0.5, 0.66, 0.75)]
    best_score = np.inf
    donor = None
    for q in candidates:
        if q - k < 0 or q + k > n:
            continue
        strip = a[q - k:q + k]
        smooth = np.abs(strip[k] - strip[k - 1]).mean()
        fit = np.abs(band - strip).mean()
        score = smooth * 3.0 + fit
        if score < best_score:
            best_score, donor = score, strip
    if donor is None:
        return a
    diff = np.abs(band - donor).mean(axis=-1)
    energy = _edge_energy(band.mean(axis=-1)) + _edge_energy(donor.mean(axis=-1))
    cost = diff + 1.5 * energy
    rows = np.arange(k - 1)[:, None]
    upper = _cyclic_hcut(cost[: k - 1] + 0.6 * (k - 1 - rows))
    lower = _cyclic_hcut(cost[k + 1:] + 0.6 * rows) + (k + 1)
    band_rows = np.arange(2 * k)[:, None]
    alpha = ((band_rows > upper[None, :]) & (band_rows < lower[None, :])).astype(np.float64)
    feather_px = min(feather_px, max(0, (2 * k - 1) // 2))
    if feather_px > 0:
        kernel = np.ones(2 * feather_px + 1) / (2 * feather_px + 1)
        alpha = np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="same"), 0, alpha)
    alpha[k - 1:k + 1] = 1.0
    rolled[c - k:c + k] = band * (1 - alpha[..., None]) + donor * alpha[..., None]
    return np.roll(rolled, -c, axis=0)


def cut_seam(arr: np.ndarray, overlap: float = 0.25, feather_px: int = 2) -> np.ndarray:
    """Минимальный шов по обеим осям."""
    first = _cut_axis(arr, overlap, feather_px)
    return np.clip(np.swapaxes(_cut_axis(np.swapaxes(first, 0, 1), overlap, feather_px), 0, 1), 0, 255)


# ------------------------------------------------------------------ фасад


def make_seamless_tile(arr: np.ndarray, mode: str = "auto") -> np.ndarray:
    """Применить выбранную технологию бесшовности к тайлу (h, w, C)."""
    a = np.asarray(arr, dtype=np.float64)
    if mode in ("off", "", None):
        result = a
    elif mode == "blend":
        result = offset_blend(a)
    elif mode == "feather":
        result = feather_blend(a)
    elif mode == "mirror":
        result = mirror_tile(a)
    elif mode == "periodic":
        result = periodic_component(flatten_luminance(a))
    elif mode == "cut":
        result = cut_seam(a)
    elif mode == "random":
        result = random_phase_blend(a)
    elif mode == "quilt":
        result = quilt_tile(a)
    elif mode == "auto":
        # периодизация снимает низкочастотный перекос, узкий кросс-фейд
        # гарантирует совпадение краёв без «призрака» по всему тайлу.
        result = feather_blend(
            periodic_component(flatten_luminance(a)), phase=(0.37, 0.41)
        )
    else:
        raise ValueError(f"неизвестный режим бесшовности: {mode}")
    return np.clip(result, 0, 255).astype(np.uint8)


def best_of(arr: np.ndarray, modes: tuple[str, ...] = ("blend", "feather", "periodic", "cut")) -> tuple[str, np.ndarray, float]:
    """Перебрать режимы и вернуть лучший по метрике шва (для отладки и тестов)."""
    best_mode = "off"
    best_arr = np.clip(np.asarray(arr, dtype=np.float64), 0, 255)
    best_score = seam_score(best_arr)
    for mode in modes:
        candidate = make_seamless_tile(arr, mode)
        score = seam_score(candidate)
        if score < best_score:
            best_mode, best_arr, best_score = mode, candidate, score
    return best_mode, best_arr, best_score
