"""Dark-mode electrophysiology renderer for neurospike."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from neurospike.presets import PRESET_ORDER, get_preset
from neurospike.solver import SimOverrides, SimResult, simulate

BG = (5, 7, 13)
PANEL = (10, 14, 24)
BORDER = (32, 46, 74)
TEXT = (232, 240, 255)
MUTED = (128, 148, 180)
CYAN = (70, 235, 255)
MAGENTA = (255, 80, 220)
AMBER = (255, 196, 84)
GREEN = (130, 255, 170)

_FONT_PATHS = {
    "bold": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ],
    "regular": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ],
    "mono": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    ],
    "monobold": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    ],
}


@lru_cache(maxsize=64)
def _font(kind: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in _FONT_PATHS[kind]:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _coerce_overrides(
    overrides: SimOverrides | dict[str, float] | None,
) -> SimOverrides | None:
    if overrides is None or isinstance(overrides, SimOverrides):
        return overrides
    return SimOverrides(**{k: v for k, v in overrides.items() if v is not None})


@lru_cache(maxsize=24)
def _cached_sim(
    preset_id: str, ov: tuple[tuple[str, float], ...], seed: int | None
) -> SimResult:
    return simulate(preset_id, SimOverrides(**dict(ov)) if ov else None, seed=seed)


def get_simulation(
    preset_id: str,
    overrides: SimOverrides | dict[str, float] | None = None,
    seed: int | None = None,
) -> SimResult:
    """Simulate (memoised) a preset with optional overrides."""
    o = _coerce_overrides(overrides)
    key: tuple[tuple[str, float], ...] = ()
    if o is not None:
        key = tuple(
            (k, float(v))
            for k, v in (
                ("ei_balance", o.ei_balance),
                ("drive", o.drive),
                ("stdp_lr", o.stdp_lr),
                ("noise", o.noise),
            )
            if v is not None
        )
    get_preset(preset_id)
    return _cached_sim(preset_id, key, seed)


def _backdrop(width: int, height: int) -> Image.Image:
    yy, xx = np.mgrid[0:height, 0:width]
    r = np.hypot((xx - width * 0.3) / width, (yy - height * 0.4) / height)
    glow = np.clip(1.0 - r * 1.6, 0, 1)
    img = np.zeros((height, width, 3), np.float32)
    img[..., 0] = BG[0] + glow * 6
    img[..., 1] = BG[1] + glow * 10
    img[..., 2] = BG[2] + glow * 20
    return Image.fromarray(img.astype(np.uint8), "RGB")


def _panel(
    draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], radius: int = 8
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=PANEL, outline=BORDER, width=1)


def _upsample(arr: np.ndarray, size: int, blur: float) -> np.ndarray:
    im = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), "L").resize(
        (size, size), Image.BICUBIC
    )
    if blur > 0:
        im = im.filter(ImageFilter.GaussianBlur(blur))
    return np.asarray(im).astype(np.float32) / 255.0


def cortical_heatmap(res: SimResult, t: int, size: int) -> Image.Image:
    """Render the 2D cortical sheet at step t with glowing spike flashes."""
    g = res.grid
    v = res.voltage[t].reshape(g, g)
    fl = res.flash[t].reshape(g, g)
    inh = res.is_inh.reshape(g, g).astype(np.float32)
    vn = np.clip((v + 78.0) / 48.0, 0.0, 1.0)
    vn_up = _upsample(vn, size, size / 160.0)
    exc_flash = _upsample(np.clip(fl * (1 - inh), 0, 2.5) / 2.5, size, size / 90.0)
    inh_flash = _upsample(np.clip(fl * inh, 0, 2.5) / 2.5, size, size / 90.0)
    exc_core = _upsample(np.clip(fl * (1 - inh), 0, 1.5) / 1.5, size, 0)
    inh_core = _upsample(np.clip(fl * inh, 0, 1.5) / 1.5, size, 0)

    # subthreshold voltage: deep indigo -> electric blue -> violet
    rgb = np.zeros((size, size, 3), np.float32)
    rgb[..., 0] = 6 + 70 * vn_up**2.2 + 40 * vn_up**3
    rgb[..., 1] = 10 + 60 * vn_up**1.6
    rgb[..., 2] = 26 + 150 * vn_up**1.2
    # glowing action potentials
    rgb[..., 0] += exc_flash * 60 + exc_core * 120
    rgb[..., 1] += exc_flash * 330 + exc_core * 200
    rgb[..., 2] += exc_flash * 330 + exc_core * 200
    rgb[..., 0] += inh_flash * 360 + inh_core * 200
    rgb[..., 1] += inh_flash * 70 + inh_core * 90
    rgb[..., 2] += inh_flash * 300 + inh_core * 200
    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(img, "RGBA")

    # faint electrode grid markers (8x8 array)
    for k in range(8):
        c = (k + 0.5) / 8 * size
        for m in range(8):
            c2 = (m + 0.5) / 8 * size
            rr = max(1.5, size / 150)
            d.ellipse((c - rr, c2 - rr, c + rr, c2 + rr), outline=(160, 210, 255, 70))
    # probe shank hint on the left edge
    d.rectangle((0, 0, max(2, size // 90), size), fill=(120, 200, 255, 60))
    return img


def _draw_raster(
    img: Image.Image,
    res: SimResult,
    box: tuple[int, int, int, int],
    t_end: int,
    window_steps: int,
    channels: int,
    label: str,
    scale: float,
) -> None:
    d = ImageDraw.Draw(img, "RGBA")
    x0, y0, x1, y1 = box
    _panel(d, box)
    fs = max(8, int(11 * scale))
    d.text((x0 + 8, y0 + 5), label, font=_font("monobold", fs), fill=MUTED)
    top = y0 + fs + 10
    unit_spikes = res.spikes
    n_ch = unit_spikes.shape[1]
    idx = np.linspace(0, n_ch - 1, channels).astype(int)
    t0 = max(0, t_end - window_steps)
    span = max(1, t_end - t0)
    rows = len(idx)
    rh = (y1 - 6 - top) / rows
    res.is_inh[res.electrode_channels]
    for ri, ci in enumerate(idx):
        yy = top + (ri + 0.5) * rh
        ts = np.flatnonzero(unit_spikes[t0:t_end, ci])
        col = MAGENTA if res.is_inh[ci] else CYAN
        half = max(1.0, rh * 0.38)
        for tt in ts:
            xx = x0 + 6 + (tt / span) * (x1 - x0 - 12)
            d.line((xx, yy - half, xx, yy + half), fill=col + (235,), width=1)
    # current-time cursor
    d.line((x1 - 6, top - 2, x1 - 6, y1 - 5), fill=(255, 255, 255, 70), width=1)


def _trace_points(
    sig: np.ndarray, box: tuple[int, int, int, int], pad_top: int, amp: float = 0.42
) -> list[tuple[float, float]]:
    x0, y0, x1, y1 = box
    top = y0 + pad_top
    h = y1 - 6 - top
    mid = top + h / 2
    s = sig - sig.mean()
    rng = np.percentile(np.abs(s), 99) + 1e-9
    s = np.clip(s / rng, -1.2, 1.2)
    n = len(s)
    xs = np.linspace(x0 + 6, x1 - 6, n)
    ys = mid - s * h * amp
    return list(zip(xs.tolist(), ys.tolist(), strict=True))


def _draw_lfp(
    img: Image.Image,
    res: SimResult,
    box: tuple[int, int, int, int],
    t_end: int,
    window_steps: int,
    label: str,
    scale: float,
) -> None:
    d = ImageDraw.Draw(img, "RGBA")
    x0, y0, _x1, _y1 = box
    _panel(d, box)
    fs = max(8, int(11 * scale))
    d.text((x0 + 8, y0 + 5), label, font=_font("monobold", fs), fill=MUTED)
    t0 = max(0, t_end - window_steps)
    sig = res.lfp[t0:t_end]
    if len(sig) < 2:
        return
    pts = _trace_points(sig, box, fs + 10)
    d.line(pts, fill=(40, 120, 160, 120), width=max(3, int(4 * scale)))
    d.line(pts, fill=GREEN + (255,), width=max(1, int(1.5 * scale)))


def _smooth_path(xy: np.ndarray, win: int) -> np.ndarray:
    if len(xy) <= win:
        return xy
    k = np.ones(win) / win
    out = np.stack([np.convolve(xy[:, i], k, mode="same") for i in range(2)], axis=1)
    out[:win] = xy[:win]
    out[-win:] = xy[-win:]
    return out


def _draw_inset_trajectory(
    img: Image.Image,
    res: SimResult,
    box: tuple[int, int, int, int],
    t: int,
    scale: float,
) -> None:
    d = ImageDraw.Draw(img, "RGBA")
    x0, y0, x1, y1 = box
    d.rounded_rectangle(
        box, radius=6, fill=(4, 8, 16, 215), outline=(60, 90, 130, 255), width=1
    )
    fs = max(8, int(10 * scale))
    d.text((x0 + 6, y0 + 4), "BCI DECODE", font=_font("monobold", fs), fill=MUTED)
    top = y0 + fs + 8
    cx = (x0 + x1) / 2
    cy = (top + y1 - 6) / 2
    half = min(x1 - x0, y1 - top) / 2 - 8
    intended = res.intended_xy
    decoded = _smooth_path(res.decoded_xy, 40)
    lim = max(0.2, float(np.abs(intended).max()), float(np.abs(decoded).max())) * 1.1

    def to_px(p: np.ndarray) -> tuple[float, float]:
        return (cx + p[0] / lim * half, cy - p[1] / lim * half)

    d.line((cx - half, cy, cx + half, cy), fill=(60, 80, 110, 120))
    d.line((cx, cy - half, cx, cy + half), fill=(60, 80, 110, 120))
    if len(intended) > 1:
        d.line(
            [to_px(p) for p in intended],
            fill=(255, 255, 255, 90),
            width=max(1, int(2 * scale)),
        )
        d.line(
            [to_px(p) for p in decoded[: t + 1]],
            fill=MAGENTA + (255,),
            width=max(1, int(2 * scale)),
        )
        px, py = to_px(intended[t])
        r = max(2, 4 * scale)
        d.ellipse(
            (px - r, py - r, px + r, py + r), outline=(255, 255, 255, 230), width=1
        )
        px, py = to_px(decoded[t])
        d.ellipse((px - r, py - r, px + r, py + r), fill=CYAN + (255,))


def _draw_inset_stdp(
    img: Image.Image,
    res: SimResult,
    box: tuple[int, int, int, int],
    t: int,
    scale: float,
) -> None:
    d = ImageDraw.Draw(img, "RGBA")
    x0, y0, x1, y1 = box
    d.rounded_rectangle(
        box, radius=6, fill=(4, 8, 16, 215), outline=(60, 90, 130, 255), width=1
    )
    fs = max(8, int(10 * scale))
    d.text((x0 + 6, y0 + 4), "A->B SYNAPTIC W", font=_font("monobold", fs), fill=MUTED)
    top = y0 + fs + 10
    w = res.dw_trace
    lo = float(w.min()) * 0.9
    hi = float(w.max()) * 1.08 + 1e-6
    xs = np.linspace(x0 + 8, x1 - 8, len(w))
    ys = (y1 - 8) - (w - lo) / (hi - lo) * (y1 - 8 - top)
    d.line(
        list(zip(xs.tolist(), ys.tolist(), strict=True)),
        fill=(120, 100, 50, 160),
        width=1,
    )
    d.line(
        list(zip(xs[: t + 1].tolist(), ys[: t + 1].tolist(), strict=True)),
        fill=AMBER + (255,),
        width=max(1, int(2 * scale)),
    )


def _draw_inset_spectrum(
    img: Image.Image, res: SimResult, box: tuple[int, int, int, int], scale: float
) -> None:
    d = ImageDraw.Draw(img, "RGBA")
    x0, y0, x1, y1 = box
    d.rounded_rectangle(
        box, radius=6, fill=(4, 8, 16, 215), outline=(60, 90, 130, 255), width=1
    )
    fs = max(8, int(10 * scale))
    d.text((x0 + 6, y0 + 4), "LFP SPECTRUM", font=_font("monobold", fs), fill=MUTED)
    top = y0 + fs + 10
    f = res.spectrum_freqs
    p = res.spectrum_power
    m = (f >= 1) & (f <= 120)
    f, p = f[m], p[m]
    p = p / (p.max() + 1e-12)
    xs = x0 + 8 + (f - 1) / 119 * (x1 - x0 - 16)
    ys = (y1 - 8) - p * (y1 - 8 - top)
    # gamma band shading 30-80 Hz
    gx0 = x0 + 8 + (30 - 1) / 119 * (x1 - x0 - 16)
    gx1 = x0 + 8 + (80 - 1) / 119 * (x1 - x0 - 16)
    d.rectangle((gx0, top, gx1, y1 - 8), fill=(130, 255, 170, 28))
    pts = (
        [(xs[0], y1 - 8)]
        + list(zip(xs.tolist(), ys.tolist(), strict=True))
        + [(xs[-1], y1 - 8)]
    )
    d.polygon(pts, fill=(70, 235, 255, 70))
    d.line(
        list(zip(xs.tolist(), ys.tolist(), strict=True)), fill=CYAN + (255,), width=1
    )


def hud_values(res: SimResult, t: int) -> list[tuple[str, str, tuple[int, int, int]]]:
    """Telemetry HUD entries at step t."""
    rate = float(res.pop_rate_hz[t])
    gamma = res.band_power["gamma"] * 100.0
    dw = float(res.dw_trace[t] - res.dw_trace[0])
    if res.spec.stimulus in ("reach", "cursor"):
        err = float(
            np.mean(
                np.sum(
                    (res.decoded_xy[: t + 1] - res.intended_xy[: t + 1]) ** 2, axis=1
                )
            )
        )
    else:
        err = res.decode_mse
    return [
        ("FIRING RATE", f"{rate:5.1f} Hz", CYAN),
        ("GAMMA POWER", f"{gamma:4.1f} %", GREEN),
        ("SYNCHRONY", f"{res.synchrony:4.2f}", (170, 190, 255)),
        ("SYNAPTIC DW", f"{dw:+.3f}", AMBER),
        ("BCI DECODE ERR", f"{err:5.3f}", MAGENTA),
    ]


def render_panel(
    preset_id: str,
    phase: float = 1.0,
    width: int = 960,
    height: int = 540,
    overrides: SimOverrides | dict[str, float] | None = None,
    seed: int | None = None,
    res: SimResult | None = None,
) -> Image.Image:
    """Render one electrophysiology console frame for a preset at animation phase in [0, 1]."""
    if res is None:
        res = get_simulation(preset_id, overrides, seed)
    spec = res.spec
    steps = res.spikes.shape[0]
    phase = float(np.clip(phase, 0.0, 1.0))
    t = round(0.12 * (steps - 1) + phase * 0.88 * (steps - 1))
    t = min(max(t, 1), steps - 1)

    s = width / 960.0
    img = _backdrop(width, height)
    d = ImageDraw.Draw(img, "RGBA")

    # header
    hh = int(46 * s)
    d.text(
        (int(18 * s), int(9 * s)),
        "NEUROSPIKE",
        font=_font("bold", int(21 * s)),
        fill=TEXT,
    )
    f_title = _font("bold", int(21 * s))
    sub_x = int(18 * s) + d.textlength("NEUROSPIKE", font=f_title) + int(14 * s)
    d.text(
        (sub_x, int(15 * s)),
        "CORTICAL ARRAY :: " + spec.title.upper(),
        font=_font("monobold", int(13 * s)),
        fill=spec.accent_rgb,
    )
    badge = spec.badge
    fb = _font("monobold", int(11 * s))
    bw = d.textlength(badge, font=fb)
    bx1 = width - int(18 * s)
    d.rounded_rectangle(
        (bx1 - bw - int(16 * s), int(12 * s), bx1, int(33 * s)),
        radius=int(6 * s),
        outline=spec.accent_rgb,
        width=1,
    )
    d.text((bx1 - bw - int(8 * s), int(16 * s)), badge, font=fb, fill=spec.accent_rgb)
    t_ms = res.time_ms[t]
    clock = f"t = {t_ms:6.1f} ms"
    d.text(
        (bx1 - bw - int(28 * s) - d.textlength(clock, font=fb), int(16 * s)),
        clock,
        font=fb,
        fill=MUTED,
    )
    d.line((int(14 * s), hh, width - int(14 * s), hh), fill=BORDER, width=1)

    # bottom HUD
    hud_h = int(58 * s)
    hud_top = height - hud_h - int(10 * s)
    vals = hud_values(res, t)
    gap = int(8 * s)
    cw = (width - int(28 * s) - gap * (len(vals) - 1)) / len(vals)
    for i, (k, v, col) in enumerate(vals):
        x0 = int(14 * s) + i * (cw + gap)
        box = (int(x0), hud_top, int(x0 + cw), hud_top + hud_h)
        _panel(d, box, radius=int(6 * s))
        d.rectangle(
            (
                box[0],
                box[1] + int(8 * s),
                box[0] + max(2, int(3 * s)),
                box[3] - int(8 * s),
            ),
            fill=col,
        )
        d.text(
            (box[0] + int(12 * s), box[1] + int(8 * s)),
            k,
            font=_font("monobold", int(10 * s)),
            fill=MUTED,
        )
        d.text(
            (box[0] + int(12 * s), box[1] + int(24 * s)),
            v,
            font=_font("monobold", int(20 * s)),
            fill=col,
        )

    # cortical heatmap (left)
    map_top = hh + int(12 * s)
    map_size = hud_top - int(10 * s) - map_top
    map_left = int(14 * s)
    heat = cortical_heatmap(res, t, map_size)
    img.paste(heat, (map_left, map_top))
    d.rectangle(
        (map_left, map_top, map_left + map_size, map_top + map_size),
        outline=BORDER,
        width=1,
    )
    lab = "CORTICAL SHEET  40x40  |  64-CH PROBE"
    fl = _font("monobold", int(10 * s))
    lw = d.textlength(lab, font=fl)
    d.rectangle(
        (map_left + 4, map_top + 4, map_left + lw + int(12 * s), map_top + int(20 * s)),
        fill=(3, 6, 12, 190),
    )
    d.text((map_left + 8, map_top + 6), lab, font=fl, fill=(190, 215, 245))

    # inset bottom-right of heatmap
    iw = int(map_size * 0.40)
    ih = int(map_size * 0.34)
    ibox = (
        map_left + map_size - iw - int(6 * s),
        map_top + map_size - ih - int(6 * s),
        map_left + map_size - int(6 * s),
        map_top + map_size - int(6 * s),
    )
    if spec.stimulus in ("reach", "cursor"):
        _draw_inset_trajectory(img, res, ibox, t, s)
    elif spec.stimulus == "stdp":
        _draw_inset_stdp(img, res, ibox, t, s)
    else:
        _draw_inset_spectrum(img, res, ibox, s)

    # right column: raster + LFP
    rx0 = map_left + map_size + int(12 * s)
    rx1 = width - int(14 * s)
    mid = map_top + int((hud_top - int(10 * s) - map_top) * 0.56)
    window_steps = round(420.0 / res.dt_ms)
    _draw_raster(
        img,
        res,
        (rx0, map_top, rx1, mid - int(5 * s)),
        t,
        window_steps,
        32,
        "SPIKE RASTER  32 UNITS  (last 420 ms)",
        s,
    )
    _draw_lfp(
        img,
        res,
        (rx0, mid + int(5 * s), rx1, hud_top - int(10 * s)),
        t,
        window_steps,
        "LOCAL FIELD POTENTIAL  (uV, a.u.)",
        s,
    )
    return img


def render_frame(
    preset_id: str = "motor-cortex",
    phase: float = 1.0,
    width: int = 960,
    height: int = 540,
    overrides: SimOverrides | dict[str, float] | None = None,
    seed: int | None = None,
) -> Image.Image:
    """Public single-frame renderer."""
    return render_panel(
        preset_id,
        phase=phase,
        width=width,
        height=height,
        overrides=overrides,
        seed=seed,
    )


SHEET_PHASE: dict[str, float] = {
    "hippocampal-replay": 0.66,
    "visual-v1": 1.0,
    "stdp-associative": 0.85,
}


def render_proof_sheet(width: int = 1920, height: int = 1140) -> Image.Image:
    """Render the 3x2 comparison sheet covering all six presets."""
    sheet = _backdrop(width, height)
    d = ImageDraw.Draw(sheet, "RGBA")
    head = int(height * 0.058)
    d.text(
        (24, int(head * 0.22)),
        "NEUROSPIKE",
        font=_font("bold", int(head * 0.46)),
        fill=TEXT,
    )
    sub = "Spiking Neural Network (Izhikevich + STDP)  |  64-Channel Cortical Array  |  BCI Decoder  |  6 Presets"
    d.text(
        (int(width * 0.14), int(head * 0.36)),
        sub,
        font=_font("mono", int(head * 0.27)),
        fill=MUTED,
    )
    d.line((16, head, width - 16, head), fill=BORDER, width=1)
    cols, rows = 3, 2
    gap = 14
    tw = (width - gap * (cols + 1)) // cols
    th = (height - head - gap * (rows + 1)) // rows
    for i, pid in enumerate(PRESET_ORDER):
        r, c = divmod(i, cols)
        x = gap + c * (tw + gap)
        y = head + gap + r * (th + gap)
        panel = render_panel(
            pid, phase=SHEET_PHASE.get(pid, 1.0), width=tw * 2, height=th * 2
        ).resize((tw, th), Image.LANCZOS)
        sheet.paste(panel, (x, y))
        d.rectangle((x, y, x + tw - 1, y + th - 1), outline=(50, 70, 110), width=1)
    return sheet


def render_demo_gif(
    out: str | Path,
    width: int = 480,
    height: int = 270,
    fps: int = 10,
    seconds: float = 6.0,
) -> Path:
    """Render an animated showcase GIF cycling through presets with live spike waves."""
    n_frames = round(seconds * fps)
    order = [
        "gamma-oscillation",
        "bci-cursor-decode",
        "hippocampal-replay",
        "visual-v1",
        "stdp-associative",
        "motor-cortex",
    ]
    per = n_frames / len(order)
    frames: list[Image.Image] = []
    sims = {pid: get_simulation(pid) for pid in order}
    for i in range(n_frames):
        k = min(len(order) - 1, int(i / per))
        pid = order[k]
        local = (i - k * per) / max(1.0, per - 1)
        frame = render_panel(
            pid, phase=float(local), width=width * 2, height=height * 2, res=sims[pid]
        )
        frame = frame.resize((width, height), Image.LANCZOS)
        frames.append(frame.convert("P", palette=Image.ADAPTIVE, colors=128))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=round(1000 / fps),
        loop=0,
        optimize=True,
    )
    return out


__all__ = [
    "cortical_heatmap",
    "get_simulation",
    "hud_values",
    "render_demo_gif",
    "render_frame",
    "render_panel",
    "render_proof_sheet",
]
