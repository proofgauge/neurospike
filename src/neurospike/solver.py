"""Vectorized Izhikevich spiking network with conductance synapses, STDP and BCI readout."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from neurospike.presets import PresetSpec, get_preset

DT_MS = 0.5
GRID = 40  # 40x40 = 1600 cortical neurons
V_PEAK = 30.0


@dataclass(frozen=True)
class SimOverrides:
    """Studio / CLI override knobs (None keeps the preset value)."""

    ei_balance: float | None = None
    drive: float | None = None
    stdp_lr: float | None = None
    noise: float | None = None


@dataclass
class SimResult:
    """Recorded simulation output for one preset run."""

    preset_id: str
    spec: PresetSpec
    dt_ms: float
    grid: int
    n_neurons: int
    is_inh: np.ndarray
    pos: np.ndarray
    pref_dir: np.ndarray
    spikes: np.ndarray  # (T, N) bool
    voltage: np.ndarray  # (T, N) float32 membrane snapshot
    flash: np.ndarray  # (T, N) float32 decaying spike glow
    time_ms: np.ndarray
    electrode_channels: np.ndarray  # (C,) neuron index per channel
    channel_spikes: np.ndarray  # (T, C) bool
    pop_rate_hz: np.ndarray  # (T,)
    lfp: np.ndarray  # (T,)
    lfp_channels: np.ndarray  # (T, C)
    band_power: dict[str, float]
    spectrum_freqs: np.ndarray
    spectrum_power: np.ndarray
    peak_freq_hz: float
    synchrony: float
    mean_rate_hz: float
    exc_rate_hz: float
    inh_rate_hz: float
    dw_trace: np.ndarray  # (T,) mean plastic weight
    dw_total: float
    weight_matrix_change: np.ndarray | None
    intended_xy: np.ndarray  # (T, 2)
    decoded_xy: np.ndarray  # (T, 2)
    pop_vector: np.ndarray  # (T, 2)
    decode_mse: float
    decode_corr: float
    theta_target: np.ndarray
    extra: dict[str, Any] = field(default_factory=dict)


def _grid_positions(grid: int) -> np.ndarray:
    ys, xs = np.mgrid[0:grid, 0:grid]
    return np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float64) / (grid - 1)


def build_connectivity(
    spec: PresetSpec,
    pos: np.ndarray,
    is_inh: np.ndarray,
    pref_dir: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (pre, post, weight, delay_steps) sparse synapse arrays."""
    n = pos.shape[0]
    pre_l: list[np.ndarray] = []
    post_l: list[np.ndarray] = []
    w_l: list[np.ndarray] = []
    d_l: list[np.ndarray] = []
    cx, cy = pos[:, 0], pos[:, 1]

    for j in range(n):
        dx = cx - cx[j]
        dy = cy - cy[j]
        if spec.topology == "torus":
            dx = (dx + 0.5) % 1.0 - 0.5
            dy = (dy + 0.5) % 1.0 - 0.5
        dist = np.hypot(dx, dy)
        if is_inh[j]:
            sigma, k, w0 = spec.inh_sigma, spec.inh_out, spec.w_inh
            cand_mask = ~is_inh if spec.inh_to_exc_only else np.ones(n, bool)
        else:
            sigma, k, w0 = spec.exc_sigma, spec.exc_out, spec.w_exc
            cand_mask = np.ones(n, bool)
        cand_mask = cand_mask.copy()
        cand_mask[j] = False
        p = np.exp(-(dist**2) / (2 * sigma**2)) * cand_mask
        if spec.topology == "orientation" and not is_inh[j]:
            dth = pref_dir - pref_dir[j]
            p = p * (0.25 + 0.75 * np.cos(dth) ** 2)
        if spec.topology == "sequence" and not is_inh[j]:
            # feed-forward bias along +x (the replay track direction)
            p = p * np.where(dx > 0.0, 1.6, 0.35)
        idx = np.flatnonzero(cand_mask)
        if idx.size == 0:
            continue
        pk = p[idx]
        if pk.sum() <= 0:
            continue
        pk = pk / pk.sum()
        k = min(k, idx.size)
        chosen = rng.choice(idx, size=k, replace=False, p=pk)
        pre_l.append(np.full(k, j))
        post_l.append(chosen)
        w_l.append(w0 * rng.uniform(0.7, 1.3, size=k))
        delay = 1 + np.round(dist[chosen] * spec.delay_per_unit_ms / DT_MS).astype(int)
        d_l.append(delay)

    pre = np.concatenate(pre_l)
    post = np.concatenate(post_l)
    w = np.concatenate(w_l)
    d = np.concatenate(d_l)
    if spec.stimulus == "stdp":
        # long-range association bundle from assembly A to assembly B
        a_idx = np.flatnonzero(
            (np.hypot(pos[:, 0] - 0.28, pos[:, 1] - 0.5) < 0.17) & ~is_inh
        )
        b_idx = np.flatnonzero(
            (np.hypot(pos[:, 0] - 0.72, pos[:, 1] - 0.5) < 0.17) & ~is_inh
        )
        k_lr = 12
        lp = np.repeat(a_idx, k_lr)
        lq = rng.choice(b_idx, size=lp.size)
        pre = np.concatenate([pre, lp])
        post = np.concatenate([post, lq])
        w = np.concatenate([w, np.full(lp.size, spec.w_exc * 0.8)])
        dd = 1 + np.round(
            np.hypot(*(pos[lq] - pos[lp]).T) * spec.delay_per_unit_ms / DT_MS
        ).astype(int)
        d = np.concatenate([d, dd])
    return pre, post, w, d


def _smooth(x: np.ndarray, win: int) -> np.ndarray:
    if win <= 1:
        return x
    k = np.ones(win) / win
    if x.ndim == 1:
        return np.convolve(x, k, mode="same")
    return np.apply_along_axis(lambda a: np.convolve(a, k, mode="same"), 0, x)


def _assign_preferences(
    spec: PresetSpec, pos: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    n = pos.shape[0]
    if spec.topology == "orientation":
        # pinwheel-like orientation map from a superposition of plane waves
        z = np.zeros(n, complex)
        for kx, ky, ph in (
            (6.0, 2.0, 0.3),
            (-2.0, 6.5, 1.1),
            (4.0, -5.0, 2.4),
            (-5.5, -3.0, 0.7),
        ):
            z += np.exp(1j * (2 * np.pi * (kx * pos[:, 0] + ky * pos[:, 1]) / 6.0 + ph))
        return 0.5 * np.angle(z) % np.pi
    if spec.tuning == "direction":
        # topographic direction map: preferred direction follows cortical angle
        ang = np.arctan2(pos[:, 1] - 0.5, pos[:, 0] - 0.5)
        return ang + rng.normal(0, 0.25, size=n)
    return rng.uniform(0, 2 * np.pi, size=n)


def simulate(
    preset_id: str,
    overrides: SimOverrides | dict[str, float] | None = None,
    seed: int | None = None,
    duration_ms: float | None = None,
) -> SimResult:
    """Run one deterministic spiking simulation and return recorded readout."""
    spec = get_preset(preset_id)
    if isinstance(overrides, dict):
        overrides = SimOverrides(
            **{k: v for k, v in overrides.items() if v is not None}
        )
    ov = overrides or SimOverrides()
    ei = spec.ei_balance if ov.ei_balance is None else float(ov.ei_balance)
    drive_scale = 1.0 if ov.drive is None else float(ov.drive)
    lr = spec.stdp_lr if ov.stdp_lr is None else float(ov.stdp_lr)
    noise = spec.noise if ov.noise is None else float(ov.noise)
    seed = spec.seed if seed is None else int(seed)
    rng = np.random.default_rng(seed)

    grid = GRID
    n = grid * grid
    pos = _grid_positions(grid)
    n_inh = round(n * float(np.clip(spec.inh_fraction * ei, 0.05, 0.6)))
    is_inh = np.zeros(n, bool)
    is_inh[rng.choice(n, size=n_inh, replace=False)] = True
    pref = _assign_preferences(spec, pos, rng)

    pre, post, w, delay = build_connectivity(spec, pos, is_inh, pref, rng)
    max_delay = int(delay.max())
    delay_groups = [np.flatnonzero(delay == dd) for dd in range(max_delay + 1)]
    syn_exc = ~is_inh[pre]
    plastic = syn_exc & ~is_inh[post] & (spec.stdp_lr > 0 or lr > 0)
    w0 = w.copy()

    # Izhikevich parameters
    a = np.where(is_inh, 0.1, 0.02)
    b = np.where(is_inh, 0.2, 0.2)
    c = np.where(is_inh, -65.0, -65.0)
    d = np.where(is_inh, 2.0, 8.0)
    v = -65.0 * np.ones(n) + rng.uniform(-5, 5, n)
    u = b * v

    dur = spec.duration_ms if duration_ms is None else float(duration_ms)
    steps = round(dur / DT_MS)
    t_ms = np.arange(steps) * DT_MS

    g_e = np.zeros(n)
    g_i = np.zeros(n)
    tau_e, tau_i = spec.tau_exc_ms, spec.tau_inh_ms
    decay_e = np.exp(-DT_MS / tau_e)
    decay_i = np.exp(-DT_MS / tau_i)
    x_pre = np.zeros(n)  # STDP pre trace
    y_post = np.zeros(n)  # STDP post trace
    tau_stdp = 20.0
    decay_stdp = np.exp(-DT_MS / tau_stdp)
    w_max = spec.w_exc * 4.0

    ring_len = max_delay + 2
    pending: list[list[np.ndarray]] = [[] for _ in range(ring_len)]

    spikes = np.zeros((steps, n), bool)
    volt = np.zeros((steps, n), np.float32)
    flash = np.zeros((steps, n), np.float32)
    glow = np.zeros(n)
    lfp_ch_src = np.zeros((steps, n), np.float32)
    dw_trace = np.zeros(steps)
    if spec.stimulus == "stdp":
        tracked = (
            (np.hypot(pos[pre, 0] - 0.28, pos[pre, 1] - 0.5) < 0.17)
            & (np.hypot(pos[post, 0] - 0.72, pos[post, 1] - 0.5) < 0.17)
            & plastic
        )
        if not tracked.any():
            tracked = plastic
    else:
        tracked = plastic
    theta_target = np.zeros(steps)
    intended = np.zeros((steps, 2))

    # electrode grid: 8x8
    eg = 8
    centers = (np.arange(eg) + 0.5) / eg
    ex, ey = np.meshgrid(centers, centers)
    epos = np.stack([ex.ravel(), ey.ravel()], axis=1)
    elec = np.array(
        [int(np.argmin(np.hypot(pos[:, 0] - p[0], pos[:, 1] - p[1]))) for p in epos]
    )
    # channel pool: neurons within radius of electrode
    pools = [
        np.flatnonzero(np.hypot(pos[:, 0] - p[0], pos[:, 1] - p[1]) < 0.07)
        for p in epos
    ]

    assemblies = _assembly_masks(spec, pos)
    ext_rng = np.random.default_rng(seed + 7919)

    for t in range(steps):
        tt = t * DT_MS
        i_ext = _external_drive(
            spec,
            tt,
            pos,
            pref,
            is_inh,
            assemblies,
            drive_scale,
            theta_target,
            intended,
            t,
        )
        i_ext = i_ext + noise * ext_rng.standard_normal(n)
        # background Poisson bombardment
        bg = ext_rng.random(n) < spec.bg_rate_hz * DT_MS / 1000.0
        g_e = g_e * decay_e + bg * spec.bg_weight

        # deliver delayed spikes (per-synapse axonal delay)
        arrived = pending[t % ring_len]
        pending[t % ring_len] = []
        if arrived:
            syn_ids = np.concatenate(arrived)
            sel_e = syn_exc[syn_ids]
            ids_e = syn_ids[sel_e]
            ids_i = syn_ids[~sel_e]
            if ids_e.size:
                g_e += np.bincount(post[ids_e], weights=w[ids_e], minlength=n)
            if ids_i.size:
                g_i += np.bincount(post[ids_i], weights=w[ids_i], minlength=n)
            ltd = plastic[syn_ids]
            if ltd.any() and lr > 0:
                li = syn_ids[ltd]
                w[li] -= lr * spec.stdp_depression * y_post[post[li]]
                np.clip(w, 0.0, w_max, out=w)

        i_syn = g_e * (0.0 - v) + g_i * (-75.0 - v)
        i_total = i_syn * 0.1 + i_ext
        g_i *= decay_i

        v += 0.5 * DT_MS * (0.04 * v * v + 5.0 * v + 140.0 - u + i_total)
        v += 0.5 * DT_MS * (0.04 * v * v + 5.0 * v + 140.0 - u + i_total)
        u += DT_MS * a * (b * v - u)

        fired = v >= V_PEAK
        volt[t] = np.minimum(v, V_PEAK)
        v = np.where(fired, c, v)
        u = np.where(fired, u + d, u)
        spikes[t] = fired
        glow = glow * 0.82 + fired
        flash[t] = glow
        lfp_ch_src[t] = g_e - 0.6 * g_i

        if fired.any():
            for dd in range(1, max_delay + 1):
                grp = delay_groups[dd]
                if grp.size:
                    act = grp[fired[pre[grp]]]
                    if act.size:
                        pending[(t + dd) % ring_len].append(act)
        x_pre = x_pre * decay_stdp
        y_post = y_post * decay_stdp
        if fired.any():
            ltp = fired[post] & plastic
            if ltp.any() and lr > 0:
                w[ltp] += lr * x_pre[pre[ltp]]
                np.clip(w, 0.0, w_max, out=w)
            x_pre += fired
            y_post += fired
        dw_trace[t] = w[tracked].mean() if tracked.any() else 0.0

    # ---- readout ----
    # multi-unit threshold crossings: >=2 spikes in the electrode pool within 1 ms
    chan_spk = np.zeros((steps, len(pools)), bool)
    lfp_channels = np.zeros((steps, len(pools)))
    pair = spikes[:-1].astype(np.int16) + spikes[1:].astype(np.int16)
    for ci, pool in enumerate(pools):
        cnt = pair[:, pool].sum(axis=1)
        chan_spk[1:, ci] = cnt >= 2
        lfp_channels[:, ci] = lfp_ch_src[:, pool].mean(axis=1)
    lfp_raw = lfp_ch_src.mean(axis=1).astype(np.float64)
    lfp = _smooth(lfp_raw - _smooth(lfp_raw, 200), 3)
    lfp_channels = _smooth(lfp_channels - _smooth(lfp_channels, 200), 3)

    win = round(20.0 / DT_MS)
    pop_counts = spikes.sum(axis=1).astype(np.float64)
    pop_rate = _smooth(pop_counts, win) / n / (DT_MS / 1000.0)
    total_s = steps * DT_MS / 1000.0
    mean_rate = float(spikes.sum() / n / total_s)
    exc_rate = float(spikes[:, ~is_inh].sum() / max(1, (~is_inh).sum()) / total_s)
    inh_rate = float(spikes[:, is_inh].sum() / max(1, is_inh.sum()) / total_s)

    freqs = np.fft.rfftfreq(steps, d=DT_MS / 1000.0)
    spec_pow = np.abs(np.fft.rfft(lfp * np.hanning(steps))) ** 2

    def band(lo: float, hi: float) -> float:
        m = (freqs >= lo) & (freqs < hi)
        return float(spec_pow[m].sum())

    bands = {
        "theta": band(4, 8),
        "beta": band(13, 30),
        "gamma": band(30, 90),
        "ripple": band(120, 250),
    }
    tot = sum(bands.values()) + 1e-12
    band_power = {k: v_ / tot for k, v_ in bands.items()}
    m = (freqs >= 2) & (freqs <= 250)
    peak_freq = float(freqs[m][np.argmax(spec_pow[m])])

    # synchrony: Golomb-Rinzel chi on smoothed spike trains
    bin_steps = round(2.0 / DT_MS)
    nb = steps // bin_steps
    binned = (
        spikes[: nb * bin_steps]
        .reshape(nb, bin_steps, n)
        .sum(axis=1)
        .astype(np.float64)
    )
    sb = _smooth(binned, 3)
    var_pop = float(np.var(sb.mean(axis=1)))
    var_ind = float(np.mean(np.var(sb, axis=0)))
    sync = float(np.sqrt(var_pop / var_ind)) if var_ind > 0 else 0.0

    # BCI population-vector decode
    rate_i = _smooth(
        spikes.astype(np.float64), round(spec.decode_window_ms / DT_MS)
    ) / (DT_MS / 1000.0)
    base = rate_i.mean(axis=0, keepdims=True)
    use = ~is_inh
    dirs = np.stack([np.cos(pref[use]), np.sin(pref[use])], axis=1)
    pv = (rate_i[:, use] - base[:, use]) @ dirs / max(1, use.sum())
    pv_norm = np.linalg.norm(pv, axis=1, keepdims=True) + 1e-9
    if spec.decode_mode == "velocity":
        vel = pv / (np.percentile(pv_norm, 95) + 1e-9) * spec.decode_speed
        dec = np.cumsum(vel, axis=0) * DT_MS / 1000.0
        dec -= dec[0]
        intended_c = intended - intended[0]
    else:
        dec = pv / (np.percentile(pv_norm, 95) + 1e-9) * 0.4
        intended_c = (
            intended - np.array([0.5, 0.5]) if spec.stimulus == "reach" else intended
        )
    err = dec - intended_c
    mse = float(np.mean(np.sum(err**2, axis=1)))
    cc = 0.0
    if np.std(intended_c) > 1e-9 and np.std(dec) > 1e-9:
        with np.errstate(invalid="ignore"):
            cc = (
                float(
                    np.corrcoef(dec[:, 0], intended_c[:, 0])[0, 1]
                    + np.corrcoef(dec[:, 1], intended_c[:, 1])[0, 1]
                )
                / 2
            )
    if not np.isfinite(cc):
        cc = 0.0

    dw_total = float(dw_trace[-1] - dw_trace[0]) if plastic.any() else 0.0

    return SimResult(
        preset_id=preset_id,
        spec=spec,
        dt_ms=DT_MS,
        grid=grid,
        n_neurons=n,
        is_inh=is_inh,
        pos=pos,
        pref_dir=pref,
        spikes=spikes,
        voltage=volt,
        flash=flash,
        time_ms=t_ms,
        electrode_channels=elec,
        channel_spikes=chan_spk,
        pop_rate_hz=pop_rate,
        lfp=lfp,
        lfp_channels=lfp_channels,
        band_power=band_power,
        spectrum_freqs=freqs,
        spectrum_power=spec_pow,
        peak_freq_hz=peak_freq,
        synchrony=sync,
        mean_rate_hz=mean_rate,
        exc_rate_hz=exc_rate,
        inh_rate_hz=inh_rate,
        dw_trace=dw_trace,
        dw_total=dw_total,
        weight_matrix_change=None,
        intended_xy=intended_c,
        decoded_xy=dec,
        pop_vector=pv,
        decode_mse=mse,
        decode_corr=cc,
        theta_target=theta_target,
        extra={
            "n_syn": int(pre.size),
            "n_inh": int(n_inh),
            "plastic": int(plastic.sum()),
            "assembly": assemblies,
            "w_final_mean": float(w[plastic].mean()) if plastic.any() else 0.0,
            "w_init_mean": float(w0[plastic].mean()) if plastic.any() else 0.0,
        },
    )


def _assembly_masks(spec: PresetSpec, pos: np.ndarray) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    if spec.stimulus == "stdp":
        out["A"] = np.hypot(pos[:, 0] - 0.28, pos[:, 1] - 0.5) < 0.17
        out["B"] = np.hypot(pos[:, 0] - 0.72, pos[:, 1] - 0.5) < 0.17
    return out


def _external_drive(
    spec: PresetSpec,
    tt: float,
    pos: np.ndarray,
    pref: np.ndarray,
    is_inh: np.ndarray,
    assemblies: dict[str, np.ndarray],
    scale: float,
    theta_target: np.ndarray,
    intended: np.ndarray,
    t: int,
) -> np.ndarray:
    pos.shape[0]
    base = np.where(is_inh, spec.drive_inh, spec.drive_exc)
    st = spec.stimulus
    x, y = pos[:, 0], pos[:, 1]
    if st in ("reach", "cursor"):
        period = spec.stim_period_ms
        if st == "reach":
            # center-out reaches: 8 directions, out and back
            seg = period / 8.0
            k = int(tt // seg) % 8
            ph = (tt % seg) / seg
            r = np.sin(np.pi * ph) * 0.42
            ang = k * np.pi / 4
            ix, iy = 0.5 + r * np.cos(ang), 0.5 + r * np.sin(ang)
            theta = ang if ph < 0.5 else ang + np.pi
            moving = np.sin(np.pi * ph)
        else:
            ph = 2 * np.pi * tt / period
            if spec.cursor_path == "figure8":
                ix, iy = 0.5 + 0.38 * np.sin(ph), 0.5 + 0.30 * np.sin(2 * ph)
                vx, vy = 0.38 * np.cos(ph), 0.60 * np.cos(2 * ph)
            else:
                ix, iy = 0.5 + 0.38 * np.cos(ph), 0.5 + 0.38 * np.sin(ph)
                vx, vy = -0.38 * np.sin(ph), 0.38 * np.cos(ph)
            theta = float(np.arctan2(vy, vx))
            moving = 1.0
        theta_target[t] = theta
        intended[t] = (ix, iy)
        tuning = 0.5 + 0.5 * np.cos(pref - theta)
        drive = (
            base
            + scale * spec.stim_amp * moving * tuning**spec.tuning_sharpness * ~is_inh
        )
        return drive
    if st == "stdp":
        cyc = tt % spec.stim_period_ms
        drive = base.copy()
        a_on = 10.0 <= cyc < 30.0
        b_on = 10.0 + spec.assoc_lag_ms <= cyc < 30.0 + spec.assoc_lag_ms
        if a_on:
            drive[assemblies["A"] & ~is_inh] += scale * spec.stim_amp
        if b_on:
            drive[assemblies["B"] & ~is_inh] += scale * spec.stim_amp * 0.55
        return drive
    if st == "gamma":
        return (
            base
            + scale * spec.stim_amp * ~is_inh
            + scale * spec.stim_amp * 0.3 * is_inh
        )
    if st == "replay":
        cyc = tt % spec.stim_period_ms
        drive = base.copy()
        if cyc < spec.ripple_event_ms:
            prog = cyc / spec.ripple_event_ms
            cx = -0.1 + 1.2 * prog
            ripple = 0.6 + 0.4 * np.sin(2 * np.pi * 180.0 * tt / 1000.0)
            band = np.exp(-((x - cx) ** 2) / (2 * 0.06**2)) * np.exp(
                -((y - 0.5) ** 2) / (2 * 0.16**2)
            )
            drive += scale * spec.stim_amp * ripple * band * ~is_inh
        return drive
    if st == "v1":
        # drifting oriented bar sweeping across the retinotopic sheet
        ph = 2 * np.pi * tt / spec.stim_period_ms
        orient = spec.stim_orientation + 0.0
        nx, ny = np.cos(orient), np.sin(orient)
        proj = (x - 0.5) * nx + (y - 0.5) * ny
        bar_pos = 0.7 * np.sin(ph)
        bar = np.exp(-((proj - bar_pos) ** 2) / (2 * 0.07**2))
        edge_angle = (
            orient + np.pi / 2
        )  # edge orientation is perpendicular to sweep normal
        sel = 0.3 + 0.7 * np.cos(pref - edge_angle) ** 2
        drive = base + scale * spec.stim_amp * bar * sel * ~is_inh
        return drive
    return base.copy()


def telemetry(res: SimResult) -> dict[str, Any]:
    """Compact JSON-serialisable telemetry summary."""
    return {
        "preset": res.preset_id,
        "title": res.spec.title,
        "neurons": res.n_neurons,
        "inhibitory_fraction": round(float(res.is_inh.mean()), 4),
        "synapses": res.extra["n_syn"],
        "duration_ms": round(float(res.time_ms[-1] + res.dt_ms), 2),
        "mean_rate_hz": round(res.mean_rate_hz, 3),
        "exc_rate_hz": round(res.exc_rate_hz, 3),
        "inh_rate_hz": round(res.inh_rate_hz, 3),
        "peak_lfp_freq_hz": round(res.peak_freq_hz, 2),
        "band_power": {k: round(v, 4) for k, v in res.band_power.items()},
        "synchrony_index": round(res.synchrony, 4),
        "stdp_delta_w": round(res.dw_total, 5),
        "bci_decode_mse": round(res.decode_mse, 5),
        "bci_decode_corr": round(res.decode_corr, 4),
        "total_spikes": int(res.spikes.sum()),
    }


__all__ = [
    "DT_MS",
    "GRID",
    "SimOverrides",
    "SimResult",
    "replace",
    "simulate",
    "telemetry",
]


def spike_train_json(
    preset_id: str, overrides: SimOverrides | None = None, seed: int | None = None
) -> dict:
    """Export spike trains (neuron id, time ms) plus telemetry."""
    res = simulate(preset_id, overrides, seed=seed)
    ts, ids = res.spikes.nonzero()
    return {
        "telemetry": telemetry(res),
        "dt_ms": res.dt_ms,
        "neurons": [
            {
                "id": int(i),
                "inhibitory": bool(res.is_inh[i]),
                "x": round(float(res.pos[i, 0]), 4),
                "y": round(float(res.pos[i, 1]), 4),
                "pref": round(float(res.pref_dir[i]), 4),
            }
            for i in range(res.n_neurons)
        ],
        "spikes": [
            [int(i), round(float(res.time_ms[t]), 2)]
            for t, i in zip(ts, ids, strict=True)
        ],
        "channel_spikes": [
            [int(c), round(float(res.time_ms[t]), 2)]
            for t, c in zip(*res.channel_spikes.nonzero(), strict=True)
        ],
        "lfp": [round(float(x), 5) for x in res.lfp[::4]],
        "intended_xy": np_round(res.intended_xy[::4]),
        "decoded_xy": np_round(res.decoded_xy[::4]),
    }


def np_round(arr) -> list:
    return [[round(float(a), 5), round(float(b), 5)] for a, b in arr]
