"""Test suite for neurospike solver, presets, renderer, CLI and studio."""

from __future__ import annotations

import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pytest
from PIL import Image

import neurospike
from neurospike.cli import main as cli_main
from neurospike.presets import PRESET_ORDER, get_preset, list_presets
from neurospike.renderer import (
    get_simulation,
    render_demo_gif,
    render_frame,
    render_proof_sheet,
)
from neurospike.solver import SimOverrides, simulate, spike_train_json, telemetry
from neurospike.studio import build_studio_html, make_handler

EXPECTED = (
    "motor-cortex",
    "bci-cursor-decode",
    "stdp-associative",
    "gamma-oscillation",
    "hippocampal-replay",
    "visual-v1",
)


def test_version_and_presets() -> None:
    assert neurospike.__version__ == "1.0.0"
    assert PRESET_ORDER == EXPECTED
    assert len(list_presets()) == 6
    assert get_preset("visual-v1").stimulus == "v1"
    with pytest.raises(KeyError):
        get_preset("nope")


@pytest.mark.parametrize("preset", EXPECTED)
def test_firing_rate_bounds_and_ei_balance(preset: str) -> None:
    res = simulate(preset)
    assert res.n_neurons == 1600
    assert 0.18 <= float(res.is_inh.mean()) <= 0.22
    assert 3.0 <= res.mean_rate_hz <= 120.0
    assert res.inh_rate_hz > res.exc_rate_hz * 0.8
    assert int(res.spikes.sum()) > 1000
    assert 0.0 <= res.synchrony <= 1.0
    assert abs(sum(res.band_power.values()) - 1.0) < 1e-6


def test_ei_balance_override_changes_inhibitory_fraction() -> None:
    lo = simulate("gamma-oscillation", SimOverrides(ei_balance=0.5))
    hi = simulate("gamma-oscillation", SimOverrides(ei_balance=2.0))
    assert float(lo.is_inh.mean()) < 0.2 < float(hi.is_inh.mean())


def test_drive_override_increases_rate() -> None:
    low = simulate("gamma-oscillation", SimOverrides(drive=0.4))
    high = simulate("gamma-oscillation", SimOverrides(drive=1.6))
    assert high.mean_rate_hz > low.mean_rate_hz


def test_gamma_ping_near_40hz() -> None:
    res = simulate("gamma-oscillation")
    assert 30.0 <= res.peak_freq_hz <= 50.0
    assert res.band_power["gamma"] > 0.6


def test_stdp_strengthens_association() -> None:
    res = simulate("stdp-associative")
    assert res.dw_total > 0.05
    assert res.dw_trace[-1] > res.dw_trace[0]
    off = simulate("stdp-associative", SimOverrides(stdp_lr=0.0))
    assert abs(off.dw_total) < 1e-9
    assert simulate("motor-cortex").dw_total == 0.0


@pytest.mark.parametrize("preset", ["motor-cortex", "bci-cursor-decode"])
def test_bci_decode_accuracy(preset: str) -> None:
    res = simulate(preset)
    assert res.decode_corr > 0.6
    assert res.decode_mse < 0.08
    assert res.decoded_xy.shape == res.intended_xy.shape


def test_replay_wave_travels_left_to_right() -> None:
    res = simulate("hippocampal-replay")
    g = res.grid
    sp = res.spikes.reshape(-1, g, g)
    xs = np.arange(g) / (g - 1)
    centroids = []
    for t in range(410, 500, 10):
        t0 = int(t / res.dt_ms)
        col = sp[t0 : t0 + 20].sum(axis=(0, 1)).astype(float)
        centroids.append(float((col * xs).sum() / col.sum()))
    assert centroids[-1] > centroids[0] + 0.3
    assert np.corrcoef(np.arange(len(centroids)), centroids)[0, 1] > 0.8


def test_deterministic_seeds() -> None:
    a = simulate("visual-v1")
    b = simulate("visual-v1")
    assert np.array_equal(a.spikes, b.spikes)
    c = simulate("visual-v1", seed=123)
    assert not np.array_equal(a.spikes, c.spikes)
    d = simulate("visual-v1", seed=123)
    assert np.array_equal(c.spikes, d.spikes)


def test_telemetry_and_spike_json() -> None:
    res = simulate("motor-cortex")
    tel = telemetry(res)
    for key in (
        "mean_rate_hz",
        "band_power",
        "synchrony_index",
        "stdp_delta_w",
        "bci_decode_mse",
    ):
        assert key in tel
    js = spike_train_json("motor-cortex")
    assert len(js["neurons"]) == 1600
    assert len(js["spikes"]) == int(res.spikes.sum())
    json.dumps(js)


def test_renderer_frame_and_sheet(tmp_path: Path) -> None:
    img = render_frame("bci-cursor-decode", phase=0.5, width=640, height=360)
    assert img.size == (640, 360)
    assert img.mode == "RGB"
    arr = np.asarray(img).astype(int)
    assert arr.std() > 10
    assert (arr.max(axis=2) > 150).mean() > 0.005  # glowing spikes / traces present
    sheet = render_proof_sheet(960, 570)
    assert sheet.size == (960, 570)
    sheet.save(tmp_path / "sheet.png")
    assert Image.open(tmp_path / "sheet.png").size == (960, 570)


def test_demo_gif(tmp_path: Path) -> None:
    out = render_demo_gif(
        tmp_path / "demo.gif", width=240, height=135, fps=5, seconds=2.0
    )
    im = Image.open(out)
    assert im.size == (240, 135)
    assert im.n_frames == 10
    assert out.stat().st_size < 8 * 1024 * 1024


def test_render_cache_consistency() -> None:
    a = get_simulation("gamma-oscillation", {"drive": 1.2})
    b = get_simulation("gamma-oscillation", SimOverrides(drive=1.2))
    assert a is b


def test_cli_list_render_analyze(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli_main(["list"]) == 0
    out = capsys.readouterr().out
    for pid in EXPECTED:
        assert pid in out
    png = tmp_path / "f.png"
    js = tmp_path / "f.json"
    assert (
        cli_main(
            [
                "render",
                "--preset",
                "stdp-associative",
                "--out",
                str(png),
                "--width",
                "480",
                "--height",
                "270",
                "--json",
                str(js),
                "--stdp-lr",
                "0.01",
            ]
        )
        == 0
    )
    assert Image.open(png).size == (480, 270)
    assert "spikes" in json.loads(js.read_text())
    capsys.readouterr()
    assert cli_main(["analyze", "--preset", "gamma-oscillation"]) == 0
    assert json.loads(capsys.readouterr().out)["preset"] == "gamma-oscillation"
    assert (
        cli_main(
            [
                "sheet",
                "--out",
                str(tmp_path / "s.png"),
                "--width",
                "960",
                "--height",
                "570",
            ]
        )
        == 0
    )
    assert (tmp_path / "s.png").exists()
    assert (
        cli_main(
            [
                "demo",
                "--out",
                str(tmp_path / "d.gif"),
                "--width",
                "160",
                "--height",
                "90",
                "--fps",
                "5",
                "--seconds",
                "1.2",
            ]
        )
        == 0
    )
    assert (tmp_path / "d.gif").exists()


def test_cli_rejects_unknown_preset() -> None:
    with pytest.raises(SystemExit):
        cli_main(["render", "--preset", "unknown"])


def test_studio_html_and_endpoints() -> None:
    html = build_studio_html()
    for text in (
        "E/I Balance",
        "External Drive",
        "STDP Learning Rate",
        "Noise",
        "Export PNG",
        "Export JSON",
    ):
        assert text in html
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert b"NEUROSPIKE STUDIO" in urlopen(base + "/").read()
        data = json.loads(
            urlopen(base + "/api/analyze?preset=gamma-oscillation&drive=1.1").read()
        )
        assert data["preset"] == "gamma-oscillation"
        png = urlopen(base + "/api/render?preset=visual-v1&phase=0.5&noise=2").read()
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        spikes = json.loads(urlopen(base + "/api/spikes?preset=motor-cortex").read())
        assert spikes["telemetry"]["preset"] == "motor-cortex"
        bad = json.loads(urlopen(base + "/api/analyze?preset=bogus&drive=abc").read())
        assert bad["preset"] == "motor-cortex"
    finally:
        server.shutdown()
        server.server_close()
