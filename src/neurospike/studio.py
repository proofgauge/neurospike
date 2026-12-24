"""Zero-dependency dark-mode local interactive web studio for neurospike."""

from __future__ import annotations

import io
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from neurospike.presets import PRESET_ORDER, get_preset, list_presets
from neurospike.renderer import get_simulation, render_frame
from neurospike.solver import SimOverrides, spike_train_json, telemetry

SLIDERS = (
    ("ei", "E/I Balance", 0.4, 2.5, 0.05, 1.0),
    ("drive", "External Drive", 0.2, 2.5, 0.05, 1.0),
    ("stdp", "STDP Learning Rate", 0.0, 0.02, 0.0005, None),
    ("noise", "Noise", 0.0, 6.0, 0.1, None),
)


def _defaults(preset_id: str) -> dict[str, float]:
    spec = get_preset(preset_id)
    return {
        "ei": spec.ei_balance,
        "drive": 1.0,
        "stdp": spec.stdp_lr,
        "noise": spec.noise,
    }


def build_studio_html() -> str:
    """Return the self-contained dark-mode studio HTML page."""
    options_html = "\n".join(
        f'<option value="{spec.preset_id}">{spec.title} ({spec.preset_id})</option>'
        for spec in list_presets()
    )
    defaults = {pid: _defaults(pid) for pid in PRESET_ORDER}
    sliders_html = "\n".join(
        f'<label>{label} <strong id="v_{sid}"></strong></label>\n'
        f'<input id="{sid}" type="range" min="{lo}" max="{hi}" step="{st}" />'
        for sid, label, lo, hi, st, _ in SLIDERS
    )
    return (
        """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>neurospike studio</title>
<style>
  :root { --bg:#05070d; --panel:#0a0e18; --border:#22304c; --text:#e8f0ff; --muted:#8094b4; --accent:#46ebff; --mag:#ff50dc; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background: var(--bg); color: var(--text); }
  header { padding: 14px 22px; border-bottom: 1px solid var(--border); display:flex; justify-content:space-between; align-items:center; }
  header h1 { margin:0; font-size:16px; letter-spacing:0.1em; }
  header span { color: var(--accent); font-size:12px; }
  main { display:grid; grid-template-columns: 300px 1fr; gap:16px; padding:16px 22px; max-width:1460px; margin:0 auto; }
  .panel { background: var(--panel); border:1px solid var(--border); border-radius:10px; padding:16px; }
  label { display:flex; justify-content:space-between; font-size:12px; color: var(--muted); margin-top:14px; }
  label strong { color: var(--accent); }
  select, input[type=range] { width:100%; margin-top:6px; }
  select { background:#080c16; color: var(--text); border:1px solid var(--border); border-radius:6px; padding:7px; }
  input[type=range] { accent-color: var(--mag); }
  .row { display:flex; gap:8px; }
  button, a.btn { margin-top:14px; flex:1; text-align:center; padding:9px; background:#101a30; color: var(--accent); border:1px solid var(--accent); border-radius:6px; cursor:pointer; font-family:inherit; font-weight:bold; text-decoration:none; font-size:12px; }
  button:hover, a.btn:hover { background:#18284a; }
  .preview img { width:100%; border-radius:8px; border:1px solid var(--border); display:block; background:#000; }
  .metrics { display:grid; grid-template-columns: repeat(5, 1fr); gap:10px; margin-top:12px; }
  .card { background:#070b14; border:1px solid var(--border); border-radius:6px; padding:10px; }
  .card .k { font-size:10px; color: var(--muted); }
  .card .v { font-size:15px; font-weight:bold; margin-top:4px; }
  #status { font-size:11px; color: var(--muted); margin-top:10px; }
</style>
</head>
<body>
<header>
  <h1>NEUROSPIKE STUDIO</h1>
  <span>Izhikevich Spiking Network &middot; STDP &middot; 64-Channel Cortical BCI Array</span>
</header>
<main>
  <section class="panel">
    <label for="preset">Preset</label>
    <select id="preset">"""
        + options_html
        + """</select>
    """
        + sliders_html
        + """
    <label>Time Phase <strong id="v_phase">1.00</strong></label>
    <input id="phase" type="range" min="0" max="1" step="0.01" value="1" />
    <div class="row">
      <button id="playBtn">Play</button>
      <button id="resetBtn">Reset</button>
    </div>
    <div class="row">
      <a class="btn" id="pngBtn" download="neurospike.png">Export PNG</a>
      <a class="btn" id="jsonBtn" download="neurospike-spikes.json">Export JSON</a>
    </div>
    <div id="status">ready</div>
  </section>
  <section>
    <div class="preview"><img id="view" alt="neurospike render" /></div>
    <div class="metrics" id="metrics"></div>
  </section>
</main>
<script>
const DEFAULTS = """
        + json.dumps(defaults)
        + """;
const ids = ["ei", "drive", "stdp", "noise"];
let timer = null, playing = null, seq = 0;
function query() {
  const q = new URLSearchParams();
  q.set("preset", document.getElementById("preset").value);
  q.set("phase", document.getElementById("phase").value);
  for (const id of ids) q.set(id, document.getElementById(id).value);
  return q.toString();
}
function labels() {
  for (const id of ids) document.getElementById("v_" + id).textContent = Number(document.getElementById(id).value).toFixed(id === "stdp" ? 4 : 2);
  document.getElementById("v_phase").textContent = Number(document.getElementById("phase").value).toFixed(2);
}
function refresh() {
  labels();
  const my = ++seq;
  document.getElementById("status").textContent = "simulating...";
  const qs = query();
  const img = document.getElementById("view");
  const next = new Image();
  next.onload = function() { if (my === seq) { img.src = next.src; } };
  next.src = "/api/render?" + qs;
  document.getElementById("pngBtn").href = "/api/render?" + qs;
  document.getElementById("jsonBtn").href = "/api/spikes?" + qs;
  fetch("/api/analyze?" + qs).then(r => r.json()).then(m => {
    if (my !== seq) return;
    const cards = [
      ["FIRING RATE", m.mean_rate_hz.toFixed(1) + " Hz"],
      ["GAMMA POWER", (m.band_power.gamma * 100).toFixed(1) + " %"],
      ["SYNCHRONY", m.synchrony_index.toFixed(2)],
      ["SYNAPTIC DW", (m.stdp_delta_w >= 0 ? "+" : "") + m.stdp_delta_w.toFixed(3)],
      ["BCI DECODE MSE", m.bci_decode_mse.toFixed(3)]
    ];
    document.getElementById("metrics").innerHTML = cards.map(c => '<div class="card"><div class="k">' + c[0] + '</div><div class="v">' + c[1] + '</div></div>').join("");
    document.getElementById("status").textContent = m.title + " | " + m.total_spikes + " spikes | peak LFP " + m.peak_lfp_freq_hz.toFixed(1) + " Hz";
  });
}
function applyPresetDefaults() {
  const d = DEFAULTS[document.getElementById("preset").value];
  for (const id of ids) document.getElementById(id).value = d[id];
  refresh();
}
document.getElementById("preset").addEventListener("change", applyPresetDefaults);
document.getElementById("resetBtn").addEventListener("click", applyPresetDefaults);
for (const id of ids) document.getElementById(id).addEventListener("input", function() { labels(); clearTimeout(timer); timer = setTimeout(refresh, 250); });
document.getElementById("phase").addEventListener("input", function() {
  labels();
  const qs = query();
  document.getElementById("view").src = "/api/render?" + qs;
  document.getElementById("pngBtn").href = "/api/render?" + qs;
});
document.getElementById("playBtn").addEventListener("click", function() {
  if (playing) { clearInterval(playing); playing = null; this.textContent = "Play"; return; }
  this.textContent = "Pause";
  playing = setInterval(function() {
    const p = document.getElementById("phase");
    p.value = (Number(p.value) + 0.04) % 1.0;
    p.dispatchEvent(new Event("input"));
  }, 200);
});
applyPresetDefaults();
</script>
</body>
</html>
"""
    )


def _parse_params(qs: dict[str, list[str]]) -> tuple[str, float, SimOverrides]:
    preset = qs.get("preset", ["motor-cortex"])[0]
    if preset not in PRESET_ORDER:
        preset = "motor-cortex"
    try:
        phase = float(qs.get("phase", ["1.0"])[0])
    except ValueError:
        phase = 1.0

    def num(key: str) -> float | None:
        if qs.get(key):
            try:
                return float(qs[key][0])
            except ValueError:
                return None
        return None

    ov = SimOverrides(
        ei_balance=num("ei"),
        drive=num("drive"),
        stdp_lr=num("stdp"),
        noise=num("noise"),
    )
    return preset, phase, ov


def make_handler() -> type[BaseHTTPRequestHandler]:
    html_bytes = build_studio_html().encode("utf-8")

    class StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send(self, body: bytes, ctype: str, filename: str | None = None) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if filename:
                self.send_header(
                    "Content-Disposition", f'attachment; filename="{filename}"'
                )
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)

            if parsed.path in ("/", "/index.html"):
                self._send(html_bytes, "text/html; charset=utf-8")
                return

            if parsed.path == "/api/analyze":
                preset, _, ov = _parse_params(qs)
                self._send(
                    json.dumps(telemetry(get_simulation(preset, ov))).encode("utf-8"),
                    "application/json",
                )
                return

            if parsed.path == "/api/render":
                preset, phase, ov = _parse_params(qs)
                img = render_frame(
                    preset, phase=phase, width=960, height=540, overrides=ov
                )
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                self._send(buf.getvalue(), "image/png")
                return

            if parsed.path == "/api/spikes":
                preset, _, ov = _parse_params(qs)
                body = json.dumps(spike_train_json(preset, ov)).encode("utf-8")
                self._send(body, "application/json", f"neurospike-{preset}-spikes.json")
                return

            self.send_error(HTTPStatus.NOT_FOUND)

    return StudioHandler


def serve_studio(host: str = "127.0.0.1", port: int = 8765) -> None:
    """Start the local dark-mode neurospike studio HTTP server."""
    server = ThreadingHTTPServer((host, port), make_handler())
    print(f"neurospike studio listening on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
