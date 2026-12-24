"""Command-line interface for neurospike."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from neurospike.presets import PRESET_ORDER, list_presets
from neurospike.renderer import (
    get_simulation,
    render_demo_gif,
    render_frame,
    render_proof_sheet,
)
from neurospike.solver import SimOverrides, spike_train_json, telemetry
from neurospike.studio import serve_studio


def _add_override_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--preset", default="motor-cortex", choices=PRESET_ORDER, help="Preset ID"
    )
    p.add_argument(
        "--ei-balance",
        type=float,
        default=None,
        help="Inhibitory fraction multiplier (1.0 = 20%% I)",
    )
    p.add_argument(
        "--drive", type=float, default=None, help="External stimulus drive multiplier"
    )
    p.add_argument("--stdp-lr", type=float, default=None, help="STDP learning rate")
    p.add_argument("--noise", type=float, default=None, help="Membrane noise amplitude")
    p.add_argument("--seed", type=int, default=None, help="Random seed override")


def _overrides_from_args(args: argparse.Namespace) -> SimOverrides:
    return SimOverrides(
        ei_balance=args.ei_balance,
        drive=args.drive,
        stdp_lr=args.stdp_lr,
        noise=args.noise,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="neurospike",
        description="Spiking neural network (Izhikevich + STDP) & cortical BCI array simulator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List all available presets")

    p_an = sub.add_parser("analyze", help="Print spike / LFP / BCI telemetry as JSON")
    _add_override_args(p_an)

    p_ren = sub.add_parser("render", help="Render a single preset frame to PNG")
    _add_override_args(p_ren)
    p_ren.add_argument("--out", default="neurospike.png", help="Output PNG path")
    p_ren.add_argument("--width", type=int, default=960, help="Image width in pixels")
    p_ren.add_argument("--height", type=int, default=540, help="Image height in pixels")
    p_ren.add_argument(
        "--phase", type=float, default=1.0, help="Animation phase in [0, 1]"
    )
    p_ren.add_argument(
        "--json", default=None, help="Optional path to write spike-train JSON"
    )

    p_sh = sub.add_parser("sheet", help="Render the 3x2 6-preset proof sheet")
    p_sh.add_argument("--out", default="docs/proof-sheet.png", help="Output PNG path")
    p_sh.add_argument("--width", type=int, default=1920, help="Sheet width")
    p_sh.add_argument("--height", type=int, default=1140, help="Sheet height")

    p_dm = sub.add_parser("demo", help="Render animated showcase GIF")
    p_dm.add_argument("--out", default="docs/demo.gif", help="Output GIF path")
    p_dm.add_argument("--width", type=int, default=480, help="GIF width")
    p_dm.add_argument("--height", type=int, default=270, help="GIF height")
    p_dm.add_argument("--fps", type=int, default=10, help="Frames per second")
    p_dm.add_argument(
        "--seconds", type=float, default=6.0, help="GIF duration in seconds"
    )

    p_st = sub.add_parser(
        "studio", help="Launch dark-mode local interactive web studio"
    )
    p_st.add_argument("--host", default="127.0.0.1", help="Bind host")
    p_st.add_argument("--port", type=int, default=8765, help="Bind port")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "list":
        for spec in list_presets():
            print(f"{spec.preset_id:20s}  {spec.title:22s}  {spec.subtitle}")
        return 0

    if args.command == "analyze":
        res = get_simulation(args.preset, _overrides_from_args(args), args.seed)
        print(json.dumps(telemetry(res), indent=2))
        return 0

    if args.command == "render":
        ov = _overrides_from_args(args)
        img = render_frame(
            args.preset,
            phase=args.phase,
            width=args.width,
            height=args.height,
            overrides=ov,
            seed=args.seed,
        )
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        img.save(out)
        print(f"wrote {out}")
        if args.json:
            jp = Path(args.json)
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(spike_train_json(args.preset, ov, args.seed)))
            print(f"wrote {jp}")
        return 0

    if args.command == "sheet":
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        render_proof_sheet(args.width, args.height).save(out)
        print(f"wrote {out}")
        return 0

    if args.command == "demo":
        out = render_demo_gif(
            args.out,
            width=args.width,
            height=args.height,
            fps=args.fps,
            seconds=args.seconds,
        )
        print(f"wrote {out}")
        return 0

    if args.command == "studio":
        serve_studio(args.host, args.port)
        return 0

    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
