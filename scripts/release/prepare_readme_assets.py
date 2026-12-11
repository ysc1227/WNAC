"""Create local README badges and an SVG frame around an unchanged paper PNG."""

from __future__ import annotations

import argparse
import base64
import hashlib
from pathlib import Path
import struct


BADGES = {
    "paper": (144, "Paper · Soon", "#4338ca",
              '<path d="M4 2h9l4 4v12H4zM13 2v5h4M7 10h7M7 13h7M7 16h4"/>'),
    "audio-demo": (152, "Audio Demo", "#c2410c",
                   '<path d="M3 12V10a7 7 0 0 1 14 0v2"/>'
                   '<rect x="2" y="11" width="4" height="7" rx="2"/>'
                   '<rect x="14" y="11" width="4" height="7" rx="2"/>'),
    "source-code": (150, "Source Code", "#1e293b",
                    '<path d="m6 5-5 5 5 5m8-10 5 5-5 5m-3-13-2 16"/>'),
    "models": (154, "Models · Soon", "#8a5a00",
               '<path d="m10 1 8 4.5v9L10 19l-8-4.5v-9L10 1Z"/>'
               '<path d="m2 5.5 8 4.5 8-4.5M10 10v9"/>'),
    "reproducibility": (164, "Reproducibility", "#0f766e",
                        '<path d="M3 2h10l4 4v12H3zM13 2v5h4M6 10h8M6 14h6"/>'),
    "demo-source": (156, "Demo Source", "#475569",
                    '<rect x="1" y="3" width="18" height="15" rx="3"/>'
                    '<path d="M1 8h18M5 5.5h.1M8 5.5h.1m0 5-2 2 2 2m4-4 2 2-2 2"/>'),
}


def badge_svg(width: int, title: str, color: str, icon: str) -> str:
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="38" viewBox="0 0 {width} 38" role="img" aria-labelledby="title">
  <title id="title">{title}</title>
  <rect x="0.5" y="0.5" width="{width - 1}" height="37" rx="18.5" fill="{color}" stroke="#ffffff" stroke-opacity=".16"/>
  <g transform="translate(15 9)" fill="none" stroke="#ffffff" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">{icon}</g>
  <text x="46" y="24" fill="#ffffff" font-family="Arial, Helvetica, sans-serif" font-size="13" font-weight="600">{title}</text>
</svg>
'''


def figure_svg(data: bytes) -> str:
    if not data.startswith(b"\x89PNG\r\n\x1a\n") or data[12:16] != b"IHDR":
        raise ValueError("Expected a PNG figure")
    width, height = struct.unpack(">II", data[16:24])
    padding = 100
    outer_w, outer_h = width + 2 * padding, height + 2 * padding
    encoded = base64.b64encode(data).decode("ascii")
    digest = hashlib.sha256(data).hexdigest()
    return f'''<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{outer_w}" height="{outer_h}" viewBox="0 0 {outer_w} {outer_h}" role="img" aria-labelledby="title description">
  <title id="title">Wavescale Neural Audio Codec and blockwise autoregressive generation</title>
  <desc id="description">Figure 2 from the WNAC paper. The original PNG is embedded unchanged on a white canvas so its text remains readable in light and dark themes.</desc>
  <!-- Embedded paper PNG SHA-256: {digest} -->
  <rect x="1" y="1" width="{outer_w - 2}" height="{outer_h - 2}" rx="64" fill="#ffffff" stroke="#e2e8f0" stroke-width="2"/>
  <image x="{padding}" y="{padding}" width="{width}" height="{height}" xlink:href="data:image/png;base64,{encoded}"/>
</svg>
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", type=Path, required=True, help="Original architecture figure PNG.")
    parser.add_argument("--output", type=Path, default=Path("assets"))
    args = parser.parse_args()
    framed = figure_svg(args.figure.read_bytes())
    badges = args.output / "badges"
    figures = args.output / "figures"
    badges.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    for name, values in BADGES.items():
        (badges / f"{name}.svg").write_text(badge_svg(*values))
    (figures / "wnac-overview.svg").write_text(framed)
    print(f"Created {len(BADGES)} badges and the framed, unchanged paper figure under {args.output}")


if __name__ == "__main__":
    main()
