#!/usr/bin/env python3
"""
EyeText AI — Local Telemetry & Adaptive SVG Dashboard Generator.
Pure Python 3 standard library. Scans real source files and reads
data/benchmark/benchmark_report.json without fabricating any numbers.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "assets"
DATA_DIR = ROOT / "data"
STATS_PATH = DATA_DIR / "stats.json"
BENCH_PATH = DATA_DIR / "benchmark" / "benchmark_report.json"
README_PATH = ROOT / "README.md"

EXT_LANG = {
    ".py": "Python",
    ".js": "JavaScript",
    ".mjs": "JavaScript",
    ".html": "HTML",
    ".css": "CSS",
    ".kt": "Kotlin",
    ".ps1": "PowerShell",
    ".bat": "Batchfile",
}
SCAN_DIRS = ["src", "web", "android", "desktop_eye_control", "scripts", "tests"]

PALETTES = {
    "dark": {
        "bg0": "#09090B",
        "bg1": "#0D1117",
        "card_border": "#1F2937",
        "grid": "#1E293B",
        "grid_opacity": "0.35",
        "text_primary": "#F8FAFC",
        "text_secondary": "#94A3B8",
        "text_muted": "#64748B",
        "blue": "#38BDF8",
        "cyan": "#22D3EE",
        "violet": "#818CF8",
        "emerald": "#34D399",
        "amber": "#FBBF24",
        "rose": "#FB7185",
        "bar_track": "#1E293B",
        "chip_bg": "#0F172A",
        "chip_border": "#1E293B",
        "glow_opacity": "0.22",
    },
    "light": {
        "bg0": "#FFFFFF",
        "bg1": "#F8FAFC",
        "card_border": "#CBD5E1",
        "grid": "#CBD5E1",
        "grid_opacity": "0.45",
        "text_primary": "#0F172A",
        "text_secondary": "#475569",
        "text_muted": "#64748B",
        "blue": "#0284C7",
        "cyan": "#0891B2",
        "violet": "#4F46E5",
        "emerald": "#059669",
        "amber": "#D97706",
        "rose": "#E11D48",
        "bar_track": "#E2E8F0",
        "chip_bg": "#F1F5F9",
        "chip_border": "#CBD5E1",
        "glow_opacity": "0.14",
    },
}

LANG_COLOR = {
    "Python": "blue",
    "JavaScript": "amber",
    "HTML": "rose",
    "CSS": "violet",
    "Kotlin": "cyan",
    "PowerShell": "emerald",
    "Batchfile": "blue",
}


def esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def fmt_bytes(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f} MB"
    if n >= 1_000:
        return f"{n / 1_000:.1f} KB"
    return f"{n} B"


def collect_stats() -> dict[str, Any]:
    lang_bytes: dict[str, int] = {}
    lang_lines: dict[str, int] = {}
    modules: dict[str, dict[str, int]] = {}
    total_files = 0
    total_lines = 0
    total_bytes = 0

    for d in SCAN_DIRS:
        base = ROOT / d
        if not base.exists():
            continue
        for f in sorted(base.rglob("*")):
            if not f.is_file() or any(part in {"node_modules", ".venv", "__pycache__", "build", ".gradle"} for part in f.parts):
                continue
            # Exclude this dashboard generator itself so metrics reflect EyeText AI app code
            if f.resolve() == Path(__file__).resolve():
                continue
            lang = EXT_LANG.get(f.suffix.lower())
            if not lang:
                continue
            raw = f.read_bytes()
            size = len(raw)
            lines = raw.decode("utf-8", errors="replace").count("\n") + (1 if raw else 0)
            total_files += 1
            total_lines += lines
            total_bytes += size
            lang_bytes[lang] = lang_bytes.get(lang, 0) + size
            lang_lines[lang] = lang_lines.get(lang, 0) + lines
            m = modules.setdefault(d, {"files": 0, "lines": 0, "bytes": 0})
            m["files"] += 1
            m["lines"] += lines
            m["bytes"] += size

    languages = [
        {
            "name": k,
            "bytes": v,
            "lines": lang_lines[k],
            "pct": round((v / total_bytes) * 100, 2) if total_bytes else 0.0,
        }
        for k, v in sorted(lang_bytes.items(), key=lambda kv: -kv[1])
    ]

    bench = {}
    if BENCH_PATH.exists():
        b = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
        bench = {
            "total_cases": int(b.get("total_cases", 0)),
            "positive_cases": int(b.get("positive_cases", 0)),
            "negative_control_cases": int(b.get("negative_control_cases", 0)),
            "exact_match_rate": float(b.get("exact_match_rate", 0.0)),
            "avg_cer": float(b.get("avg_cer", 0.0)),
            "false_positive_rate": float(b.get("false_positive_rate", 0.0)),
            "avg_latency_ms": float(b.get("avg_latency_ms", 0.0)),
        }

    return {
        "repo": "eyetext-ai",
        "total_files": total_files,
        "total_lines": total_lines,
        "total_bytes": total_bytes,
        "languages": languages,
        "modules": [{"name": k, **v} for k, v in sorted(modules.items(), key=lambda kv: -kv[1]["lines"])],
        "benchmark": bench,
    }


def build_banner(stats: dict[str, Any], theme: str) -> str:
    p = PALETTES[theme]
    b = stats.get("benchmark") or {}
    exact_pct = f"{b.get('exact_match_rate', 0.0) * 100:.0f}%" if b else "N/A"
    chips = [
        ("TRACKING", "478-PT + IRIS"),
        ("BENCHMARK", f"{exact_pct} EXACT MATCH"),
        ("SOURCE", f"{stats['total_files']} FILES"),
        ("VOLUME", f"{stats['total_lines']:,} LOC"),
        ("TARGETS", "WEB · DESKTOP · ANDROID"),
    ]
    chip_w = [142, 162, 126, 134, 212]
    cx = 56
    chip_xml = []
    for i, ((lbl, val), w) in enumerate(zip(chips, chip_w)):
        acc = [p["blue"], p["emerald"], p["violet"], p["cyan"], p["blue"]][i % 5]
        chip_xml.append(
            f"""
    <g transform="translate({cx}, 222)">
      <rect width="{w}" height="40" rx="8" fill="{p['chip_bg']}" stroke="{p['chip_border']}" stroke-width="1"/>
      <rect x="0" y="10" width="2.5" height="20" rx="1.25" fill="{acc}"/>
      <text x="14" y="16" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="9" font-weight="600" letter-spacing="1.2" fill="{p['text_muted']}">{esc(lbl)}</text>
      <text x="14" y="31" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="11.5" font-weight="700" fill="{p['text_primary']}">{esc(val)}</text>
    </g>"""
        )
        cx += w + 12

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 300" width="100%" role="img" aria-label="EyeText AI Banner">
  <defs>
    <linearGradient id="bg-{theme}" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="{p['bg0']}"/>
      <stop offset="55%" stop-color="{p['bg1']}"/>
      <stop offset="100%" stop-color="{p['bg0']}"/>
    </linearGradient>
    <linearGradient id="acc-{theme}" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="{p['blue']}"/>
      <stop offset="50%" stop-color="{p['cyan']}"/>
      <stop offset="100%" stop-color="{p['violet']}"/>
    </linearGradient>
    <radialGradient id="gl-{theme}" cx="0.16" cy="0.2" r="0.52">
      <stop offset="0%" stop-color="{p['blue']}" stop-opacity="{p['glow_opacity']}"/>
      <stop offset="100%" stop-color="{p['blue']}" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="gr-{theme}" cx="0.86" cy="0.72" r="0.48">
      <stop offset="0%" stop-color="{p['cyan']}" stop-opacity="{p['glow_opacity']}"/>
      <stop offset="100%" stop-color="{p['cyan']}" stop-opacity="0"/>
    </radialGradient>
    <pattern id="grid-{theme}" width="40" height="40" patternUnits="userSpaceOnUse">
      <path d="M 40 0 L 0 0 0 40" fill="none" stroke="{p['grid']}" stroke-width="0.8" stroke-opacity="{p['grid_opacity']}"/>
    </pattern>
    <linearGradient id="scan-{theme}" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="{p['cyan']}" stop-opacity="0"/>
      <stop offset="50%" stop-color="{p['cyan']}" stop-opacity="0.95"/>
      <stop offset="100%" stop-color="{p['violet']}" stop-opacity="0"/>
    </linearGradient>
    <clipPath id="clip-{theme}">
      <rect x="8" y="8" width="1184" height="284" rx="18"/>
    </clipPath>
  </defs>

  <g clip-path="url(#clip-{theme})">
    <rect width="1200" height="300" fill="url(#bg-{theme})"/>
    <rect width="1200" height="300" fill="url(#grid-{theme})"/>
    <rect width="1200" height="300" fill="url(#gl-{theme})"/>
    <rect width="1200" height="300" fill="url(#gr-{theme})"/>

    <!-- Iris / Corneal Specular Reticle -->
    <g transform="translate(1042, 152)" opacity="0.65">
      <path d="M -92 0 Q 0 -64 92 0 Q 0 64 -92 0 Z" fill="none" stroke="{p['blue']}" stroke-width="1.3" opacity="0.7"/>
      <circle r="40" fill="none" stroke="{p['cyan']}" stroke-width="1.2" stroke-dasharray="6 6">
        <animateTransform attributeName="transform" type="rotate" from="0" to="360" dur="30s" repeatCount="indefinite"/>
      </circle>
      <circle r="22" fill="none" stroke="{p['violet']}" stroke-width="1.3"/>
      <circle r="8" fill="{p['cyan']}" opacity="0.85">
        <animate attributeName="r" values="7;10;7" dur="2.6s" repeatCount="indefinite"/>
      </circle>
      <circle cx="-12" cy="-12" r="3" fill="{p['text_primary']}" opacity="0.9"/>
      <line x1="-102" y1="0" x2="102" y2="0" stroke="{p['grid']}" stroke-width="0.8"/>
      <line x1="0" y1="-72" x2="0" y2="72" stroke="{p['grid']}" stroke-width="0.8"/>
      <text x="0" y="96" text-anchor="middle" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="9" letter-spacing="1.4" fill="{p['text_muted']}">CORNEAL LOCK</text>
    </g>

    <rect x="-340" y="8" width="340" height="2.5" fill="url(#scan-{theme})">
      <animate attributeName="x" from="-340" to="1200" dur="4.8s" repeatCount="indefinite"/>
    </rect>
  </g>

  <rect x="8.5" y="8.5" width="1183" height="283" rx="18" fill="none" stroke="{p['card_border']}" stroke-width="1.2"/>
  <path d="M 28 46 L 28 28 L 46 28" fill="none" stroke="{p['blue']}" stroke-width="2" stroke-linecap="round"/>
  <path d="M 1154 28 L 1172 28 L 1172 46" fill="none" stroke="{p['cyan']}" stroke-width="2" stroke-linecap="round"/>
  <path d="M 28 254 L 28 272 L 46 272" fill="none" stroke="{p['violet']}" stroke-width="2" stroke-linecap="round"/>
  <path d="M 1154 272 L 1172 272 L 1172 254" fill="none" stroke="{p['blue']}" stroke-width="2" stroke-linecap="round"/>

  <g transform="translate(56, 54)">
    <circle cx="5" cy="-4" r="4" fill="{p['emerald']}">
      <animate attributeName="opacity" values="1;0.35;1" dur="2.1s" repeatCount="indefinite"/>
    </circle>
    <text x="18" y="0" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="11.5" font-weight="600" letter-spacing="1.8" fill="{p['text_secondary']}">FACE &amp; CORNEAL VISION STUDIO  //  PHASES 1–9</text>
  </g>
  <rect x="56" y="72" width="840" height="1" fill="url(#acc-{theme})" opacity="0.5"/>
  <text x="56" y="142" font-family="ui-sans-serif, -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Helvetica, Arial, sans-serif" font-size="54" font-weight="800" letter-spacing="-1.2" fill="{p['text_primary']}">EyeText AI<tspan fill="url(#acc-{theme})">.</tspan></text>
  <text x="56" y="178" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="13.5" font-weight="600" letter-spacing="2" fill="{p['blue']}">CORNEAL OCR  <tspan fill="{p['text_muted']}">·</tspan>  EYE TRACKING  <tspan fill="{p['text_muted']}">·</tspan>  CAMERAX + ML KIT</text>
  <text x="56" y="202" font-family="ui-sans-serif, -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Helvetica, Arial, sans-serif" font-size="13.5" fill="{p['text_secondary']}">Capture → Eye detection → Reflection extraction → Radial unwarp → Multi-pass OCR &amp; CER/WER benchmarking.</text>
  {"".join(chip_xml)}
</svg>
"""


def build_divider(theme: str) -> str:
    p = PALETTES[theme]
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 24" width="100%" role="presentation">
  <defs>
    <linearGradient id="dl-{theme}" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="{p['card_border']}" stop-opacity="0"/>
      <stop offset="25%" stop-color="{p['blue']}" stop-opacity="0.55"/>
      <stop offset="50%" stop-color="{p['cyan']}" stop-opacity="0.85"/>
      <stop offset="75%" stop-color="{p['violet']}" stop-opacity="0.55"/>
      <stop offset="100%" stop-color="{p['card_border']}" stop-opacity="0"/>
    </linearGradient>
    <linearGradient id="dp-{theme}" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="{p['cyan']}" stop-opacity="0"/>
      <stop offset="50%" stop-color="{p['cyan']}" stop-opacity="1"/>
      <stop offset="100%" stop-color="{p['violet']}" stop-opacity="0"/>
    </linearGradient>
  </defs>
  <line x1="20" y1="12" x2="1180" y2="12" stroke="url(#dl-{theme})" stroke-width="1"/>
  <rect x="-240" y="10.75" width="240" height="2.5" rx="1.25" fill="url(#dp-{theme})">
    <animate attributeName="x" from="-240" to="1200" dur="4.4s" repeatCount="indefinite"/>
  </rect>
  <polygon points="600,6 606,12 600,18 594,12" fill="{p['bg0']}" stroke="{p['cyan']}" stroke-width="1.4"/>
</svg>
"""


def build_progress(stats: dict[str, Any], theme: str) -> str:
    p = PALETTES[theme]
    langs = stats["languages"][:6]
    total_bytes = stats["total_bytes"] or 1
    seg_xml = []
    cx = 40.0
    for lang in langs:
        color = p[LANG_COLOR.get(lang["name"], "blue")]
        w = max(2.0, (lang["bytes"] / total_bytes) * 620.0)
        seg_xml.append(f'<rect x="{cx:.1f}" y="82" width="{w:.1f}" height="12" fill="{color}"/>')
        cx += w

    rows_xml = []
    ry = 118
    for i, lang in enumerate(langs):
        color = p[LANG_COLOR.get(lang["name"], "blue")]
        tw = max(4.0, (lang["pct"] / 100.0) * 330.0)
        rows_xml.append(
            f"""
    <g transform="translate(40, {ry})">
      <circle cx="5" cy="5" r="4" fill="{color}"/>
      <text x="18" y="9" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="12" font-weight="600" fill="{p['text_primary']}">{esc(lang['name'])}</text>
      <rect x="128" y="1" width="330" height="8" rx="4" fill="{p['bar_track']}"/>
      <rect x="128" y="1" width="{tw:.1f}" height="8" rx="4" fill="{color}">
        <animate attributeName="width" from="0" to="{tw:.1f}" dur="0.85s" begin="{i * 0.08:.2f}s" fill="freeze"/>
      </rect>
      <text x="620" y="9" text-anchor="end" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="11.5" fill="{p['text_secondary']}">{lang['pct']:.1f}% · {lang['lines']:,} LOC</text>
    </g>"""
        )
        ry += 26

    b = stats.get("benchmark") or {}
    kpis = [
        ("EXACT MATCH", f"{b.get('exact_match_rate', 0)*100:.0f}%", f"{b.get('positive_cases', 0)} positive cases", p["emerald"]),
        ("AVG CER", f"{b.get('avg_cer', 0)*100:.1f}%", "char error rate", p["cyan"]),
        ("FALSE POSITIVE", f"{b.get('false_positive_rate', 0)*100:.1f}%", f"{b.get('negative_control_cases', 0)} negative control", p["blue"]),
        ("AVG LATENCY", f"{b.get('avg_latency_ms', 0):.0f} ms", f"{b.get('total_cases', 0)} synthetic cases", p["violet"]),
    ]
    kpi_xml = []
    pos = [(724, 82), (946, 82), (724, 182), (946, 182)]
    for (kx, ky), (lbl, val, sub, acc) in zip(pos, kpis):
        kpi_xml.append(
            f"""
    <g transform="translate({kx}, {ky})">
      <rect width="212" height="84" rx="10" fill="{p['chip_bg']}" stroke="{p['chip_border']}" stroke-width="1"/>
      <rect x="14" y="0" width="44" height="2" rx="1" fill="{acc}"/>
      <text x="16" y="25" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="9.5" font-weight="600" letter-spacing="1.2" fill="{p['text_muted']}">{esc(lbl)}</text>
      <text x="16" y="54" font-family="ui-sans-serif, -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Helvetica, Arial, sans-serif" font-size="24" font-weight="800" fill="{p['text_primary']}">{esc(val)}</text>
      <text x="16" y="72" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="10" fill="{p['text_secondary']}">{esc(sub)}</text>
    </g>"""
        )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 292" width="100%" role="img" aria-label="EyeText AI Language and Benchmark Telemetry">
  <defs>
    <clipPath id="sc-{theme}"><rect x="40" y="82" width="620" height="12" rx="6"/></clipPath>
    <linearGradient id="cg-{theme}" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="{p['bg1']}"/>
      <stop offset="100%" stop-color="{p['bg0']}"/>
    </linearGradient>
  </defs>
  <rect x="8" y="8" width="1184" height="276" rx="16" fill="url(#cg-{theme})" stroke="{p['card_border']}" stroke-width="1.2"/>
  <line x1="692" y1="30" x2="692" y2="262" stroke="{p['card_border']}" stroke-width="1" stroke-dasharray="3 5"/>

  <text x="40" y="46" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="11" font-weight="700" letter-spacing="1.8" fill="{p['blue']}">01 // CODEBASE DISTRIBUTION</text>
  <text x="660" y="46" text-anchor="end" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="10.5" fill="{p['text_muted']}">{esc(fmt_bytes(stats['total_bytes']))}</text>
  <text x="40" y="66" font-family="ui-sans-serif, -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Helvetica, Arial, sans-serif" font-size="13" fill="{p['text_secondary']}">{stats['total_files']} source files · {stats['total_lines']:,} total lines across Python, Web, Desktop &amp; Android</text>
  <rect x="40" y="82" width="620" height="12" rx="6" fill="{p['bar_track']}"/>
  <g clip-path="url(#sc-{theme})">{"".join(seg_xml)}</g>
  {"".join(rows_xml)}

  <text x="724" y="46" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="11" font-weight="700" letter-spacing="1.8" fill="{p['emerald']}">02 // BENCHMARK REPORT</text>
  <text x="1158" y="46" text-anchor="end" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="10" fill="{p['text_muted']}">SYNTHETIC DATASET</text>
  <text x="724" y="66" font-family="ui-sans-serif, -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Helvetica, Arial, sans-serif" font-size="13" fill="{p['text_secondary']}">Loaded from data/benchmark/benchmark_report.json</text>
  {"".join(kpi_xml)}
</svg>
"""


def build_footer(theme: str) -> str:
    p = PALETTES[theme]
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 72" width="100%" role="presentation">
  <defs>
    <linearGradient id="fl-{theme}" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="{p['blue']}" stop-opacity="0"/>
      <stop offset="50%" stop-color="{p['cyan']}" stop-opacity="0.9"/>
      <stop offset="100%" stop-color="{p['violet']}" stop-opacity="0"/>
    </linearGradient>
    <linearGradient id="fs-{theme}" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="{p['cyan']}" stop-opacity="0"/>
      <stop offset="50%" stop-color="{p['cyan']}" stop-opacity="0.9"/>
      <stop offset="100%" stop-color="{p['violet']}" stop-opacity="0"/>
    </linearGradient>
  </defs>
  <rect x="8" y="8" width="1184" height="56" rx="12" fill="{p['bg1']}" stroke="{p['card_border']}" stroke-width="1"/>
  <rect x="8" y="8" width="1184" height="2" rx="1" fill="url(#fl-{theme})"/>
  <rect x="-240" y="8" width="240" height="2" fill="url(#fs-{theme})">
    <animate attributeName="x" from="-240" to="1200" dur="5.6s" repeatCount="indefinite"/>
  </rect>
  <text x="36" y="41" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="11" font-weight="600" letter-spacing="1.4" fill="{p['text_secondary']}">EYETEXT AI // CORNEAL REFLECTION &amp; VISION STUDIO</text>
  <text x="1164" y="41" text-anchor="end" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="10.5" letter-spacing="1.2" fill="{p['text_muted']}">AUTO-SYNCED VIA GITHUB ACTIONS</text>
</svg>
"""


def write_svg(path: Path, content: str) -> None:
    ET.fromstring(content)
    path.write_text(content, encoding="utf-8")


def update_readme(stats: dict[str, Any]) -> bool:
    if not README_PATH.exists():
        return False
    txt = README_PATH.read_text(encoding="utf-8")
    start, end = "<!-- STATS:START -->", "<!-- STATS:END -->"
    if start not in txt or end not in txt:
        return False
    rows = [
        "| Subsystem | Files | Lines | Size |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for m in stats["modules"]:
        rows.append(f"| `{m['name']}/` | {m['files']} | {m['lines']:,} | `{fmt_bytes(m['bytes'])}` |")
    block = f"{start}\n" + "\n".join(rows) + f"\n{end}"
    new_txt = re.sub(re.escape(start) + r".*?" + re.escape(end), lambda _: block, txt, flags=re.S)
    if new_txt != txt:
        README_PATH.write_text(new_txt, encoding="utf-8")
        return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    if args.validate_only:
        json.loads(STATS_PATH.read_text(encoding="utf-8"))
        for svg in sorted(ASSETS_DIR.glob("*.svg")):
            ET.parse(svg)
        print(f"Validated {len(list(ASSETS_DIR.glob('*.svg')))} SVG assets.")
        return

    stats = collect_stats()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    STATS_PATH.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    for name, content_fn in (
        ("banner", lambda t: build_banner(stats, t)),
        ("divider", build_divider),
        ("progress", lambda t: build_progress(stats, t)),
        ("footer", build_footer),
    ):
        d = content_fn("dark")
        l = content_fn("light")
        write_svg(ASSETS_DIR / f"{name}-dark.svg", d)
        write_svg(ASSETS_DIR / f"{name}-light.svg", l)
        write_svg(ASSETS_DIR / f"{name}.svg", d)

    changed = update_readme(stats)
    print(f"eyetext-ai: files={stats['total_files']}, lines={stats['total_lines']}, readme_updated={changed}")


if __name__ == "__main__":
    main()
