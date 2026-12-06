"""One-click open-source studio SoundFont (.sf2) downloader for PureTone Studio.

Downloads official open-source multi-sampled acoustic SoundFonts directly from
upstream mirrors into `soundfonts/` so the GitHub repository remains lightweight
and 100% free of large third-party binary assets.

Usage:
    python download_soundfonts.py
    python download_soundfonts.py --lite   # Download only GeneralUser_GS.sf2 (~30 MB)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

SOUNDFONTS = [
    {
        "key": "generaluser",
        "filename": "GeneralUser_GS.sf2",
        "url": "https://raw.githubusercontent.com/ROCKNIX/generaluser-gs/main/GeneralUser%20GS%20v1.471.sf2",
        "size_hint": "~30 MB",
        "license": "GeneralUser GS License (Free for personal & commercial audio production)",
    },
    {
        "key": "musescore",
        "filename": "MuseScore_General.sf2",
        "url": "https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf2",
        "size_hint": "~206 MB",
        "license": "MIT License (MuseScore Official Studio Orchestra & Grand Piano)",
    },
]


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = Request(url, headers={"User-Agent": "PureToneStudio/4.0"})
    t0 = time.perf_counter()
    with urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        got = 0
        with tmp.open("wb") as f:
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                if total > 0:
                    pct = got * 100.0 / total
                    mb = got / (1024 * 1024)
                    tot_mb = total / (1024 * 1024)
                    print(f"\r  -> {dest.name}: {mb:.1f} / {tot_mb:.1f} MB ({pct:.1f}%)", end="", flush=True)
    tmp.replace(dest)
    dt = time.perf_counter() - t0
    print(f"\r  [OK] {dest.name} downloaded ({dest.stat().st_size / (1024 * 1024):.1f} MB in {dt:.1f}s)          ")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download free open-source studio SoundFonts for PureTone Studio.")
    parser.add_argument("--lite", action="store_true", help="Only download GeneralUser_GS.sf2 (~30 MB)")
    args = parser.parse_args()

    sf_dir = Path(__file__).resolve().parent / "soundfonts"
    sf_dir.mkdir(parents=True, exist_ok=True)

    targets = [SOUNDFONTS[0]] if args.lite else SOUNDFONTS
    print("PureTone Studio · Open-Source Studio SoundFont Downloader")
    print("=" * 60)
    for item in targets:
        dest = sf_dir / item["filename"]
        if dest.exists() and dest.stat().st_size > 10_000_000:
            print(f"  [SKIP] {item['filename']} already installed ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
            continue
        print(f"Downloading {item['filename']} ({item['size_hint']}) — {item['license']}")
        try:
            download_file(item["url"], dest)
        except Exception as exc:
            print(f"\n  [ERROR] Failed to download {item['filename']}: {exc}", file=sys.stderr)
            return 1

    print("\nAll studio SoundFonts are ready! Launch `python main.py` to start composing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
