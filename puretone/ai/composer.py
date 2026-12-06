"""Zero-Intervention AI Style-Transfer & Optional LLM Automatic Composer.

Takes a distilled `SongDNA` and autonomously creates brand-new, copyright-safe
original instrumental songs matching the reference song's:
- Tempo, meter, 16-step rhythmic groove & swing
- Key, scale & learned Markov harmonic transition grammar
- Detected instrument ensemble & acoustic hall space
- Section-by-section emotion, brightness & energy arc
- Optional external OpenAI-compatible / DeepSeek / Ollama LLM creative director
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from ..dsp.effects import LoudnessReport
from ..dsp.engine import AudioEngine
from ..dsp.instruments import BUILTIN_INSTRUMENTS
from ..midi_io import export_midi
from ..models import MasterSettings, Note, Project, SectionMarker, Track, TrackEQ
from ..theory import (
    NOTE_NAMES_SHARP,
    compose_from_storyboard,
    get_chord_palette,
)
from .distiller import SongDNA


@dataclass
class LLMConfig:
    """Optional external LLM endpoint (OpenAI / DeepSeek / Qwen / Local Ollama)."""

    enabled: bool = False
    api_base: str = "https://api.deepseek.com/v1"
    api_key: str = ""
    model: str = "deepseek-chat"


@dataclass
class AutoProducedTrack:
    title: str
    project: Project
    wav_path: Path
    mid_path: Path
    proj_path: Path
    report: LoudnessReport
    ai_backend: str  # "内置离线蒸馏AI" or "LLM + 录音棚真采样引擎"


def _sample_markov_chords(
    dna: SongDNA,
    n_bars: int,
    creativity: float,
    rng: random.Random,
    seed_chord: Optional[str] = None,
) -> List[str]:
    """Generate a brand-new chord progression obeying the reference song's learned Markov harmonic grammar."""
    palette_syms = [sym for sym, _, _ in get_chord_palette(dna.root_note, dna.scale_name)]
    trans = dna.chord_transitions
    all_known = list(trans.keys()) or dna.detected_chords or palette_syms
    if not all_known:
        all_known = [NOTE_NAMES_SHARP[dna.root_note]]

    # Build a catchy 4-bar original harmonic cell, then tile/evolve across section
    cell_len = 4 if n_bars >= 4 else n_bars
    cur = seed_chord if (seed_chord and seed_chord in all_known) else rng.choice(all_known[: min(4, len(all_known))])
    cell = [cur]
    for _ in range(cell_len - 1):
        nxts = trans.get(cur, [])
        # Filter out static repeats where possible
        varied = [c for c in nxts if c != cur]
        if varied and rng.random() > creativity * 0.45:
            cur = rng.choice(varied)
        elif palette_syms:
            cands = [c for c in palette_syms if c != cur]
            cur = rng.choice(cands or palette_syms)
        else:
            cur = rng.choice(all_known)
        cell.append(cur)

    return [cell[i % len(cell)] for i in range(n_bars)]


def _apply_distilled_groove(notes: List[Note], dna: SongDNA, bpb: float, strength: float = 0.7) -> None:
    """Imprint the reference song's 16-step bar groove accents and subtle swing onto generated notes."""
    if not dna.groove_16 or len(dna.groove_16) != 16:
        return
    swing_shift = max(0.0, (dna.swing_ratio - 0.50) * 0.28) * strength
    for n in notes:
        beat_in_bar = n.start % bpb
        step = min(15, int((beat_in_bar / max(1.0, bpb)) * 16))
        accent = dna.groove_16[step]  # 0..1
        # Sculpt velocity gently toward reference song's rhythmic bounce
        vel_scale = 1.0 + strength * (accent - 0.55) * 0.34
        n.velocity = max(24, min(120, int(round(n.velocity * vel_scale))))
        # Subtle off-beat swing micro-timing
        if abs((beat_in_bar % 1.0) - 0.5) < 0.06 and swing_shift > 0.004:
            n.start = round(n.start + swing_shift, 4)


def _query_optional_llm(
    dna: SongDNA,
    creativity: float,
    llm_cfg: LLMConfig,
    variant_index: int,
) -> Optional[Dict]:
    """Optional external LLM creative director: asks LLM to design a fresh original storyboard + chords from SongDNA."""
    if not llm_cfg.enabled:
        return None
    base = llm_cfg.api_base.strip().rstrip("/")
    if not base:
        return None
    is_local_ollama = ("localhost" in base) or ("127.0.0.1" in base)
    if not llm_cfg.api_key.strip() and not is_local_ollama:
        return None

    try:
        import requests

        system_prompt = (
            "You are a Grammy-level instrumental film & neoclassical composer. "
            "Given the distilled musical DNA of a reference song, compose a BRAND-NEW, 100% original "
            "(non-infringing) instrumental arrangement blueprint in strict JSON ONLY (no markdown fences). "
            "Schema: {\"title\": \"中文诗意曲名\", \"bpm_offset\": -4..4, \"sections\": ["
            "{\"name\": \"Intro · ...\", \"bars\": 4|8, \"energy\": 0.2..0.96, \"brightness\": 0.2..0.9, "
            "\"density\": 0.2..0.9, \"emotion\": \"中文情绪\", \"imagery\": \"中文画面与旋律意象\", "
            "\"chords\": [\"Fmaj7\", \"Fm6\", ...] (length == bars)}]}"
        )
        user_prompt = (
            f"Reference SongDNA:\n{dna.to_compact_prompt_json()}\n\n"
            f"Creativity level: {creativity:.2f} (variant #{variant_index}). "
            f"Keep the soul, mood, groove, and harmonic taste of the reference song, "
            f"but write a completely fresh original chord sequence and poetic Chinese title & imagery!"
        )
        headers = {"Content-Type": "application/json"}
        if llm_cfg.api_key.strip():
            headers["Authorization"] = f"Bearer {llm_cfg.api_key.strip()}"

        resp = requests.post(
            f"{base}/chat/completions",
            headers=headers,
            json={
                "model": llm_cfg.model.strip() or "deepseek-chat",
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": max(0.3, min(1.1, 0.55 + creativity * 0.45)),
            },
            timeout=25,
        )
        if resp.status_code != 200:
            return None
        content = resp.json()["choices"][0]["message"]["content"].strip()
        # Extract JSON block safely
        m = re.search(r"\{.*\}", content, flags=re.S)
        if not m:
            return None
        parsed = json.loads(m.group(0))
        if isinstance(parsed, dict) and isinstance(parsed.get("sections"), list) and parsed["sections"]:
            return parsed
    except Exception:
        return None
    return None


def compose_project_from_dna(
    dna: SongDNA,
    creativity: float = 0.45,
    variant_index: int = 1,
    seed: Optional[int] = None,
    llm_cfg: Optional[LLMConfig] = None,
) -> Tuple[Project, str]:
    """Autonomously generate a complete original multi-track Project directly from distilled SongDNA."""
    rng = random.Random(seed if seed is not None else random.randint(1, 999999))
    ai_backend = "内置离线蒸馏AI"

    # Try optional external LLM creative director if configured
    llm_plan = _query_optional_llm(dna, creativity, llm_cfg, variant_index) if llm_cfg else None
    if llm_plan is not None:
        ai_backend = f"外部大模型 ({llm_cfg.model}) + 录音棚引擎"

    # Slightly vary BPM within natural range based on creativity
    bpm_delta = float(llm_plan.get("bpm_offset", 0.0)) if llm_plan else rng.uniform(-3.0, 3.0) * creativity
    bpm = round(max(50.0, min(150.0, dna.bpm + bpm_delta)), 1)

    # Slight key shift at high creativity (or keep exact key at low creativity)
    root = dna.root_note
    if creativity >= 0.70 and llm_plan is None and rng.random() < 0.5:
        root = (dna.root_note + rng.choice([-2, 2, 5, 7])) % 12

    # Build calibrated concert-hall ensemble tracks matching distilled instruments
    def inst_name(iid: str) -> str:
        return BUILTIN_INSTRUMENTS.get(iid, (iid, ""))[0].split("(")[0].strip()

    tracks: List[Track] = []
    role_specs = [
        ("melody", "主奏", "#58A6FF", -2.0, -0.04, 0.44, 0.08),
        ("chords", "伴奏织体", "#A371F7", -4.5, 0.08, 0.48, 0.06),
        ("counter", "复调对话", "#3FB950", -3.4, 0.25, 0.48, 0.08),
        ("bass", "低音支撑", "#F0883E", -4.5, -0.22, 0.42, 0.00),
        ("pad", "空间铺底", "#79C0FF", -5.8, 0.00, 0.56, 0.05),
        ("percussion", "节奏打击", "#FF7B72", -7.8, 0.00, 0.48, 0.04),
    ]
    for role, zh_prefix, col, base_vol, pan, rev_s, dly_s in role_specs:
        iid = dna.instruments.get(role)
        if not iid:
            continue
        is_piano = iid in ("felt_piano", "concert_piano")
        vol = base_vol if is_piano or role != "melody" else 0.2
        eff_role = "arp" if (role == "chords" and iid == "guzheng") else role
        tracks.append(
            Track(
                name=f"{zh_prefix} · {inst_name(iid)}",
                instrument=iid,
                role=eff_role,
                color=col,
                volume_db=vol,
                pan=pan,
                reverb_send=rev_s,
                delay_send=dly_s,
                sustain_pedal=(is_piano or iid == "guzheng"),
                eq=TrackEQ(
                    low_gain_db=-1.0 if role == "melody" else (1.0 if role == "bass" else 0.0),
                    mid_gain_db=-1.5 if role in ("chords", "pad") else 0.0,
                    high_gain_db=-1.2 if role == "chords" else 0.5,
                ),
            )
        )

    # Build sections from LLM plan or distilled SongDNA sections + Markov original chords
    sections: List[SectionMarker] = []
    cur_bar = 0
    if llm_plan is not None:
        for s in llm_plan["sections"][:8]:
            bars = max(4, min(12, int(s.get("bars", 8))))
            raw_c = s.get("chords") or []
            if not raw_c:
                raw_c = _sample_markov_chords(dna, bars, creativity, rng)
            while len(raw_c) < bars:
                raw_c.append(raw_c[-1])
            sections.append(
                SectionMarker(
                    name=str(s.get("name", f"段落 {len(sections) + 1}")),
                    start_bar=cur_bar,
                    bars=bars,
                    chords=[str(c) for c in raw_c[:bars]],
                    energy=max(0.2, min(0.98, float(s.get("energy", 0.6)))),
                    brightness=max(0.15, min(0.95, float(s.get("brightness", 0.55)))),
                    density=max(0.15, min(0.95, float(s.get("density", 0.55)))),
                    emotion=str(s.get("emotion", "温柔怀旧")),
                    imagery=str(s.get("imagery", "")),
                )
            )
            cur_bar += bars
    else:
        for ds in dna.sections:
            # Blend faithful DNA chords (low creativity) vs Markov original chords (medium/high creativity)
            if creativity < 0.25 and ds.chords:
                seg_chords = list(ds.chords)
            else:
                seed_c = ds.chords[0] if ds.chords else None
                seg_chords = _sample_markov_chords(dna, ds.bars, creativity, rng, seed_chord=seed_c)
            sections.append(
                SectionMarker(
                    name=ds.name,
                    start_bar=cur_bar,
                    bars=ds.bars,
                    chords=seg_chords,
                    energy=max(0.20, min(0.98, ds.energy + rng.uniform(-0.06, 0.06) * creativity)),
                    brightness=max(0.15, min(0.95, ds.brightness + rng.uniform(-0.08, 0.08) * creativity)),
                    density=max(0.15, min(0.95, ds.density + rng.uniform(-0.08, 0.08) * creativity)),
                    emotion=ds.emotion,
                    imagery=ds.imagery,
                )
            )
            cur_bar += ds.bars

    # Auto poetic title
    poetic_suffixes = ["回响", "微光", "夜色", "流年", "潮汐", "彼岸", "星尘", "初雪"]
    default_title = f"{dna.source_name[:12]}·AI灵感{poetic_suffixes[(variant_index - 1) % len(poetic_suffixes)]}_{variant_index}"
    title = str(llm_plan.get("title", "")).strip() if llm_plan else ""
    if not title:
        title = default_title

    master = MasterSettings(
        reverb_room_size=dna.reverb_room_size,
        reverb_damping=0.44,
        reverb_wet=dna.reverb_wet,
        delay_beats=0.75,
        delay_feedback=0.25,
        stereo_width=dna.stereo_width,
        comp_amount=0.28,
        analog_warmth=dna.analog_warmth,
        rubato_amount=dna.rubato_amount,
        target_lufs=dna.target_lufs,
        true_peak_ceiling_db=-1.0,
        enable_mastering=True,
    )

    proj = Project(
        title=title,
        composer="AI 全自动蒸馏原创",
        style="guofeng" if dna.scale_name in ("pentatonic_major", "pentatonic_minor") else "free_custom",
        bpm=bpm,
        time_sig_num=dna.time_sig_num,
        time_sig_den=dna.time_sig_den,
        root_note=root,
        scale_name=dna.scale_name,
        tracks=tracks,
        sections=sections,
        master=master,
    )

    # Compose all tracks strictly honoring the distilled/LLM chords & emotional arc (update_chords_from_mood=False!)
    compose_from_storyboard(proj, update_chords_from_mood=False, seed=rng.randint(1, 999999))

    # Imprint reference song's rhythmic 16-step groove & swing across melodic/harmonic tracks!
    bpb = proj.beats_per_bar
    for tr in proj.tracks:
        _apply_distilled_groove(tr.notes, dna, bpb, strength=max(0.25, 0.85 - creativity * 0.45))

    return proj, ai_backend


def _safe_name(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", name).strip()
    return cleaned or "AI_Original"


def auto_produce_from_dna(
    engine: AudioEngine,
    dna: SongDNA,
    exports_dir: Path,
    projects_dir: Path,
    count: int = 1,
    creativity: float = 0.45,
    llm_cfg: Optional[LLMConfig] = None,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> List[AutoProducedTrack]:
    """Zero-intervention pipeline: DNA -> AI Composition -> 205MB Studio SF2 Render -> -14 LUFS Master WAV + MIDI."""
    out_dir = exports_dir / "AI_Auto"
    out_dir.mkdir(parents=True, exist_ok=True)
    projects_dir.mkdir(parents=True, exist_ok=True)

    results: List[AutoProducedTrack] = []
    n_total = max(1, min(5, int(count)))

    for i in range(n_total):
        base_pct = int((i / n_total) * 100)
        span_pct = 100.0 / n_total
        if progress_cb:
            progress_cb(base_pct + 2, f"🤖 第 {i + 1}/{n_total} 首：AI 正在基于歌曲 DNA 自主作曲与编配...")

        proj, backend = compose_project_from_dna(
            dna, creativity=creativity, variant_index=i + 1, llm_cfg=llm_cfg
        )

        def _sub_cb(p: int, msg: str, _b=base_pct, _s=span_pct, _idx=i + 1):
            if progress_cb:
                overall = min(99, int(_b + (p / 100.0) * _s))
                progress_cb(overall, f"🎻 第 {_idx}/{n_total} 首：{msg}")

        audio, report, _ = engine.render_project(proj, sr=44100, progress_cb=_sub_cb)

        safe = _safe_name(proj.title)
        wav_path = out_dir / f"{safe}_Master_24bit.wav"
        mid_path = out_dir / f"{safe}.mid"
        proj_path = projects_dir / f"{safe}.ptproj"

        engine.write_wav(wav_path, audio, sr=44100, bit_depth=24)
        export_midi(proj, mid_path)
        proj.save(proj_path)

        results.append(
            AutoProducedTrack(
                title=proj.title,
                project=proj,
                wav_path=wav_path,
                mid_path=mid_path,
                proj_path=proj_path,
                report=report,
                ai_backend=backend,
            )
        )

    if progress_cb:
        progress_cb(100, f"✅ 已全自动生成 {len(results)} 首可发行 24-bit 无损母带！")
    return results
