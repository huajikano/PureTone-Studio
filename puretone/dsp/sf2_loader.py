"""Studio-Grade Pure-Python SoundFont 2 (.sf2) Parser & Multi-Sample Acoustic Engine.

Supports:
- Full SF2 v2.x preset & instrument global/local zone inheritance
- Complete DAHDSR volume envelopes (Delay, Attack, Hold, Decay, Sustain, Release)
- Key-scaled decay, initialAttenuation (cB), velocity-modulated resonant lowpass filter
- Continuous & release-exit sample looping + stereo linked sample pairs
- Expressive pitch portamento (slide_from) directly on real studio samples
- Automatic studio binding of built-in instruments to bundled open-source SF2 libraries
  (MuseScore_General.sf2 / GeneralUser_GS.sf2) with custom Felt-Piano & Erhu acoustic shaping
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import butter, sosfilt


@dataclass
class SF2SampleHeader:
    name: str
    start: int
    end: int
    start_loop: int
    end_loop: int
    sample_rate: int
    original_pitch: int
    pitch_correction: int
    sample_link: int
    sample_type: int


@dataclass
class SF2Zone:
    key_lo: int = 0
    key_hi: int = 127
    vel_lo: int = 0
    vel_hi: int = 127
    sample_id: Optional[int] = None
    inst_id: Optional[int] = None
    sample_mode: int = 0            # 0=one-shot, 1=loop forever, 3=loop until release
    overriding_root: Optional[int] = None
    coarse_tune: int = 0
    fine_tune: int = 0
    pan: float = 0.0                # -1.0 .. +1.0
    attenuation_cb: float = 0.0     # centibels (0 = 0 dB, scaled x0.4 per FluidSynth/SF2.01)
    filter_fc_hz: float = 19900.0   # initialFilterFc in Hz
    mod_env_to_fc: int = 0          # oper 11: modEnvToFilterFc in cents
    delay_sec: float = 0.0
    attack_sec: float = 0.005
    hold_sec: float = 0.0
    decay_sec: float = 12.0         # Default very long if unspecified
    sustain_cb: float = 0.0         # 0 = full sustain, 1000 = silence (-100 dB)
    release_sec: float = 0.35
    key_to_decay: int = 0           # timecents per key relative to 60


@dataclass
class SF2Preset:
    name: str
    bank: int
    preset: int
    zones: List[SF2Zone]


def _tc_to_sec(tc: int, lo: float = 0.001, hi: float = 30.0) -> float:
    if tc <= -12000:
        return lo
    return max(lo, min(hi, 2.0 ** (tc / 1200.0)))


def _cents_to_hz(cents: int) -> float:
    return max(40.0, min(20000.0, 8.1757989156 * (2.0 ** (cents / 1200.0))))


def _lowpass_1d(sig: np.ndarray, cutoff_hz: float, sr: int) -> np.ndarray:
    nyq = sr * 0.5
    if cutoff_hz >= nyq * 0.88 or sig.shape[0] < 16:
        return sig
    fc = max(80.0, min(cutoff_hz, nyq * 0.90)) / nyq
    sos = butter(2, fc, btype="lowpass", output="sos")
    return sosfilt(sos, sig).astype(np.float32)


def _bandpass_1d(sig: np.ndarray, lo_hz: float, hi_hz: float, sr: int) -> np.ndarray:
    nyq = sr * 0.5
    if sig.shape[0] < 16:
        return sig
    lo = max(30.0, min(lo_hz, nyq * 0.85)) / nyq
    hi = max(lo + 0.01, min(hi_hz, nyq * 0.92)) / nyq
    sos = butter(2, [lo, hi], btype="bandpass", output="sos")
    return sosfilt(sos, sig).astype(np.float32)


class SF2Bank:
    """Parsed in-memory SoundFont 2 (.sf2) bank with studio DAHDSR & filter synthesis."""

    def __init__(self, filepath: str | Path) -> None:
        self.filepath = Path(filepath)
        self.samples_pcm: np.ndarray = np.zeros(0, dtype=np.float32)
        self.shdrs: List[SF2SampleHeader] = []
        self.presets: Dict[Tuple[int, int], SF2Preset] = {}
        self._load()

    def _read_chunks(self, data: bytes, start: int, end: int) -> List[Tuple[bytes, int, int]]:
        chunks = []
        pos = start
        while pos + 8 <= end:
            cid = data[pos : pos + 4]
            size = struct.unpack_from("<I", data, pos + 4)[0]
            body_start = pos + 8
            body_end = min(end, body_start + size)
            chunks.append((cid, body_start, body_end))
            pos = body_start + size + (size & 1)
        return chunks

    def _load(self) -> None:
        data = self.filepath.read_bytes()
        if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"sfbk":
            raise ValueError(f"不是有效的 SoundFont 2 (.sf2) 文件: {self.filepath.name}")

        pdta_chunks: Dict[bytes, bytes] = {}
        smpl_bytes = b""

        for cid, s, e in self._read_chunks(data, 12, len(data)):
            if cid == b"LIST" and e - s >= 4:
                ltype = data[s : s + 4]
                if ltype == b"sdta":
                    for scid, ss, se in self._read_chunks(data, s + 4, e):
                        if scid == b"smpl":
                            smpl_bytes = data[ss:se]
                elif ltype == b"pdta":
                    for pcid, ps, pe in self._read_chunks(data, s + 4, e):
                        pdta_chunks[pcid] = data[ps:pe]

        if not smpl_bytes or b"shdr" not in pdta_chunks:
            raise ValueError(f"SF2 缺少音频样本数据: {self.filepath.name}")

        self.samples_pcm = np.frombuffer(smpl_bytes, dtype="<i2").astype(np.float32) / 32768.0

        # Parse sample headers (46 bytes each)
        shdr_raw = pdta_chunks[b"shdr"]
        for i in range(0, len(shdr_raw) - 45, 46):
            name_b, st, en, sl, el, sr, op, pc, link, stype = struct.unpack_from("<20sIIIIIBbHH", shdr_raw, i)
            name = name_b.split(b"\x00", 1)[0].decode("latin1", errors="ignore").strip()
            self.shdrs.append(SF2SampleHeader(name, st, en, sl, el, max(8000, sr), op, pc, link, stype))

        # Parse instruments (inst + ibag + igen)
        inst_zones = self._parse_instruments(
            pdta_chunks.get(b"inst", b""),
            pdta_chunks.get(b"ibag", b""),
            pdta_chunks.get(b"igen", b""),
        )

        # Parse presets (phdr + pbag + pgen) with preset-level global zone support
        phdr_raw = pdta_chunks.get(b"phdr", b"")
        pbag_raw = pdta_chunks.get(b"pbag", b"")
        pgen_raw = pdta_chunks.get(b"pgen", b"")

        p_headers = []
        for i in range(0, len(phdr_raw) - 37, 38):
            name_b, preset_id, bank_id, bag_idx, _, _, _ = struct.unpack_from("<20sHHHIII", phdr_raw, i)
            name = name_b.split(b"\x00", 1)[0].decode("latin1", errors="ignore").strip()
            p_headers.append((name, bank_id, preset_id, bag_idx))

        pbags = [struct.unpack_from("<HH", pbag_raw, i)[0] for i in range(0, len(pbag_raw) - 3, 4)]
        pgens = [struct.unpack_from("<Hh", pgen_raw, i) for i in range(0, len(pgen_raw) - 3, 4)]

        for idx in range(len(p_headers) - 1):
            name, bank, preset, bag_start = p_headers[idx]
            bag_end = p_headers[idx + 1][3]
            resolved_zones: List[SF2Zone] = []
            global_pgen: Optional[Dict[int, int]] = None

            for bi, b in enumerate(range(bag_start, min(bag_end, len(pbags) - 1))):
                g0, g1 = pbags[b], pbags[b + 1]
                raw_map = dict(pgens[g0:g1])
                if bi == 0 and 41 not in raw_map:
                    global_pgen = raw_map
                    continue

                pgen_eff = dict(global_pgen) if global_pgen else {}
                pgen_eff.update(raw_map)
                inst_id = pgen_eff.get(41)
                if inst_id is None:
                    continue
                inst_id = inst_id & 0xFFFF
                if not (0 <= inst_id < len(inst_zones)):
                    continue

                pk_lo, pk_hi = 0, 127
                pv_lo, pv_hi = 0, 127
                if 43 in pgen_eff:
                    u = pgen_eff[43] & 0xFFFF
                    pk_lo, pk_hi = u & 0xFF, (u >> 8) & 0xFF
                if 44 in pgen_eff:
                    u = pgen_eff[44] & 0xFFFF
                    pv_lo, pv_hi = u & 0xFF, (u >> 8) & 0xFF

                p_coarse = pgen_eff.get(51, 0)
                p_fine = pgen_eff.get(52, 0)
                p_pan = pgen_eff.get(17, 0) / 500.0
                p_atten = max(0, pgen_eff.get(48, 0))
                p_atk_mult = 2.0 ** (pgen_eff.get(34, 0) / 1200.0) if 34 in pgen_eff else 1.0
                p_dec_mult = 2.0 ** (pgen_eff.get(36, 0) / 1200.0) if 36 in pgen_eff else 1.0
                p_rel_mult = 2.0 ** (pgen_eff.get(38, 0) / 1200.0) if 38 in pgen_eff else 1.0
                p_sus_add = pgen_eff.get(37, 0)
                p_fc_mult = 2.0 ** (pgen_eff.get(8, 0) / 1200.0) if 8 in pgen_eff else 1.0

                for iz in inst_zones[inst_id]:
                    k_lo = max(pk_lo, iz.key_lo)
                    k_hi = min(pk_hi, iz.key_hi)
                    v_lo = max(pv_lo, iz.vel_lo)
                    v_hi = min(pv_hi, iz.vel_hi)
                    if k_lo > k_hi or v_lo > v_hi or iz.sample_id is None:
                        continue
                    resolved_zones.append(
                        SF2Zone(
                            key_lo=k_lo,
                            key_hi=k_hi,
                            vel_lo=v_lo,
                            vel_hi=v_hi,
                            sample_id=iz.sample_id,
                            sample_mode=iz.sample_mode,
                            overriding_root=iz.overriding_root,
                            coarse_tune=iz.coarse_tune + p_coarse,
                            fine_tune=iz.fine_tune + p_fine,
                            pan=max(-1.0, min(1.0, iz.pan + p_pan)),
                            attenuation_cb=max(0.0, iz.attenuation_cb + p_atten),
                            filter_fc_hz=max(80.0, min(20000.0, iz.filter_fc_hz * p_fc_mult)),
                            mod_env_to_fc=iz.mod_env_to_fc + pgen_eff.get(11, 0),
                            delay_sec=iz.delay_sec,
                            attack_sec=max(0.001, min(8.0, iz.attack_sec * p_atk_mult)),
                            hold_sec=iz.hold_sec,
                            decay_sec=max(0.01, min(40.0, iz.decay_sec * p_dec_mult)),
                            sustain_cb=max(0.0, min(1000.0, iz.sustain_cb + p_sus_add)),
                            release_sec=max(0.015, min(10.0, iz.release_sec * p_rel_mult)),
                            key_to_decay=iz.key_to_decay,
                        )
                    )
            if resolved_zones:
                self.presets[(bank, preset)] = SF2Preset(
                    name=name or f"Preset {bank}:{preset}",
                    bank=bank,
                    preset=preset,
                    zones=resolved_zones,
                )

    def _parse_instruments(self, inst_raw: bytes, ibag_raw: bytes, igen_raw: bytes) -> List[List[SF2Zone]]:
        headers = []
        for i in range(0, len(inst_raw) - 21, 22):
            _, bag_idx = struct.unpack_from("<20sH", inst_raw, i)
            headers.append(bag_idx)
        bags = [struct.unpack_from("<HH", ibag_raw, i)[0] for i in range(0, len(ibag_raw) - 3, 4)]
        gens = [struct.unpack_from("<Hh", igen_raw, i) for i in range(0, len(igen_raw) - 3, 4)]

        result: List[List[SF2Zone]] = []
        for idx in range(len(headers) - 1):
            b0, b1 = headers[idx], headers[idx + 1]
            zones: List[SF2Zone] = []
            global_gen: Optional[Dict[int, int]] = None
            for bi, b in enumerate(range(b0, min(b1, len(bags) - 1))):
                g0, g1 = bags[b], bags[b + 1]
                raw_map = dict(gens[g0:g1])
                if bi == 0 and 53 not in raw_map:
                    global_gen = raw_map
                    continue
                if 53 not in raw_map:
                    continue
                eff = dict(global_gen) if global_gen else {}
                eff.update(raw_map)
                zones.append(self._map_to_inst_zone(eff))
            result.append(zones)
        return result

    def _map_to_inst_zone(self, g: Dict[int, int]) -> SF2Zone:
        z = SF2Zone()
        if 43 in g:
            u = g[43] & 0xFFFF
            z.key_lo, z.key_hi = u & 0xFF, (u >> 8) & 0xFF
        if 44 in g:
            u = g[44] & 0xFFFF
            z.vel_lo, z.vel_hi = u & 0xFF, (u >> 8) & 0xFF
        if 53 in g:
            z.sample_id = g[53] & 0xFFFF
        if 54 in g:
            z.sample_mode = g[54] & 0xFFFF
        if 58 in g and 0 <= g[58] <= 127:
            z.overriding_root = g[58]
        if 51 in g:
            z.coarse_tune = g[51]
        if 52 in g:
            z.fine_tune = g[52]
        if 17 in g:
            z.pan = max(-1.0, min(1.0, g[17] / 500.0))
        if 48 in g:
            z.attenuation_cb = max(0.0, float(g[48]))
        if 8 in g:
            z.filter_fc_hz = _cents_to_hz(g[8])
        if 11 in g:
            z.mod_env_to_fc = g[11]
        if 33 in g:
            z.delay_sec = _tc_to_sec(g[33], lo=0.0, hi=5.0)
        if 34 in g:
            z.attack_sec = _tc_to_sec(g[34], lo=0.001, hi=8.0)
        if 35 in g:
            z.hold_sec = _tc_to_sec(g[35], lo=0.0, hi=10.0)
        if 36 in g:
            z.decay_sec = _tc_to_sec(g[36], lo=0.01, hi=40.0)
        if 37 in g:
            z.sustain_cb = max(0.0, min(1000.0, float(g[37])))
        if 38 in g:
            z.release_sec = _tc_to_sec(g[38], lo=0.015, hi=10.0)
        if 40 in g:
            z.key_to_decay = g[40]
        return z

    def list_presets(self) -> List[Tuple[int, int, str]]:
        return sorted((b, p, pr.name) for (b, p), pr in self.presets.items())

    def has_preset(self, bank: int, preset: int) -> bool:
        return (bank, preset) in self.presets

    def render_note(
        self,
        bank: int,
        preset: int,
        pitch: int,
        dur_sec: float,
        velocity: int,
        sr: int = 44100,
        slide_from: Optional[int] = None,
        tone_profile: str = "natural",
    ) -> np.ndarray:
        pr = self.presets.get((bank, preset))
        if pr is None and (0, preset) in self.presets:
            pr = self.presets[(0, preset)]
        if pr is None and self.presets:
            pr = next(iter(self.presets.values()))
        if pr is None:
            return np.zeros((max(64, int(dur_sec * sr)), 2), dtype=np.float32)

        matching = [
            z for z in pr.zones
            if z.key_lo <= pitch <= z.key_hi and z.vel_lo <= velocity <= z.vel_hi
        ]
        if not matching:
            matching = [z for z in pr.zones if z.key_lo <= pitch <= z.key_hi]
        if not matching:
            matching = [min(pr.zones, key=lambda z: abs((z.key_lo + z.key_hi) * 0.5 - pitch))]

        vel_norm = max(0.06, min(1.0, velocity / 127.0))
        vel_gain = vel_norm ** 1.45  # Natural acoustic dynamic curve

        # Cap release sensibly for clean mixing
        max_rel = max((min(3.0, z.release_sec) for z in matching), default=0.45)
        if tone_profile == "felt_piano":
            max_rel = max(max_rel, 0.75)
        total_n = max(64, int((dur_sec + max_rel) * sr))
        hold_end_n = min(total_n, max(16, int(dur_sec * sr)))
        out = np.zeros((total_n, 2), dtype=np.float32)

        # Build expressive portamento frequency multiplier curve if requested
        pitch_mult: Optional[np.ndarray] = None
        if slide_from is not None and slide_from != pitch:
            slide_n = min(total_n, max(64, int(min(0.14, dur_sec * 0.28) * sr)))
            t_sl = np.linspace(0.0, 1.0, slide_n, dtype=np.float64)
            semi_off = (slide_from - pitch) * ((1.0 - t_sl) ** 1.9)
            pitch_mult = np.ones(total_n, dtype=np.float64)
            pitch_mult[:slide_n] = 2.0 ** (semi_off / 12.0)

        for z in matching[:6]:
            if z.sample_id is None or z.sample_id >= len(self.shdrs):
                continue
            sh = self.shdrs[z.sample_id]
            if sh.end <= sh.start or sh.end > len(self.samples_pcm):
                continue

            raw = self.samples_pcm[sh.start : sh.end]
            raw_len = len(raw)
            if raw_len < 4:
                continue

            root = z.overriding_root if z.overriding_root is not None else sh.original_pitch
            if root > 127:
                root = 60
            semis = (pitch - root) + z.coarse_tune + (z.fine_tune + sh.pitch_correction) / 100.0
            base_ratio = (2.0 ** (semis / 12.0)) * (sh.sample_rate / float(sr))

            loop_start = sh.start_loop - sh.start
            loop_end = sh.end_loop - sh.start
            has_loop = (z.sample_mode in (1, 3)) and (0 <= loop_start < loop_end <= raw_len)

            if pitch_mult is not None:
                idx = np.cumsum(pitch_mult * base_ratio)
                idx -= idx[0]
            else:
                idx = np.arange(total_n, dtype=np.float64) * base_ratio

            if has_loop:
                loop_len = float(loop_end - loop_start)
                if z.sample_mode == 1:
                    over = idx >= loop_end
                    idx[over] = loop_start + np.mod(idx[over] - loop_start, loop_len)
                    valid_n = total_n
                else:
                    # Mode 3: loop while held, then play out sample tail on release
                    over_hold = (idx[:hold_end_n] >= loop_end)
                    idx[:hold_end_n][over_hold] = loop_start + np.mod(
                        idx[:hold_end_n][over_hold] - loop_start, loop_len
                    )
                    if hold_end_n < total_n:
                        pos_at_rel = idx[hold_end_n - 1]
                        idx[hold_end_n:] = pos_at_rel + np.arange(1, total_n - hold_end_n + 1) * base_ratio
                    valid_mask = idx < (raw_len - 1)
                    valid_n = int(np.sum(valid_mask))
                    idx = idx[:valid_n]
            else:
                valid_mask = idx < (raw_len - 1)
                valid_n = int(np.sum(valid_mask))
                idx = idx[:valid_n]

            if valid_n < 8:
                continue

            # Linear interpolation (fast & clean)
            i0 = idx.astype(np.int64)
            frac = (idx - i0).astype(np.float32)
            i1 = np.minimum(i0 + 1, raw_len - 1)
            sig = raw[i0] * (1.0 - frac) + raw[i1] * frac

            # Full SF2 DAHDSR Volume Envelope (crucial for authentic piano/harp/koto decay!)
            env = np.zeros(valid_n, dtype=np.float32)
            del_n = min(valid_n, int(z.delay_sec * sr))
            # Soften harsh 1ms digital piano hammer click so piano blends organically with orchestral strings
            eff_atk = z.attack_sec
            if tone_profile == "felt_piano":
                eff_atk = max(eff_atk, 0.014)
            elif tone_profile == "concert_piano":
                eff_atk = max(eff_atk, 0.007)
            atk_n = max(12, int(eff_atk * sr))
            hold_n = int(z.hold_sec * sr)

            # Key-scaled decay time
            dec_sec = z.decay_sec * (2.0 ** (-(pitch - 60) * z.key_to_decay / 1200.0))
            dec_sec = max(0.02, min(40.0, dec_sec))
            sustain_lin = 10.0 ** (-z.sustain_cb / 200.0) if z.sustain_cb < 960.0 else 0.0

            active_end = min(valid_n, hold_end_n)
            p0 = del_n
            p1 = min(active_end, p0 + atk_n)
            if p1 > p0:
                env[p0:p1] = np.linspace(0.0, 1.0, p1 - p0, dtype=np.float32)
            p2 = min(active_end, p1 + hold_n)
            if p2 > p1:
                env[p1:p2] = 1.0
            if active_end > p2:
                # Exponential decay toward sustain level (-100 dB in decay_sec per SF2 spec)
                t_dec = np.arange(active_end - p2, dtype=np.float32) / float(sr)
                if sustain_lin < 0.999:
                    # -96 dB = 10^(-4.8) -> decay rate
                    decay_curve = np.exp(-t_dec * (6.9 / max(0.04, dec_sec)))
                    env[p2:active_end] = sustain_lin + (1.0 - sustain_lin) * decay_curve
                else:
                    env[p2:active_end] = 1.0

            # Release phase starting from actual envelope level at note-off
            if valid_n > active_end:
                rel_level = float(env[active_end - 1]) if active_end > 0 else 1.0
                rel_sec_eff = min(3.0, z.release_sec)
                if tone_profile == "felt_piano":
                    rel_sec_eff = max(rel_sec_eff, 0.65)
                rel_n = min(valid_n - active_end, max(24, int(rel_sec_eff * sr)))
                if rel_n > 0 and rel_level > 1e-5:
                    t_r = np.linspace(0.0, 1.0, rel_n, dtype=np.float32)
                    env[active_end : active_end + rel_n] = rel_level * ((1.0 - t_r) ** 2.4)

            # Velocity-responsive lowpass brightness + SF2 initialFilterFc + modEnvToFilterFc
            base_fc = z.filter_fc_hz
            if z.mod_env_to_fc > 0:
                base_fc = min(19900.0, base_fc * (2.0 ** (z.mod_env_to_fc / 1200.0)))
            elif base_fc < 1400.0:
                # Standard SF2 velocity-to-filter opening for warm/mellow base patches
                base_fc = min(19900.0, base_fc * (2.0 ** (1.8 + 3.4 * vel_norm)))

            vel_fc = min(base_fc, 1800.0 + 16500.0 * (vel_norm ** 1.30))
            if tone_profile == "felt_piano":
                # Intimate Sakamoto / Nils Frahm felt damper: warm velvety highs, zero harshness
                vel_fc = min(vel_fc, 1150.0 + 1850.0 * (vel_norm ** 1.25))
            elif tone_profile == "concert_piano":
                # Smooth studio grand piano: silky rounded top-end that sits naturally with strings
                vel_fc = min(vel_fc, 2200.0 + 5200.0 * (vel_norm ** 1.30))
            elif tone_profile == "erhu":
                # Sculpt real violin bow sound into expressive Chinese Erhu resonance
                sig = (
                    sig * 0.42
                    + _bandpass_1d(sig, 430.0, 680.0, sr) * 0.58
                    + _bandpass_1d(sig, 1050.0, 1580.0, sr) * 0.65
                    + _bandpass_1d(sig, 2250.0, 3200.0, sr) * 0.30
                )
                vel_fc = min(vel_fc, 3900.0 + 2400.0 * vel_norm)

            if vel_fc < sr * 0.42:
                sig = _lowpass_1d(sig, vel_fc, sr)

            # FluidSynth / SoundFont 2.01 hardware attenuation scale (0.4 dB per 10 cB)
            atten_gain = 10.0 ** (-(z.attenuation_cb * 0.4) / 200.0)
            sig = sig * env * vel_gain * atten_gain * 0.58

            # Gentle optical-style peak rounding on piano hammers so transients don't poke +12 dB above strings
            if tone_profile in ("felt_piano", "concert_piano"):
                sig = (0.14 * np.tanh(sig / 0.14)).astype(np.float32)

            # Stereo routing (SF2 sample_type: 4=Left, 2=Right, 1=Mono)
            if sh.sample_type == 4:
                out[:valid_n, 0] += sig
            elif sh.sample_type == 2:
                out[:valid_n, 1] += sig
            else:
                ang = (z.pan + 1.0) * (np.pi * 0.25)
                out[:valid_n, 0] += sig * float(np.cos(ang))
                out[:valid_n, 1] += sig * float(np.sin(ang))

        return out


# Default studio GM preset mapping for each built-in PureTone instrument
BUILTIN_TO_STUDIO_SF2: Dict[str, Tuple[int, int, str]] = {
    "concert_piano": (0, 0, "concert_piano"), # Studio Grand Piano (rounded attack & silky highs)
    "felt_piano": (0, 0, "felt_piano"),       # Studio Grand Piano -> Felt Damper Sculpting
    "solo_violin": (0, 40, "natural"),        # Solo Violin
    "solo_cello": (0, 42, "natural"),         # Solo Cello
    "strings_ensemble": (0, 48, "natural"),   # String Ensemble 1
    "guzheng": (0, 107, "natural"),           # Koto / Guzheng
    "erhu": (0, 40, "erhu"),                  # Real Bowed Strings -> Erhu Formant Sculpting + Slide
    "dizi": (0, 73, "natural"),               # Concert Flute + Slide
    "french_horn": (0, 60, "natural"),        # French Horn
    "pipe_organ": (0, 19, "natural"),         # Church Pipe Organ
    "nylon_guitar": (0, 24, "natural"),       # Acoustic Nylon Guitar
    "ethereal_pad": (0, 89, "natural"),       # Warm Atmospheric Pad
}


class SF2Registry:
    """Caches loaded SF2 banks, discovers soundfonts/, and provides auto-studio-sample binding."""

    def __init__(self, soundfonts_dir: str | Path) -> None:
        self.soundfonts_dir = Path(soundfonts_dir)
        self.soundfonts_dir.mkdir(parents=True, exist_ok=True)
        self._banks: Dict[str, SF2Bank] = {}
        self._primary_studio_bank: Optional[SF2Bank] = None
        self._primary_checked: bool = False

    def _detect_primary_bank(self) -> Optional[SF2Bank]:
        if self._primary_checked:
            return self._primary_studio_bank
        self._primary_checked = True
        # Prefer MuseScore_General.sf2 (215MB concert studio samples), then GeneralUser_GS.sf2, then any .sf2
        preferred = [
            self.soundfonts_dir / "MuseScore_General.sf2",
            self.soundfonts_dir / "GeneralUser_GS.sf2",
        ]
        candidates = [p for p in preferred if p.exists() and p.stat().st_size > 1_000_000]
        if not candidates:
            candidates = sorted(
                (p for p in self.soundfonts_dir.glob("*.sf2") if p.stat().st_size > 1_000_000),
                key=lambda p: p.stat().st_size,
                reverse=True,
            )
        for p in candidates:
            try:
                self._primary_studio_bank = self.get_bank(str(p))
                return self._primary_studio_bank
            except Exception:
                continue
        return None

    def active_studio_sf2_name(self) -> Optional[str]:
        bank = self._detect_primary_bank()
        return bank.filepath.name if bank is not None else None

    def scan(self) -> List[Tuple[str, str]]:
        """Return list of (instrument_id, display_label) for all discovered SF2 presets."""
        self._primary_checked = False
        self._detect_primary_bank()
        entries: List[Tuple[str, str]] = []
        for sf2_path in sorted(self.soundfonts_dir.glob("*.sf2")):
            try:
                bank = self.get_bank(str(sf2_path))
                for b, p, name in bank.list_presets()[:128]:
                    if b == 0:
                        inst_id = f"sf2:{sf2_path.name}::{b}:{p}"
                        entries.append((inst_id, f"[真实采样] {sf2_path.stem} · {name}"))
            except Exception:
                continue
        return entries

    def get_bank(self, filepath: str) -> SF2Bank:
        p = Path(filepath)
        if not p.is_absolute():
            p = self.soundfonts_dir / p
        key = str(p.resolve())
        if key not in self._banks:
            self._banks[key] = SF2Bank(p)
        return self._banks[key]

    def render_builtin_studio(
        self,
        instrument_id: str,
        pitch: int,
        dur_sec: float,
        velocity: int,
        sr: int = 44100,
        slide_from: Optional[int] = None,
    ) -> Optional[np.ndarray]:
        """Automatically render built-in instruments via real studio SF2 multi-samples when available."""
        mapping = BUILTIN_TO_STUDIO_SF2.get(instrument_id)
        if mapping is None:
            return None
        bank = self._detect_primary_bank()
        if bank is None:
            return None
        b, p, profile = mapping
        if not bank.has_preset(b, p):
            return None
        sig = bank.render_note(b, p, pitch, dur_sec, velocity, sr=sr, slide_from=slide_from, tone_profile=profile)
        # For Guzheng, layer a subtle touch of Orchestral Harp (46) for rich shimmering sustain
        if instrument_id == "guzheng" and bank.has_preset(0, 46):
            harp = bank.render_note(0, 46, pitch, dur_sec, max(20, int(velocity * 0.72)), sr=sr)
            n = max(sig.shape[0], harp.shape[0])
            out = np.zeros((n, 2), dtype=np.float32)
            out[: sig.shape[0]] += sig * 0.85
            out[: harp.shape[0]] += harp * 0.35
            return out
        return sig

    def render_note(
        self,
        instrument_id: str,
        pitch: int,
        dur_sec: float,
        velocity: int,
        sr: int = 44100,
        slide_from: Optional[int] = None,
    ) -> Optional[np.ndarray]:
        if not instrument_id.startswith("sf2:"):
            return None
        try:
            body = instrument_id[4:]
            fname, bp = body.rsplit("::", 1)
            b_str, p_str = bp.split(":")
            bank = self.get_bank(fname)
            return bank.render_note(
                int(b_str), int(p_str), pitch, dur_sec, velocity, sr=sr, slide_from=slide_from
            )
        except Exception:
            return None
