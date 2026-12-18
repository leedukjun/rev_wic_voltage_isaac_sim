"""5G NR (URLLC / eMBB) and 4G LTE channel simulator with 22 kV EMI interference.

Realistic characteristics:
- Asymmetric one-way latency (shifted-Gamma / log-normal) + HARQ retransmissions.
- Burst packet loss (Gilbert-Elliott 2-state Markov chain: GOOD / FADE).
- SNR degradation (dB) due to corona EMI impulse noise from 22 kV electric field E_max (kV/m).
- Bandwidth cap (serialization delay for telemetry + RGB-D frames).
- Command-loss watchdog (hold-position) when packet loss exceeds safety threshold.
- Supports loading calibrated lookup table (SNR -> BLER) from NVIDIA Sionna (`data/sionna_5g_lut.npz`).
"""

from __future__ import annotations

import math
import os
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Any, Deque, Dict, Optional, Tuple

import numpy as np


class NetworkProfileName(str, Enum):
    IDEAL = "ideal"
    NR_5G_URLLC = "5g_urllc"
    NR_5G_EMBB_RURAL = "5g_embb_rural"
    LTE_4G = "4g_lte"


@dataclass(frozen=True)
class NetworkProfile:
    name: NetworkProfileName
    carrier_ghz: float
    ul_base_delay_ms: float      # robot -> operator (telemetry/video)
    ul_jitter_ms: float
    dl_base_delay_ms: float      # operator -> robot (control command)
    dl_jitter_ms: float
    bandwidth_ul_mbps: float
    bandwidth_dl_mbps: float
    base_snr_db: float
    snr_threshold_db: float      # BLER = 10^-2 threshold for selected MCS
    emi_sensitivity_db: float    # SNR degradation (dB) in high electric field
    harq_rtt_ms: float
    max_harq_retries: int
    p_good_to_fade: float        # probability of entering fade state per packet
    p_fade_to_good: float        # probability of recovering per packet
    fade_depth_db: float
    watchdog_timeout_ms: float


PROFILES: Dict[NetworkProfileName, NetworkProfile] = {
    NetworkProfileName.IDEAL: NetworkProfile(
        name=NetworkProfileName.IDEAL,
        carrier_ghz=3.5,
        ul_base_delay_ms=0.0,
        ul_jitter_ms=0.0,
        dl_base_delay_ms=0.0,
        dl_jitter_ms=0.0,
        bandwidth_ul_mbps=1000.0,
        bandwidth_dl_mbps=1000.0,
        base_snr_db=40.0,
        snr_threshold_db=2.0,
        emi_sensitivity_db=0.0,
        harq_rtt_ms=0.0,
        max_harq_retries=0,
        p_good_to_fade=0.0,
        p_fade_to_good=1.0,
        fade_depth_db=0.0,
        watchdog_timeout_ms=1000.0,
    ),
    # 5G NR Private Industrial Slice (n78 3.5 GHz, SCS = 30 kHz, mini-slot URLLC)
    NetworkProfileName.NR_5G_URLLC: NetworkProfile(
        name=NetworkProfileName.NR_5G_URLLC,
        carrier_ghz=3.5,
        ul_base_delay_ms=4.5,
        ul_jitter_ms=1.1,
        dl_base_delay_ms=3.5,
        dl_jitter_ms=0.9,
        bandwidth_ul_mbps=120.0,
        bandwidth_dl_mbps=100.0,
        base_snr_db=22.0,
        snr_threshold_db=6.0,
        emi_sensitivity_db=2.0,
        harq_rtt_ms=2.0,
        max_harq_retries=3,
        p_good_to_fade=0.004,
        p_fade_to_good=0.45,
        fade_depth_db=10.0,
        watchdog_timeout_ms=150.0,
    ),
    # 5G NR Public eMBB suburban/near substation (higher EMI & fading)
    NetworkProfileName.NR_5G_EMBB_RURAL: NetworkProfile(
        name=NetworkProfileName.NR_5G_EMBB_RURAL,
        carrier_ghz=3.5,
        ul_base_delay_ms=16.0,
        ul_jitter_ms=4.5,
        dl_base_delay_ms=12.0,
        dl_jitter_ms=3.5,
        bandwidth_ul_mbps=60.0,
        bandwidth_dl_mbps=150.0,
        base_snr_db=16.5,
        snr_threshold_db=8.5,
        emi_sensitivity_db=3.8,
        harq_rtt_ms=8.0,
        max_harq_retries=3,
        p_good_to_fade=0.025,
        p_fade_to_good=0.30,
        fade_depth_db=12.0,
        watchdog_timeout_ms=200.0,
    ),
    # 4G LTE (Band 3 1.8 GHz) for baseline comparison
    NetworkProfileName.LTE_4G: NetworkProfile(
        name=NetworkProfileName.LTE_4G,
        carrier_ghz=1.8,
        ul_base_delay_ms=52.0,
        ul_jitter_ms=16.0,
        dl_base_delay_ms=42.0,
        dl_jitter_ms=14.0,
        bandwidth_ul_mbps=18.0,
        bandwidth_dl_mbps=45.0,
        base_snr_db=14.0,
        snr_threshold_db=9.0,
        emi_sensitivity_db=5.5,
        harq_rtt_ms=16.0,
        max_harq_retries=2,
        p_good_to_fade=0.06,
        p_fade_to_good=0.22,
        fade_depth_db=13.0,
        watchdog_timeout_ms=280.0,
    ),
}


def get_profile(name: str | NetworkProfileName) -> NetworkProfile:
    if isinstance(name, NetworkProfileName):
        return PROFILES[name]
    return PROFILES[NetworkProfileName(name.lower())]


@dataclass
class LinkMetrics:
    rtt_ms: float = 0.0
    video_delay_ms: float = 0.0
    video_age_ms: float = 0.0
    effective_loop_delay_ms: float = 0.0  # end-to-end feedback (video/telemetry) + command delay
    snr_eff_db: float = 40.0
    bler: float = 0.0
    ul_sent: int = 0
    ul_dropped: int = 0
    video_sent: int = 0
    video_dropped: int = 0
    dl_sent: int = 0
    dl_dropped: int = 0
    dl_age_ms: float = 0.0
    watchdog_active: bool = False         # True when EITHER command DL OR video UL watchdog trips
    dl_watchdog_active: bool = False
    video_watchdog_active: bool = False
    in_fade: bool = False
    blackout_active: bool = False

    @property
    def loss_rate(self) -> float:
        tot = self.ul_sent + self.video_sent + self.dl_sent
        return (self.ul_dropped + self.video_dropped + self.dl_dropped) / tot if tot > 0 else 0.0


class _SionnaBLERTable:
    def __init__(self, path: Optional[str] = None) -> None:
        self.snr_grid = None
        self.bler_grid = None
        if path and os.path.isfile(path):
            d = np.load(path)
            self.snr_grid = d["snr_db"].astype(np.float64)
            self.bler_grid = d["bler"].astype(np.float64)

    def lookup(self, snr_db: float, threshold_db: float) -> float:
        if self.snr_grid is not None and self.bler_grid is not None:
            return float(np.clip(np.interp(snr_db, self.snr_grid, self.bler_grid), 1e-7, 1.0))
        # Sigmoid approximation of 5G NR LDPC / LTE Turbo waterfall curve
        return float(np.clip(1.0 / (1.0 + math.exp(1.15 * (snr_db - threshold_db))), 1e-7, 0.99))


class _OneWayLink:
    def __init__(
        self,
        base_delay_ms: float,
        jitter_ms: float,
        bandwidth_mbps: float,
        profile: NetworkProfile,
        lut: _SionnaBLERTable,
        rng: np.random.Generator,
    ) -> None:
        self.base_delay_ms = base_delay_ms
        self.jitter_ms = jitter_ms
        self.bandwidth_mbps = max(bandwidth_mbps, 0.1)
        self.profile = profile
        self.lut = lut
        self.rng = rng
        self.in_fade = False
        self.blackout = False
        self.next_tx_free_s: float = 0.0
        self.max_queue_delay_s: float = 0.25  # real-time RTP/WebRTC drop-tail buffer
        self.queue: list[Tuple[float, float, Any]] = []  # (arrive_s, sent_s, payload)
        self.last_payload: Any = None
        self.last_sent_s: float = -1e9
        self.sent = 0
        self.dropped = 0
        self.last_delay_ms = base_delay_ms
        # Separate video delivery stream sharing the exact same physical radio FIFO & fade state
        self.video_queue: list[Tuple[float, float, Any]] = []
        self.last_video: Any = None
        self.last_video_sent_s: float = -1e9
        self.video_sent = 0
        self.video_dropped = 0
        self.last_video_delay_ms = base_delay_ms

    def reset(self) -> None:
        self.in_fade = False
        self.blackout = False
        self.next_tx_free_s = 0.0
        self.queue.clear()
        self.last_payload = None
        self.last_sent_s = -1e9
        self.sent = 0
        self.dropped = 0
        self.last_delay_ms = self.base_delay_ms
        self.video_queue.clear()
        self.last_video = None
        self.last_video_sent_s = -1e9
        self.video_sent = 0
        self.video_dropped = 0
        self.last_video_delay_ms = self.base_delay_ms

    def _transmit(
        self,
        now_s: float,
        payload: Any,
        payload_bytes: int,
        e_max_kv_m: float,
        is_video: bool = False,
        extra_codec_ms: float = 0.0,
    ) -> Tuple[float, float]:
        if is_video:
            self.video_sent += 1
        else:
            self.sent += 1
        p = self.profile
        if self.blackout:
            if is_video:
                self.video_dropped += 1
            else:
                self.dropped += 1
            return -20.0, 1.0
        if p.name == NetworkProfileName.IDEAL:
            if is_video:
                self.last_video = payload
                self.last_video_sent_s = now_s
                self.last_video_delay_ms = 0.0
            else:
                self.last_payload = payload
                self.last_sent_s = now_s
                self.last_delay_ms = 0.0
            return p.base_snr_db, 0.0

        # Gilbert-Elliott fade transition (advance only on primary state packet cadence to avoid double-stepping)
        if not is_video:
            if self.in_fade:
                if self.rng.random() < p.p_fade_to_good:
                    self.in_fade = False
            else:
                if self.rng.random() < p.p_good_to_fade:
                    self.in_fade = True

        # EMI impulse noise proportional to log of electric field near 22 kV line
        emi_penalty = p.emi_sensitivity_db * math.log10(1.0 + max(e_max_kv_m, 0.0) / 20.0)
        fade_penalty = p.fade_depth_db if self.in_fade else 0.0
        snr_eff = p.base_snr_db - emi_penalty - fade_penalty + float(self.rng.normal(0.0, 1.0))
        bler = self.lut.lookup(snr_eff, p.snr_threshold_db)

        # Shared FIFO transmitter serialization queue (MCS drops to ~0.55x throughput during fade)
        eff_bw_mbps = self.bandwidth_mbps * (0.55 if self.in_fade else 1.0)
        ser_s = (payload_bytes * 8.0) / (eff_bw_mbps * 1e6)
        q_wait_s = max(0.0, self.next_tx_free_s - now_s)
        if q_wait_s + ser_s > self.max_queue_delay_s:
            if is_video:
                self.video_dropped += 1
            else:
                self.dropped += 1
            return snr_eff, bler
        self.next_tx_free_s = max(now_s, self.next_tx_free_s) + ser_s

        # HARQ chasing/IR model (~2.5 dB effective SNR gain per retry)
        retries = 0
        delivered = False
        for r in range(p.max_harq_retries + 1):
            b_r = self.lut.lookup(snr_eff + 2.5 * r, p.snr_threshold_db)
            if self.rng.random() >= b_r:
                delivered = True
                retries = r
                break
        if not delivered:
            if is_video:
                self.video_dropped += 1
            else:
                self.dropped += 1
            return snr_eff, bler

        # Shifted-Gamma jitter + FIFO queuing/serialization + HARQ + codec delay
        if self.jitter_ms > 0.0:
            shape = 4.0
            scale = self.jitter_ms / math.sqrt(shape)
            jitter = float(self.rng.gamma(shape, scale)) - shape * scale * 0.5
        else:
            jitter = 0.0
        tx_ms = (q_wait_s + ser_s) * 1e3
        delay_ms = max(0.5, self.base_delay_ms + jitter + retries * p.harq_rtt_ms + tx_ms + extra_codec_ms)
        arrive_s = now_s + delay_ms * 1e-3
        if is_video:
            self.last_video_delay_ms = delay_ms
            self.video_queue.append((arrive_s, now_s, payload))
        else:
            self.last_delay_ms = delay_ms
            self.queue.append((arrive_s, now_s, payload))
        return snr_eff, bler

    def send(self, now_s: float, payload: Any, payload_bytes: int, e_max_kv_m: float) -> Tuple[float, float]:
        return self._transmit(now_s, payload, payload_bytes, e_max_kv_m, is_video=False)

    def send_video(
        self, now_s: float, payload: Any, payload_bytes: int, e_max_kv_m: float, codec_delay_ms: float = 25.0
    ) -> Tuple[float, float]:
        return self._transmit(now_s, payload, payload_bytes, e_max_kv_m, is_video=True, extra_codec_ms=codec_delay_ms)

    def receive(self, now_s: float) -> Tuple[Any, float]:
        """Return the latest arrived state packet (discard older out-of-order packets)."""
        remaining = []
        for item in self.queue:
            arrive_s, sent_s, payload = item
            if arrive_s <= now_s:
                if sent_s >= self.last_sent_s:
                    self.last_sent_s = sent_s
                    self.last_payload = payload
            else:
                remaining.append(item)
        self.queue = remaining
        age_ms = max(0.0, (now_s - self.last_sent_s) * 1e3) if self.last_payload is not None else 0.0
        return self.last_payload, age_ms

    def receive_video(self, now_s: float) -> Tuple[Any, float]:
        """Return the latest decoded video frame and its capture-to-now age (ms)."""
        remaining = []
        for item in self.video_queue:
            arrive_s, sent_s, payload = item
            if arrive_s <= now_s:
                if sent_s >= self.last_video_sent_s:
                    self.last_video_sent_s = sent_s
                    self.last_video = payload
            else:
                remaining.append(item)
        self.video_queue = remaining
        age_ms = max(0.0, (now_s - self.last_video_sent_s) * 1e3) if self.last_video is not None else 0.0
        return self.last_video, age_ms


class BidirectionalLink:
    """Bidirectional communication link (Uplink: Robot->Operator, Downlink: Operator->Robot)."""

    def __init__(
        self,
        profile: str | NetworkProfileName = NetworkProfileName.NR_5G_URLLC,
        seed: int = 42,
        sionna_lut_path: Optional[str] = None,
        video_watchdog_timeout_ms: float = 450.0,
    ) -> None:
        self.profile = get_profile(profile)
        self.video_watchdog_timeout_ms = float(video_watchdog_timeout_ms)
        self.rng = np.random.default_rng(seed)
        self.lut = _SionnaBLERTable(sionna_lut_path)
        self.ul = _OneWayLink(
            self.profile.ul_base_delay_ms,
            self.profile.ul_jitter_ms,
            self.profile.bandwidth_ul_mbps,
            self.profile,
            self.lut,
            self.rng,
        )
        self.dl = _OneWayLink(
            self.profile.dl_base_delay_ms,
            self.profile.dl_jitter_ms,
            self.profile.bandwidth_dl_mbps,
            self.profile,
            self.lut,
            self.rng,
        )
        self.metrics = LinkMetrics(snr_eff_db=self.profile.base_snr_db)
        self._rtt_hist: Deque[float] = deque(maxlen=25)
        self._vid_hist: Deque[float] = deque(maxlen=25)
        self._blackout = False

    def set_blackout(self, active: bool) -> None:
        """Simulate complete RF link loss on both UL and DL (for fail-safe hold stress tests)."""
        self._blackout = bool(active)
        self.ul.blackout = self._blackout
        self.dl.blackout = self._blackout

    def reset(self) -> None:
        self.ul.reset()
        self.dl.reset()
        self._rtt_hist.clear()
        self._vid_hist.clear()
        self._blackout = False
        self.metrics = LinkMetrics(snr_eff_db=self.profile.base_snr_db)

    def send_telemetry(self, now_s: float, telemetry: Any, e_max_kv_m: float, payload_bytes: int = 256) -> None:
        snr, bler = self.ul.send(now_s, telemetry, payload_bytes, e_max_kv_m)
        self.metrics.snr_eff_db = snr
        self.metrics.bler = bler

    def recv_telemetry(self, now_s: float) -> Any:
        payload, _ = self.ul.receive(now_s)
        return payload

    def send_video_frame(
        self,
        now_s: float,
        frame_payload: Any,
        e_max_kv_m: float,
        is_keyframe: bool = False,
        p_frame_bytes: int = 40_000,
        i_frame_bytes: int = 120_000,
        codec_delay_ms: float = 25.0,
    ) -> None:
        """Transmit a 30 fps H.265 dual-view teleop video frame (~12 Mbps avg) over the shared UL FIFO."""
        nbytes = i_frame_bytes if is_keyframe else p_frame_bytes
        self.ul.send_video(now_s, frame_payload, nbytes, e_max_kv_m, codec_delay_ms=codec_delay_ms)

    def recv_video_frame(self, now_s: float) -> Tuple[Any, float]:
        """Return (latest_decoded_frame, capture_to_now_age_ms)."""
        frame, age_ms = self.ul.receive_video(now_s)
        if frame is not None:
            self._vid_hist.append(age_ms)
        return frame, age_ms

    def send_command(self, now_s: float, cmd: Any, e_max_kv_m: float, payload_bytes: int = 128) -> None:
        self.dl.send(now_s, cmd, payload_bytes, e_max_kv_m)

    def recv_command(self, now_s: float) -> Tuple[Any, bool]:
        """Return (latest_command, watchdog_active)."""
        payload, age_ms = self.dl.receive(now_s)
        _, vid_age_ms = self.ul.receive_video(now_s)
        dl_wd = payload is not None and age_ms > self.profile.watchdog_timeout_ms
        vid_wd = (
            self.profile.name != NetworkProfileName.IDEAL
            and self.ul.video_sent > 0
            and (
                (self.ul.last_video is not None and vid_age_ms > self.video_watchdog_timeout_ms)
                or (self.ul.last_video is None and now_s * 1e3 > self.video_watchdog_timeout_ms)
            )
        )
        watchdog = dl_wd or vid_wd or self._blackout
        rtt = self.ul.last_delay_ms + self.dl.last_delay_ms
        self._rtt_hist.append(rtt)
        mean_rtt = float(np.mean(self._rtt_hist))
        mean_vid = float(np.mean(self._vid_hist)) if self._vid_hist else 0.0
        eff_loop = 0.0 if self.profile.name == NetworkProfileName.IDEAL else max(mean_rtt, mean_vid + self.dl.last_delay_ms)
        self.metrics.rtt_ms = mean_rtt
        self.metrics.video_delay_ms = self.ul.last_video_delay_ms
        self.metrics.video_age_ms = vid_age_ms
        self.metrics.effective_loop_delay_ms = eff_loop
        self.metrics.ul_sent = self.ul.sent
        self.metrics.ul_dropped = self.ul.dropped
        self.metrics.video_sent = self.ul.video_sent
        self.metrics.video_dropped = self.ul.video_dropped
        self.metrics.dl_sent = self.dl.sent
        self.metrics.dl_dropped = self.dl.dropped
        self.metrics.dl_age_ms = age_ms
        self.metrics.dl_watchdog_active = dl_wd
        self.metrics.video_watchdog_active = vid_wd
        self.metrics.watchdog_active = watchdog
        self.metrics.in_fade = self.ul.in_fade or self.dl.in_fade
        self.metrics.blackout_active = self._blackout
        return payload, watchdog
