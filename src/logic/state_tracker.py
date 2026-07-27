"""
state_tracker.py
-----------------
GripAnalyzer her karede HAM (raw) bir karar uretir; ancak tespit
gurultusu (bir karede bilek hafifce yanlis konumlanabilir, tespit
guveni dalgalanabilir vb.) yuzunden bu ham karar kareden kareye
titreyebilir ("tutuyor/tutmuyor/tutuyor/tutmuyor..." gibi).

Bu modul, her track_id icin ayri bir durum makinesi tutarak
histerezis (hysteresis) uygular:
  - "TUTUYOR" durumuna gecmek icin N kare ust uste "tutuyor" sinyali gerekir.
  - "TUTMUYOR" durumuna gecmek icin M kare ust uste "tutmuyor" sinyali gerekir
    (M genelde N'den biraz buyuk tutulur; kisa anlik el kaymalarini
    yanlislikla "ihlal" olarak damgalamamak icin).

Ayrica ihlal SURESINI de olcer; boylece "0.1 saniyeligine elini
biraktı" gibi durumlar log'lanmaz, sadece anlamli sureli ihlaller
kaydedilir.
"""

import time
from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class _TrackState:
    stable_status: bool = True         # varsayilan: aksi kanitlanana kadar "tutuyor" kabul et (guvenli taraf)
    consecutive_grip: int = 0
    consecutive_no_grip: int = 0
    last_seen_ts: float = field(default_factory=time.time)
    no_grip_start_ts: Optional[float] = None  # ihlal ne zaman basladi (sure hesabi icin)


@dataclass
class StableGripStatus:
    track_id: int
    is_gripping: bool
    violation_duration_seconds: float = 0.0   # sadece is_gripping=False iken anlamli


class GripStateTracker:
    """Her track_id icin histerezis tabanli kararli durum uretir."""

    def __init__(
        self,
        confirm_frames_to_grip: int,
        confirm_frames_to_release: int,
        track_timeout_seconds: float,
    ):
        self._confirm_grip = confirm_frames_to_grip
        self._confirm_release = confirm_frames_to_release
        self._timeout = track_timeout_seconds
        self._states: Dict[int, _TrackState] = {}

    def update(self, track_id: int, raw_is_gripping: bool) -> StableGripStatus:
        state = self._states.setdefault(track_id, _TrackState())
        now = time.time()
        state.last_seen_ts = now

        if raw_is_gripping:
            state.consecutive_grip += 1
            state.consecutive_no_grip = 0
            if state.consecutive_grip >= self._confirm_grip:
                if not state.stable_status:
                    state.stable_status = True
                state.no_grip_start_ts = None
        else:
            state.consecutive_no_grip += 1
            state.consecutive_grip = 0
            if state.consecutive_no_grip >= self._confirm_release:
                if state.stable_status:
                    state.stable_status = False
                    state.no_grip_start_ts = now

        violation_duration = 0.0
        if not state.stable_status and state.no_grip_start_ts is not None:
            violation_duration = now - state.no_grip_start_ts

        return StableGripStatus(
            track_id=track_id,
            is_gripping=state.stable_status,
            violation_duration_seconds=violation_duration,
        )

    def cleanup_stale_tracks(self) -> None:
        """Uzun suredir goruntude olmayan kisileri bellekten temizler."""
        now = time.time()
        stale_ids = [
            tid for tid, s in self._states.items() if now - s.last_seen_ts > self._timeout
        ]
        for tid in stale_ids:
            del self._states[tid]
