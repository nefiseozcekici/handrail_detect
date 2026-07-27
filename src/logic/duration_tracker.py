"""
duration_tracker.py
--------------------
GripStateTracker kare sayisina (N kare ust uste) dayali histerezis
yapar - bu, "titremeyi onleme" icin uygundur ama "tam olarak 3 saniye"
gibi kesin bir zaman gereksinimi icin FPS'e bagimli hale gelir (dusuk
FPS'te 3 saniye daha az kare eder, yuksek FPS'te daha fazla).

Bu modul bunun yerine GERCEK ZAMANI (time.time()) kullanarak, FPS'ten
bagimsiz sekilde "bu durum kesintisiz kac saniyedir devam ediyor"
sorusuna cevap verir. "Merdivene yaslanma 3 saniyeyi gecti mi" gibi
net zaman gereksinimleri icin dogru arac budur.
"""

import time
from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class _TrackDuration:
    condition_start_ts: Optional[float] = None   # durum ne zaman baslad (kesintisiz, tolerans dahil)
    last_true_ts: Optional[float] = None         # kosulun en son True oldugu an
    last_seen_ts: float = field(default_factory=time.time)
    warning_already_fired: bool = False          # ayni surekli olay icin tekrar tekrar uyarmamak icin


@dataclass
class DurationStatus:
    track_id: int
    condition_active: bool          # bu kare icin durum (ornegin "yaslaniyor") dogru mu
    continuous_duration_seconds: float
    warning_triggered: bool         # esik asildi mi (ve daha once tetiklenmedi mi)


class DurationTracker:
    """
    Her track_id icin, bir kosulun (condition) ne kadar SUREYLE
    KESINTISIZ dogru kaldigini olcer ve esigi astiginda bir kerelik
    uyari tetikler (kosul false olup tekrar true olursa sayac sifirlanir
    ve uyari tekrar tetiklenebilir).

    grace_period_seconds: Pose/tespit gurultusu yuzunden kosul TEK bir
    karede yanlislikla False olcculebilir. Bu tolerans suresi icinde
    kalan kisa kesintiler, sureklilik sayacini SIFIRLAMAZ - sadece
    kesinti bu sureyi asarsa sayac gercekten sifirlanir. Bu, "3 saniye
    kesintisiz" gereksiniminin, kucuk tespit titremeleri yuzunden hicbir
    zaman dolmamasi sorununu cozer.
    """

    def __init__(
        self,
        warning_duration_seconds: float,
        track_timeout_seconds: float,
        grace_period_seconds: float = 0.0,
    ):
        self._warning_duration = warning_duration_seconds
        self._timeout = track_timeout_seconds
        self._grace = grace_period_seconds
        self._states: Dict[int, _TrackDuration] = {}

    def update(self, track_id: int, condition_is_true: bool) -> DurationStatus:
        state = self._states.setdefault(track_id, _TrackDuration())
        now = time.time()
        state.last_seen_ts = now

        if condition_is_true:
            if state.condition_start_ts is None:
                state.condition_start_ts = now
            state.last_true_ts = now
        else:
            # Kosul bu karede False, ama daha once basladiysa hemen
            # sifirlamiyoruz - sadece tolerans suresini asan gercek
            # kesintilerde sifirliyoruz.
            if state.condition_start_ts is not None:
                gap = now - state.last_true_ts if state.last_true_ts is not None else float("inf")
                if gap > self._grace:
                    state.condition_start_ts = None
                    state.last_true_ts = None
                    state.warning_already_fired = False

        if state.condition_start_ts is None:
            return DurationStatus(
                track_id=track_id, condition_active=False,
                continuous_duration_seconds=0.0, warning_triggered=False,
            )

        duration = now - state.condition_start_ts
        should_warn = duration >= self._warning_duration and not state.warning_already_fired
        if should_warn:
            state.warning_already_fired = True

        return DurationStatus(
            track_id=track_id, condition_active=True,
            continuous_duration_seconds=duration, warning_triggered=should_warn,
        )

    def cleanup_stale_tracks(self) -> None:
        now = time.time()
        stale_ids = [
            tid for tid, s in self._states.items() if now - s.last_seen_ts > self._timeout
        ]
        for tid in stale_ids:
            del self._states[tid]
