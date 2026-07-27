"""
overlay.py
----------
Tespit ve karar sonuclarini goruntu uzerine cizen, saf gorsellestirme
katmani. Karar mantigiyla (grip_analyzer) hicbir baglantisi yoktur;
sadece "sonuclari al, ciz" sorumlulugunu tasir (single responsibility).
"""

from typing import List

import cv2
import numpy as np

from src.detection.pose_detector import PersonPose
from src.detection.railing_detector import RailingBox
from src.logic.state_tracker import StableGripStatus

COLOR_GRIP = (0, 200, 0)          # yesil -> guvenli
COLOR_NO_GRIP = (0, 0, 220)       # kirmizi -> ihlal
COLOR_RAILING = (255, 180, 0)     # turkuaz -> tirabzan kutusu
COLOR_TEXT_BG = (30, 30, 30)


def draw_railings(frame: np.ndarray, railings: List[RailingBox], grip_zone_top_ratio: float = 1.0) -> None:
    for r in railings:
        cv2.rectangle(
            frame, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), COLOR_RAILING, 2
        )
        cv2.putText(
            frame, f"tirabzan {r.confidence:.2f}", (int(r.x1), int(r.y1) - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_RAILING, 1, cv2.LINE_AA,
        )
        if grip_zone_top_ratio < 1.0:
            # Gercek "tutma bolgesi" (mesafe hesabinda kullanilan daraltilmis
            # ust kisim) sari kesikli bir cizgiyle ayrica gosterilir - boylece
            # kalibrasyon sirasinda neyin dikkate alindigi net gorulur.
            zone_y2 = int(r.y1 + (r.y2 - r.y1) * grip_zone_top_ratio)
            cv2.line(frame, (int(r.x1), zone_y2), (int(r.x2), zone_y2), (0, 255, 255), 1)


def draw_people_status(
    frame: np.ndarray,
    people_by_id: dict,
    statuses: List[StableGripStatus],
) -> None:
    for status in statuses:
        person: PersonPose = people_by_id.get(status.track_id)
        if person is None:
            continue

        color = COLOR_GRIP if status.is_gripping else COLOR_NO_GRIP
        x1, y1, x2, y2 = map(int, person.bbox)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        label = f"ID {status.track_id} | " + (
            "TUTUYOR" if status.is_gripping else f"TUTMUYOR ({status.violation_duration_seconds:.1f}s)"
        )
        _draw_label(frame, label, (x1, max(y1 - 10, 15)), color)

        for wrist, conf in (
            (person.left_wrist, person.left_wrist_conf),
            (person.right_wrist, person.right_wrist_conf),
        ):
            if wrist is not None and conf > 0:
                cv2.circle(frame, (int(wrist[0]), int(wrist[1])), 6, color, -1)


COLOR_LEAN_WARNING = (0, 140, 255)   # turuncu -> yaslanma uyarisi


def draw_lean_warnings(frame: np.ndarray, people_by_id: dict, lean_statuses: list, warning_duration: float) -> None:
    """
    Bir kisi esik suredir (varsayilan 3s) kesintisiz tirabzana/merdivene
    yaslaniyorsa, govde merkezinin uzerine ayri bir uyari etiketi ciz.
    Bu, TUTUYOR/TUTMUYOR etiketinden BAGIMSIZ ve ek bir uyaridir; ikisi
    ayni anda goruntulenebilir (bir kisi hem tutuyor hem de yaslaniyor olabilir).
    """
    for status in lean_statuses:
        if not status.condition_active or status.continuous_duration_seconds < warning_duration:
            continue

        person = people_by_id.get(status.track_id)
        if person is None or person.torso_center is None:
            continue

        cx, cy = int(person.torso_center[0]), int(person.torso_center[1])
        label = f"YASLANIYOR ({status.continuous_duration_seconds:.1f}s)"
        _draw_label(frame, label, (cx - 60, cy), COLOR_LEAN_WARNING)


def draw_fps(frame: np.ndarray, fps: float) -> None:
    _draw_label(frame, f"FPS: {fps:.1f}", (10, 25), (255, 255, 255))


def _draw_label(frame: np.ndarray, text: str, origin, color) -> None:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    x, y = origin
    cv2.rectangle(frame, (x, y - th - 6), (x + tw + 6, y + 4), COLOR_TEXT_BG, -1)
    cv2.putText(frame, text, (x + 3, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
