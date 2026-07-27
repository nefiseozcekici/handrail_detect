"""
test_grip_analyzer.py
----------------------
GripAnalyzer'in saf geometri/karar mantigini, herhangi bir gercek
model veya kamera olmadan test eder. Bu, algoritmanin dogrulugunu
CI/CD icinde hizlica dogrulamayi saglar.

Calistirma:
    pytest tests/test_grip_analyzer.py -v
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.detection.pose_detector import PersonPose
from src.detection.railing_detector import RailingBox
from src.logic.grip_analyzer import GripAnalyzer


def _make_person(track_id, left_wrist, body_scale=100.0):
    return PersonPose(
        track_id=track_id,
        left_wrist=left_wrist,
        left_wrist_conf=0.9,
        right_wrist=None,
        right_wrist_conf=0.0,
        body_scale_px=body_scale,
        bbox=(0, 0, 50, 200),
    )


def _analyzer(refiner_enabled=False):
    return GripAnalyzer(
        base_distance_threshold_ratio=0.6,
        ambiguous_zone_ratio_low=0.8,
        ambiguous_zone_ratio_high=1.3,
        hand_refiner=None,
        refiner_enabled=refiner_enabled,
    )


def test_wrist_inside_railing_box_is_gripping():
    railing = RailingBox(x1=90, y1=90, x2=150, y2=110, confidence=0.9)
    person = _make_person(track_id=1, left_wrist=(100, 100))

    result = _analyzer().analyze_frame([person], [railing], frame=None)

    assert len(result) == 1
    assert result[0].is_gripping_raw is True


def test_wrist_far_from_railing_is_not_gripping():
    railing = RailingBox(x1=90, y1=90, x2=150, y2=110, confidence=0.9)
    # govde olcegi 100px, esik = 100*0.6 = 60px; el 500px uzakta -> acikca uzak
    person = _make_person(track_id=1, left_wrist=(700, 700))

    result = _analyzer().analyze_frame([person], [railing], frame=None)

    assert result[0].is_gripping_raw is False


def test_no_railing_detected_returns_empty_result():
    person = _make_person(track_id=1, left_wrist=(100, 100))

    result = _analyzer().analyze_frame([person], [], frame=None)

    assert result == []


def test_person_without_visible_wrist_is_skipped():
    railing = RailingBox(x1=90, y1=90, x2=150, y2=110, confidence=0.9)
    person = PersonPose(
        track_id=2, left_wrist=None, left_wrist_conf=0.0,
        right_wrist=None, right_wrist_conf=0.0, body_scale_px=100.0,
    )

    result = _analyzer().analyze_frame([person], [railing], frame=None)

    assert result == []


if __name__ == "__main__":
    # pytest kurulu degilse bile hizli manuel calistirma imkani
    test_wrist_inside_railing_box_is_gripping()
    test_wrist_far_from_railing_is_not_gripping()
    test_no_railing_detected_returns_empty_result()
    test_person_without_visible_wrist_is_skipped()
    print("Tum testler basariyla gecti.")
