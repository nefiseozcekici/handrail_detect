"""
lean_analyzer.py
------------------
Bir kisinin GOVDESININ (bilek degil) tirabzana/merdivene cok yakin
olup olmadigini degerlendirir. Tutma (grip) tespitinden kasti olarak
ayri tutulur:
  - Grip: bilek noktasi <-> tirabzan mesafesi (kisa sureli, aninda onemli)
  - Lean: govde merkezi <-> tirabzan mesafesi, SADECE kesintisiz belli
    bir sure (varsayilan 3 saniye) devam ederse anlamli kabul edilir
    (bir kisi yururken govdesi anlik olarak tirabzana yaklasabilir,
    bu tek basina sorun degildir; sorun olan KALICI yaslanmadir).

Bu yuzden bu modul sadece TEK KAREDE "govde tirabzana yakin mi" (evet/hayir)
sorusuna cevap verir; sureklilik/zaman mantigi DurationTracker'a aittir.
"""

from typing import List

from src.detection.pose_detector import PersonPose
from src.detection.railing_detector import RailingBox
from src.logic.geometry_utils import point_to_rect_distance


class LeanAnalyzer:
    def __init__(self, distance_threshold_ratio: float):
        self._ratio = distance_threshold_ratio

    def is_leaning(self, person: PersonPose, railings: List[RailingBox]) -> bool:
        if person.torso_center is None or not railings:
            return False

        threshold_px = person.body_scale_px * self._ratio
        min_distance = min(
            point_to_rect_distance(person.torso_center, (r.x1, r.y1, r.x2, r.y2))
            for r in railings
        )
        return min_distance <= threshold_px
