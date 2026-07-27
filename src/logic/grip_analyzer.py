"""
grip_analyzer.py
-----------------
Projenin kalbi: bir kisinin tirabzana tutunup tutunmadigina dair
TEK KARE icin ham karari (raw decision) ureten modul.

Karar zinciri:
  1) Kisinin sol/sag bilegi ile en yakin tirabzan arasindaki mesafeyi
     hesapla (geometry_utils.point_to_rect_distance).
  2) Mesafeyi kisinin govde olcegine (omuz genisligi) bolerek normalize
     et -> kameraya yakin/uzak kisiler icin tutarli esik.
  3) Esige gore uc bolgeye ayir: KESIN_YAKIN / BELIRSIZ / KESIN_UZAK.
  4) BELIRSIZ ise, HandRefiner ile ROI icinde parmak-seviyesi
     dogrulama yap.
  5) Sonuc: iki elden herhangi biri "tutuyor" ise kisi "TUTUYOR"
     kabul edilir (bir elle tutunmak da guvenli kabul edilir,
     ISG kurallarina gore genelde tek el yeterlidir; bu davranis
     config uzerinden degistirilebilir bir varsayimdir).

Not: Bu modul TEK KARE uzerinde calisir ve zaman ekseninde
yumusatma (flicker onleme) yapmaz. O sorumluluk StateTracker'a aittir
(single responsibility principle) - boylece bu sinif saf/test edilebilir
kalir.
"""

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional

from src.detection.hand_refiner import HandRefiner
from src.detection.pose_detector import PersonPose
from src.detection.railing_detector import RailingBox
from src.logic.geometry_utils import point_to_rect_distance


class GripZone(Enum):
    CLEAR_GRIP = "clear_grip"
    AMBIGUOUS = "ambiguous"
    CLEAR_NO_GRIP = "clear_no_grip"


@dataclass
class FrameGripResult:
    """Tek bir kisi icin, tek bir karedeki ham degerlendirme sonucu."""
    track_id: int
    is_gripping_raw: bool
    min_distance_px: float
    distance_threshold_px: float
    used_hand_refiner: bool


class GripAnalyzer:
    def __init__(
        self,
        base_distance_threshold_ratio: float,
        ambiguous_zone_ratio_low: float,
        ambiguous_zone_ratio_high: float,
        hand_refiner: Optional[HandRefiner],
        refiner_enabled: bool,
        railing_grip_zone_top_ratio: float = 1.0,
    ):
        self._base_ratio = base_distance_threshold_ratio
        self._ambig_low = ambiguous_zone_ratio_low
        self._ambig_high = ambiguous_zone_ratio_high
        self._refiner = hand_refiner
        self._refiner_enabled = refiner_enabled
        self._grip_zone_top_ratio = railing_grip_zone_top_ratio

    def analyze_frame(
        self,
        people: List[PersonPose],
        railings: List[RailingBox],
        frame,
    ) -> List[FrameGripResult]:
        results: List[FrameGripResult] = []

        if not railings:
            # Karede hic tirabzan tespit edilmediyse, "tutunmuyor" demek
            # yanlis olur (belki tirabzan gorunmuyordur/kamera acisi
            # kotudur) -> bu kareyi degerlendirme disi birakiyoruz.
            return results

        for person in people:
            result = self._analyze_person(person, railings, frame)
            if result is not None:
                results.append(result)

        return results

    def _analyze_person(
        self, person: PersonPose, railings: List[RailingBox], frame
    ) -> Optional[FrameGripResult]:
        wrist_candidates = [
            w for w in (person.left_wrist, person.right_wrist) if w is not None
        ]
        if not wrist_candidates:
            return None  # bilek gorunmuyor -> bu kare icin karar veremeyiz

        distance_threshold_px = person.body_scale_px * self._base_ratio

        best_distance = float("inf")
        used_refiner = False
        is_gripping = False

        for wrist in wrist_candidates:
            distance = min(
                point_to_rect_distance(wrist, self._grip_zone(r))
                for r in railings
            )
            best_distance = min(best_distance, distance)

            zone = self._classify_zone(distance, distance_threshold_px)

            if zone == GripZone.CLEAR_GRIP:
                is_gripping = True
                break
            if zone == GripZone.AMBIGUOUS and self._refiner_enabled and self._refiner is not None:
                used_refiner = True
                if self._verify_with_hand_refiner(frame, wrist, railings):
                    is_gripping = True
                    break

        return FrameGripResult(
            track_id=person.track_id,
            is_gripping_raw=is_gripping,
            min_distance_px=best_distance,
            distance_threshold_px=distance_threshold_px,
            used_hand_refiner=used_refiner,
        )

    def _grip_zone(self, r: RailingBox) -> tuple:
        """
        Tespit edilen tirabzan kutusu, koseğen cubuklar arasindaki BOS
        alanlari da icine alan genis bir dikdortgendir (bounding box).
        Gercekte tutulan sadece kutunun EN UST kismindaki cubuktur.
        Bu yuzden mesafe hesabini kutunun tamamina degil, sadece ust
        yuzdesine (grip_zone_top_ratio) daraltilmis bir alt-dikdortgene
        gore yapariz. Bu, el aslinda bos bir bolgede/uzaktayken bile
        "kutunun icinde" sayilip yanlislikla TUTUYOR denmesini onler.
        """
        zone_height = (r.y2 - r.y1) * self._grip_zone_top_ratio
        return (r.x1, r.y1, r.x2, r.y1 + zone_height)

    def _classify_zone(self, distance: float, threshold: float) -> GripZone:
        if distance <= threshold * self._ambig_low:
            return GripZone.CLEAR_GRIP
        if distance >= threshold * self._ambig_high:
            return GripZone.CLEAR_NO_GRIP
        return GripZone.AMBIGUOUS

    def _verify_with_hand_refiner(self, frame, wrist, railings: List[RailingBox]) -> bool:
        landmarks = self._refiner.get_hand_landmark_points(frame, wrist)
        if not landmarks:
            return False

        # Herhangi bir parmak-uzerindeki landmark, herhangi bir tirabzana
        # bilek esiginden daha siki bir toleransla yakinsa -> tutuyor kabul et.
        tight_tolerance_px = 15.0
        for point in landmarks:
            for r in railings:
                if point_to_rect_distance(point, self._grip_zone(r)) <= tight_tolerance_px:
                    return True
        return False
