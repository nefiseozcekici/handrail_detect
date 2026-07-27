"""
pose_detector.py
-----------------
YOLOv8-Pose modelini kullanarak:
  - Kare icindeki her kisiyi tespit eder
  - Her kisiye kalici bir takip kimligi (track_id) atar (ByteTrack)
  - COCO 17-nokta iskelet semasindan bilek (wrist) noktalarini cikarir
  - Govde olcegini (omuz genisligi) hesaplar; bu, mesafe esiklerini
    kameraya olan uzakliktan bagimsiz hale getirmek icin kullanilir.

Neden YOLOv8-Pose (MediaPipe Pose yerine)?
- Coklu kisi tespiti dogal olarak destekleniyor (merdivende ayni anda
  birden fazla calisan olabilir).
- Ultralytics'in kendi ByteTrack entegrasyonu ile "bu kisi az once
  gordugum kisiyle ayni mi" sorusu (kimlik surekliligi) hazir geliyor.
- Tirabzan modeliyle ayni framework/GPU pipeline'inda calisir; ekstra
  bir cikarim (inference) motoru kurulumu gerekmez.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from ultralytics import YOLO

# COCO iskelet noktasi indeksleri (Ultralytics YOLOv8-Pose ciktisi bu sirayla gelir)
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_WRIST, RIGHT_WRIST = 9, 10
LEFT_HIP, RIGHT_HIP = 11, 12


@dataclass
class PersonPose:
    """Tek bir kisinin bu karedeki tespit sonucunu tasir."""
    track_id: int
    left_wrist: Optional[Tuple[float, float]]
    left_wrist_conf: float
    right_wrist: Optional[Tuple[float, float]]
    right_wrist_conf: float
    body_scale_px: float          # normalize edici govde olcegi (omuz genisligi)
    torso_center: Optional[Tuple[float, float]] = None   # yaslanma tespiti icin govde orta noktasi
    bbox: Tuple[float, float, float, float] = field(default=(0, 0, 0, 0))


class PoseDetector:
    """YOLOv8-Pose modelini yukler, tespit + takip yapar."""

    def __init__(
        self,
        model_path: str,
        confidence_threshold: float = 0.5,
        tracker_config: str = "bytetrack.yaml",
        min_body_scale_px: float = 30.0,
    ):
        self._model = YOLO(model_path)
        self._conf_threshold = confidence_threshold
        self._tracker_config = tracker_config
        self._min_body_scale_px = min_body_scale_px

    def detect_and_track(self, frame: np.ndarray) -> List[PersonPose]:
        """
        Karedeki tum kisileri tespit eder, takip ID'si atar ve
        bilek/omuz bilgilerini cikarir.
        """
        results = self._model.track(
            frame,
            conf=self._conf_threshold,
            persist=True,                 # onceki karelerdeki ID'lerle esleme yap
            tracker=self._tracker_config,
            verbose=False,
        )[0]

        people: List[PersonPose] = []

        if results.keypoints is None or results.boxes is None or results.boxes.id is None:
            # results.boxes.id None ise henuz takip ID'si atanmamis demektir
            # (ilk birkaç karede olabilir) -> guvenli sekilde bos liste don.
            return people

        keypoints_xy = results.keypoints.xy.cpu().numpy()      # (N, 17, 2)
        keypoints_conf = results.keypoints.conf.cpu().numpy()  # (N, 17)
        track_ids = results.boxes.id.cpu().numpy().astype(int)
        boxes_xyxy = results.boxes.xyxy.cpu().numpy()

        for i, track_id in enumerate(track_ids):
            kpts = keypoints_xy[i]
            kconf = keypoints_conf[i]

            body_scale = self._compute_body_scale(kpts, kconf)
            if body_scale < self._min_body_scale_px:
                # Govde olcegi anlamsizca kucukse (uzak/gurultulu tespit),
                # bu kisiyi guvenilir bulmuyoruz -> atla.
                continue

            left_wrist, left_conf = self._extract_point(kpts, kconf, LEFT_WRIST)
            right_wrist, right_conf = self._extract_point(kpts, kconf, RIGHT_WRIST)
            torso_center = self._compute_torso_center(kpts, kconf)

            people.append(
                PersonPose(
                    track_id=int(track_id),
                    left_wrist=left_wrist,
                    left_wrist_conf=left_conf,
                    right_wrist=right_wrist,
                    right_wrist_conf=right_conf,
                    body_scale_px=body_scale,
                    torso_center=torso_center,
                    bbox=tuple(boxes_xyxy[i].tolist()),
                )
            )

        return people

    @staticmethod
    def _extract_point(
        kpts: np.ndarray, kconf: np.ndarray, index: int
    ) -> Tuple[Optional[Tuple[float, float]], float]:
        conf = float(kconf[index])
        if conf <= 0.0:
            return None, 0.0
        x, y = kpts[index]
        return (float(x), float(y)), conf

    @staticmethod
    def _compute_body_scale(kpts: np.ndarray, kconf: np.ndarray) -> float:
        """
        Omuz genisligini govde olcegi olarak kullanir. Omuzlar
        gorunmuyorsa (kisi kameraya yandan donukse vb.) 0 doner;
        bu durumda cagiran kod bu kisiyi elemeli.
        """
        if kconf[LEFT_SHOULDER] <= 0.0 or kconf[RIGHT_SHOULDER] <= 0.0:
            return 0.0
        ls = kpts[LEFT_SHOULDER]
        rs = kpts[RIGHT_SHOULDER]
        return float(np.linalg.norm(ls - rs))

    @staticmethod
    def _compute_torso_center(kpts: np.ndarray, kconf: np.ndarray):
        """
        Govde orta noktasini (omuz ortasi + kalca ortasi ortalamasi)
        hesaplar. Yaslanma tespiti icin bilekten daha stabil bir
        referans noktasidir; cunku yaslanirken el pozisyonu degil,
        govdenin tirabzana/duvara olan yakinligi onemlidir.
        Gerekli noktalar gorunmuyorsa sadece omuzla devam eder, o da
        yoksa None doner.
        """
        if kconf[LEFT_SHOULDER] <= 0.0 or kconf[RIGHT_SHOULDER] <= 0.0:
            return None

        shoulder_mid = (kpts[LEFT_SHOULDER] + kpts[RIGHT_SHOULDER]) / 2

        if kconf[LEFT_HIP] <= 0.0 or kconf[RIGHT_HIP] <= 0.0:
            return (float(shoulder_mid[0]), float(shoulder_mid[1]))

        hip_mid = (kpts[LEFT_HIP] + kpts[RIGHT_HIP]) / 2
        torso_mid = (shoulder_mid + hip_mid) / 2
        return (float(torso_mid[0]), float(torso_mid[1]))
