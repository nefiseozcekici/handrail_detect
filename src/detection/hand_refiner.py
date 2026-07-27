"""
hand_refiner.py
----------------
Ana karar YOLOv8-Pose'un bilek noktasina dayanir (hizli, coklu kisi
destekli). Ancak bilek-tirabzan mesafesi "sinirda" (ne acikca yakin
ne acikca uzak) oldugunda, sadece o kucuk bolgede (ROI) MediaPipe
Hands calistirarak parmak seviyesinde dogrulama yapariz.

Neden tum karede degil de sadece ROI'de?
- Performans: MediaPipe Hands'i tam cozunurlukte her karede, her
  kisi icin calistirmak gercek zamanli performansi ciddi dusurur.
  Sadece belirsiz durumlarda ve kucuk bir kirpilmis bolgede
  calistirmak, dogrulugu artirirken maliyeti neredeyse sabit tutar.
- Dogruluk: Kirpilmis/yakinlastirilmis bolgede el, karenin cok daha
  buyuk bir kismini kapladigi icin MediaPipe'in landmark tespiti
  daha guvenilir sonuc verir.
"""

from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np


class HandRefiner:
    """Belirli bir ROI icinde el parmak uclarini (landmark) tespit eder."""

    def __init__(self, roi_margin_px: int = 60, min_detection_confidence: float = 0.5):
        self._roi_margin = roi_margin_px
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=True,     # her ROI bagimsiz bir goruntu gibi ele alinir
            max_num_hands=1,            # ROI zaten tek bir bilege odakli kirpildi
            min_detection_confidence=min_detection_confidence,
        )

    def get_hand_landmark_points(
        self, frame: np.ndarray, wrist_point: Tuple[float, float]
    ) -> Optional[List[Tuple[float, float]]]:
        """
        Bilek noktasi etrafinda kirpilmis bolgede el landmark'larini
        (21 nokta) tespit eder ve orijinal (tam kare) koordinat
        sistemine geri donusturup dondurur. Tespit yoksa None doner.
        """
        h, w = frame.shape[:2]
        cx, cy = int(wrist_point[0]), int(wrist_point[1])
        m = self._roi_margin

        x1, y1 = max(cx - m, 0), max(cy - m, 0)
        x2, y2 = min(cx + m, w), min(cy + m, h)

        if x2 <= x1 or y2 <= y1:
            return None

        roi = frame[y1:y2, x1:x2]
        roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)

        result = self._hands.process(roi_rgb)
        if not result.multi_hand_landmarks:
            return None

        roi_h, roi_w = roi.shape[:2]
        landmarks = result.multi_hand_landmarks[0]

        # MediaPipe normalize koordinat (0-1) dondurur; ROI boyutuna,
        # sonra da orijinal kare ofsetine geri cevrilir.
        points = [
            (lm.x * roi_w + x1, lm.y * roi_h + y1) for lm in landmarks.landmark
        ]
        return points

    def close(self) -> None:
        self._hands.close()
