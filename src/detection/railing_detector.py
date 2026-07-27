"""
railing_detector.py
--------------------
Kullanicinin Roboflow uzerinden hazirladigi veri seti ile egittigi
`best.pt` modelini calistiran sarmalayici sinif.

Tasarim notu:
Bu sinif YOLO'ya ozgu detaylari (model yukleme, on-isleme, sonuc
parse etme) disariya kapatir. Boylece geri kalan kod "railing_detector.detect(frame)"
gibi sade bir arayuzle calisir; yarin model degisirse (ornegin
segmentasyon modeline gecilirse) sadece bu dosya guncellenir.
"""

from dataclasses import dataclass
from typing import List

import numpy as np
from ultralytics import YOLO


@dataclass
class RailingBox:
    """Tek bir tespit edilen tirabzan bolgesini temsil eder."""
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float

    @property
    def center(self) -> tuple:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)


class RailingDetector:
    """Egitilmis tirabzan tespit modelini yukler ve calistirir."""

    def __init__(self, model_path: str, confidence_threshold: float = 0.45):
        self._model = YOLO(model_path)
        self._conf_threshold = confidence_threshold

    def detect(self, frame: np.ndarray) -> List[RailingBox]:
        """
        Verilen karede tirabzanlari tespit eder.

        verbose=False: konsolu her karede ultralytics'in kendi
        log ciktisiyla doldurmamak icin.
        """
        results = self._model.predict(
            frame, conf=self._conf_threshold, verbose=False
        )[0]

        boxes: List[RailingBox] = []
        if results.boxes is None:
            return boxes

        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            boxes.append(RailingBox(x1=x1, y1=y1, x2=x2, y2=y2, confidence=conf))

        return boxes
