"""
video_stream.py
----------------
Kamera goruntusunu ayri bir thread'de okuyan sinif.

Neden ayri thread?
cv2.VideoCapture.read() cagrisi, ozellikle RTSP kameralarda, bloklayici
(blocking) olabilir ve I/O gecikmesi ana isleme dongusunu (YOLO
inference) yavaslatir. Okuma islemini ayri bir thread'e alip her zaman
"en guncel kareyi" tutarak, ana dongunun asla eski/kuyruklanmis
karelerle ugrasmamasini ve gercek zamanli performansin dusmemesini
sagliyoruz. Bu, canli video islemede yaygin ve kanitlanmis bir
desendir (producer-consumer + "en son kareyi tut" stratejisi).
"""

import threading
import time
from typing import Optional

import cv2
import numpy as np


class VideoStream:
    """Arka planda surekli kare okuyan, thread-safe kamera sarmalayicisi."""

    def __init__(self, source, width: int, height: int, fps_target: int = 30):
        self._source = source
        self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Kamera/video kaynagi acilamadi: {source}")

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, fps_target)

        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "VideoStream":
        self._running = True
        self._thread = threading.Thread(target=self._update_loop, daemon=True)
        self._thread.start()
        return self

    def _update_loop(self) -> None:
        while self._running:
            ok, frame = self._cap.read()
            if not ok:
                # Kaynak bittiyse (ornegin video dosyasi) veya gecici
                # bir okuma hatasi olduysa, kisa bir bekleme ile
                # CPU'yu bosa yormadan tekrar dene.
                time.sleep(0.05)
                continue
            with self._lock:
                self._latest_frame = frame

    def read(self) -> Optional[np.ndarray]:
        """En son okunan kareyi dondurur (kopya olarak, veri yarisini onlemek icin)."""
        with self._lock:
            if self._latest_frame is None:
                return None
            return self._latest_frame.copy()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._cap.release()

    def __enter__(self) -> "VideoStream":
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
