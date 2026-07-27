"""
logger.py
---------
Iki sorumlulugu var:
1) Standart konsol/dosya loglama (calisma zamani hatalari, bilgi mesajlari).
2) Ihlal (tirabzana tutunmama) olaylarinin CSV'ye kaydedilmesi - bu, İSG
   raporlamasi ve denetim izi (audit trail) icin ayri tutulur; genel
   log dosyasiyla karismamasi onemlidir cunku farkli tuketiciler
   (ISG uzmani vs. yazilim gelistirici) farkli formatlar bekler.
"""

import csv
import logging
import os
from datetime import datetime
from pathlib import Path


def setup_logger(name: str, log_dir: str) -> logging.Logger:
    """Uygulama genelinde kullanilacak standart logger'i kurar."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    if logger.handlers:
        # Ayni logger tekrar kurulmaya calisilirsa (ornegin modul
        # yeniden import edilirse) duplicate handler eklenmesini onle.
        return logger

    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(
        os.path.join(log_dir, "runtime.log"), encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


class ViolationLogger:
    """
    Tirabzana tutunmama olaylarini CSV dosyasina yazar.

    Her satir: zaman damgasi, kamera kimligi, kisi takip ID'si,
    ihlalin sure (saniye) bilgisini icerir. Bu format, Excel/BI
    araclariyla dogrudan analiz edilebilecek sekilde tasarlandi.
    """

    _HEADER = ["timestamp", "camera_id", "track_id", "duration_seconds"]

    def __init__(self, csv_path: str):
        self._csv_path = Path(csv_path)
        self._csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self._csv_path.exists():
            with open(self._csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(self._HEADER)

    def log_violation(self, camera_id: str, track_id: int, duration_seconds: float) -> None:
        with open(self._csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [datetime.now().isoformat(timespec="seconds"), camera_id, track_id, round(duration_seconds, 2)]
            )
