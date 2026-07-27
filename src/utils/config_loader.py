"""
config_loader.py
-----------------
YAML konfigurasyon dosyasini okuyup Python objesine ceviren yardimci modul.

Neden ayri bir modul?
Konfigurasyon okuma mantigi tum projede tekrar tekrar yazilmasin, tek
bir yerden yonetilsin diye. Ileride konfigurasyon kaynagi (ornegin
ortam degiskenleri veya bir yonetim paneli) degisirse sadece bu dosya
guncellenir, geri kalan kod etkilenmez.
"""

from pathlib import Path
from typing import Any, Dict

import yaml


class ConfigLoader:
    """Basit, salt-okunur konfigurasyon erisim katmani."""

    def __init__(self, config_path: str = "config/config.yaml"):
        self._path = Path(config_path)
        if not self._path.exists():
            raise FileNotFoundError(
                f"Konfigurasyon dosyasi bulunamadi: {self._path.resolve()}"
            )
        with open(self._path, "r", encoding="utf-8") as f:
            self._data: Dict[str, Any] = yaml.safe_load(f)

    def get(self, *keys: str, default: Any = None) -> Any:
        """
        Ic ice gecmis anahtarlara guvenli erisim saglar.
        Ornek: config.get("grip_logic", "confirm_frames_to_grip")
        """
        node: Any = self._data
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    @property
    def raw(self) -> Dict[str, Any]:
        """Tum konfigurasyon sozlugune dogrudan erisim (nadiren gereklidir)."""
        return self._data
