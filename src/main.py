"""
main.py
-------
Uygulamanin giris noktasi. Sadece konfigurasyonu yukler ve pipeline'i
baslatir; is mantigi burada bulunmaz (main dosyalari "ince" tutulmalidir).

Calistirma:
    python -m src.main
    python -m src.main --config config/config.yaml
"""

import argparse
import sys
from pathlib import Path

# Proje kok dizinini path'e ekle (paket olarak `python -m src.main` ile
# calistirilirsa gerek olmaz, ama dogrudan `python src/main.py` ile
# calistirma denenirse import hatalarini onler).
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.core.pipeline import StairSafetyPipeline
from src.utils.config_loader import ConfigLoader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merdiven Guvenligi (Tirabzan Tutma) Izleme Sistemi")
    parser.add_argument(
        "--config", type=str, default="config/config.yaml", help="Konfigurasyon dosyasi yolu"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ConfigLoader(args.config)
    pipeline = StairSafetyPipeline(config)
    pipeline.run()


if __name__ == "__main__":
    main()
