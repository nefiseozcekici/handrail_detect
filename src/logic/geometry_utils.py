"""
geometry_utils.py
------------------
Karar algoritmasinin dayandigi saf geometri fonksiyonlari.
Bilerek YOLO/MediaPipe/OpenCV baglamindan bagimsiz tutuldu ki:
  - Birim testi (unit test) yazmasi kolay olsun
  - Ileride farkli bir tespit kaynagina gecilirse bu katman degismesin
"""

from typing import Tuple


def point_to_rect_distance(
    point: Tuple[float, float], rect: Tuple[float, float, float, float]
) -> float:
    """
    Bir noktanin bir dikdortgene (x1, y1, x2, y2) olan en kisa
    oklid mesafesini hesaplar. Nokta dikdortgenin icindeyse mesafe 0'dir.

    Bu, "el tam olarak tirabzan kutusunun icinde mi" gibi kati bir
    kurala gore degil, "ele en yakin tirabzan noktasi ne kadar uzakta"
    seklinde daha gercekci/toleransli bir olcum saglar. Ornegin el
    tirabzanin hemen ust kenarinda, kutunun bir piksel disinda
    olabilir; kati "icinde mi" kontrolu bunu yanlislikla "tutmuyor"
    olarak isaretler.
    """
    px, py = point
    x1, y1, x2, y2 = rect

    dx = max(x1 - px, 0, px - x2)
    dy = max(y1 - py, 0, py - y2)
    return (dx ** 2 + dy ** 2) ** 0.5


def euclidean_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** 0.5
