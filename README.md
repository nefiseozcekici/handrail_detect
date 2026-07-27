# Merdiven Güvenliği İzleme Sistemi (İSG)

Gerçek zamanlı kamera görüntüsünden, çalışanların merdiven kullanırken
tırabzana tutunup tutunmadığını otomatik tespit eden sistem.

## Mimari Özeti

```
Kamera (threaded capture)
        │
        ├── RailingDetector  (sizin egittiginiz best.pt / YOLOv8)  → tirabzan kutulari
        │
        ├── PoseDetector     (YOLOv8-Pose + ByteTrack)             → kisi ID + bilek noktalari
        │
        ▼
   GripAnalyzer  (tek kare karari: bilek-tirabzan mesafesi / govde olcegi)
        │  belirsiz durumlarda →  HandRefiner (MediaPipe Hands, sadece ROI icinde)
        ▼
  GripStateTracker (zaman ekseninde histerezis -> kararli TUTUYOR/TUTMUYOR)
        │
        ├── overlay.py        → ekrana ciz
        └── ViolationLogger   → data/logs/violations.csv
```

### Neden bu iki modelli yaklaşım?

| Karar | Gerekçe |
|---|---|
| Tırabzan tespiti için kendi YOLO modeliniz | Zaten eğitilmiş, veri setine özgü, yeniden eğitmeye gerek yok. |
| El konumu için **YOLOv8-Pose** (ana kaynak) | Çoklu kişi tespiti + kalıcı ID takibi (ByteTrack) yerleşik geliyor; tırabzan modeliyle aynı Ultralytics altyapısında çalışır. Sadece MediaPipe Hands kullanmak çoklu kişi/kimlik takibi sorununu çözmez. |
| **MediaPipe Hands** (ikincil, ROI-bazlı doğrulama) | Sadece mesafe "sınırda" olduğunda, bilek etrafında küçük bir bölgede çalıştırılarak parmak seviyesinde hassasiyet sağlar; performans maliyeti neredeyse sabit kalır. |

Bu hibrit tasarım, "sadece MediaPipe Hands" veya "sadece YOLO-Pose"
yaklaşımlarının tek başına sahip olduğu zaafları (sırasıyla: çoklu
kişi/ID takibi eksikliği ve parmak-seviyesi hassasiyet eksikliği)
telafi eder.

## Karar Algoritması

1. Bilek noktası ile en yakın tırabzan kutusu arasındaki öklid mesafesi hesaplanır (`geometry_utils.point_to_rect_distance`).
2. Mesafe, kişinin **omuz genişliğine** (`body_scale_px`) bölünerek normalize edilir → kameraya yakın/uzak kişiler için tutarlı eşik.
3. Üç bölge: **kesin yakın** (tutuyor), **belirsiz** (MediaPipe ile doğrula), **kesin uzak** (tutmuyor).
4. `GripStateTracker`, ham kararı ardışık kare sayısına göre yumuşatarak (histerezis) titremeyi (flicker) önler ve ihlal süresini ölçer.

Tüm eşikler `config/config.yaml` içinde toplanmıştır; saha kalibrasyonu için kod değiştirmeniz gerekmez.

## Kurulum

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Kendi eğittiğiniz modeli `models/best.pt` olarak yerleştirin (yol `config/config.yaml` içinde `models.railing_model_path`).
`yolov8n-pose.pt` ilk çalıştırmada Ultralytics tarafından otomatik indirilir.

## Çalıştırma

```bash
python -m src.main --config config/config.yaml
```

`q` tuşu ile çıkılır. İhlaller `data/logs/violations.csv` dosyasına, çalışma logları `data/logs/runtime.log` dosyasına yazılır.

## Testler

```bash
pip install pytest
pytest tests/ -v
```

## Performans / Doğruluk Önerileri

- **GPU kullanın**: `ultralytics` otomatik olarak CUDA varsa kullanır. CPU'da iki model (tırabzan + pose) art arda çalıştığından FPS düşebilir; gerekirse `yolov8n-pose.pt` yerine daha da hafif bir varyant veya girdi çözünürlüğünü (imgsz) düşürmeyi değerlendirin.
- **Kamera açısı**: Tırabzan ve eller aynı karede net görünecek şekilde (yandan/45°) konumlandırın; tam tepeden çekim bilek-tırabzan ayrımını zorlaştırır.
- **`min_body_scale_px` ve `base_distance_threshold_ratio`**: Sahada birkaç gerçek video ile kalibre edin; kamera mesafesi arttıkça omuz genişliği küçülür, eşiği buna göre ayarlayın.
- **Segmentasyon modeline geçiş**: Tırabzan ince/çapraz bir çizgi olduğundan, bbox yerine YOLOv8-seg ile maske/kontur elde edip mesafeyi konturdan hesaplamak (bbox yerine) doğruluğu artırabilir. `RailingDetector` bu değişikliğe izin verecek şekilde izole edilmiştir.
- **Çoklu kamera / açı ölçeklenebilirliği**: `StairSafetyPipeline` tek bir kamera için tasarlandı; her kamera kaynağı için ayrı bir `StairSafetyPipeline` örneği (ayrı config veya `camera.camera_id` farklı) oluşturup ayrı process/thread'lerde çalıştırmanız yeterlidir — çekirdek modüllerin (detection/logic) hiçbiri kameraya özgü durum tutmaz.

## Klasör Yapısı

```
stair_safety_monitor/
├── config/config.yaml          # tum ayarlanabilir esikler
├── models/best.pt              # sizin egittiginiz tirabzan modeli (buraya koyun)
├── src/
│   ├── core/                   # video akisi + orkestrasyon
│   ├── detection/               # YOLO tirabzan, YOLO-Pose, MediaPipe Hands sarmalayicilari
│   ├── logic/                  # saf karar algoritmasi + zaman ekseni yumusatma
│   ├── visualization/          # ekrana cizim
│   ├── utils/                  # config/log yardimcilari
│   └── main.py                 # giris noktasi
├── tests/                      # birim testleri (model bagimsiz)
└── data/logs/                  # runtime log + ihlal CSV'si
```
# handrail_detect
