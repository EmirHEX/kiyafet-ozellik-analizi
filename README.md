# 👕 Kıyafet Özellik Analiz Sistemi

**Görüntü İşleme Bitirme Projesi** — Klasik görüntü işleme (**OpenCV**) teknikleri ile derin öğrenme (**FashionCLIP + Çoklu-Görev Sinir Ağı**) modellerini birleştiren hibrit kıyafet analiz uygulaması.

Yüklenen bir kıyafet veya moda ürünü fotoğrafından **9 temel özelliği** (*Kategori, Renk, Kol Boyu, Desen, Kumaş/Materyal, Yaka Tipi, Kalıp/Kesim, Kullanım Alanı, Cinsiyet*) otomatik olarak çıkarır, baskın renk paletini hesaplar ve tüm görüntü işleme adımlarını **Streamlit** arayüzünde görselleştirir.

---

## 🔍 Sistem Nasıl Çalışır? (Adım Adım Akış)

1. **Klasik Görüntü İşleme (`src/image_processing.py` — OpenCV)**
   - **GrabCut & CIELAB Segmentasyon:** Arka planı temizleyerek sadece kıyafet piksellerini ayırır.
   - **CIELAB K-Means Renk Analizi:** Kıyafet üzerindeki baskın 3 rengi bulur, kromatik ağırlıklı CIELAB mesafesiyle Türkçe renklere (ör. *Koyu Mor, Lacivert, Bordo, Haki*) eşler.
   - **Canny / Sobel & 4-Yönlü Gabor Filtre Bankası (0°, 45°, 90°, 135°):** Kenar yoğunluğu, doku karmaşıklığı ve çizgi/desen yönlülüğünü ölçer.
   - **48-Boyutlu Renk Histogramı:** Ön plan HSV + CIELAB dağılımını çıkarıp derin öğrenme modeline ek öznitelik olarak aktarır.

2. **Hibrit Derin Öğrenme (`src/model.py` — PyTorch & FashionCLIP)**
   - **Hazır Önceden Eğitilmiş Model — [FashionCLIP (`patrickjohncyh/fashion-clip`)](https://huggingface.co/patrickjohncyh/fashion-clip) (`ViT-B/32`):** Görselden 512 boyutlu anlamsal gömme (*embedding*) çıkarır; yaka tipi ve kalıp gibi detaylar için sıfır-atışlı (*Zero-Shot*) tahmin üretir.
   - **MultiTaskFashionNet (`560-dim → 8 Başlık`):** `512 (FashionCLIP) + 48 (OpenCV Renk Histogramı)` birleşik vektöründen tek geçişte çoklu görev sınıflandırması yapar.
   - **Kategoriye Duyarlı Filtreleme:** Alt giyim (*pantolon, şort, eşofman altı, etek*) ve ayakkabı/aksesuar kategorilerinde yaka tipi ve kol boyu otomatik olarak filtrelenir.

---

## 📊 Veri Seti ve A100 Eğitim Sonuçları

- **Eğitilmiş A100 Model Ağırlıklarımız (v1.0.0 — 514 MB):** [GitHub Release (`kiyafet_colab_models.zip`)](https://github.com/EmirHEX/kiyafet-ozellik-analizi/releases/tag/v1.0.0) — Fine-tune edilmiş `FashionCLIP` (`model.safetensors`) + 8 başlıklı `MultiTaskFashionNet` (`fashion_multihead.pt`) ağırlıkları. *(Doğrudan indirmek için: [kiyafet_colab_models.zip](https://github.com/EmirHEX/kiyafet-ozellik-analizi/releases/download/v1.0.0/kiyafet_colab_models.zip) — zip içindeki `models/` klasörünü proje kök dizinine çıkarmanız yeterlidir.)*
- **Temel Önceden Eğitilmiş Omurga:** [`patrickjohncyh/fashion-clip`](https://huggingface.co/patrickjohncyh/fashion-clip) *(Hugging Face)*
- **Birleştirilen 4 Hazır HD Veri Seti** — Toplam **125.755 görsel** (*Eğitim: 108.149 / Doğrulama: 8.803 / Test: 8.803*), **NVIDIA A100 GPU** üzerinde 2 aşamalı **Full End-to-End Fine-Tuning** (4 Epoch Warmup + 25 Epoch 12-Blok ViT Fine-Tuning, BF16, 2× TTA) ile eğitilmiştir:
  - [`Marqo/deepfashion-inshop`](https://huggingface.co/datasets/Marqo/deepfashion-inshop) — 46.247 gerçek mankenli görsel
  - [`benitomartin/fashion-product-images-small-384x512`](https://huggingface.co/datasets/benitomartin/fashion-product-images-small-384x512) — 35.598 HD e-ticaret görseli
  - [`detection-datasets/fashionpedia`](https://huggingface.co/datasets/detection-datasets/fashionpedia) — 32.000 gerçek sokak/moda HD kıyafet kırpımı
  - [`tomytjandra/h-and-m-fashion-caption-12k`](https://huggingface.co/datasets/tomytjandra/h-and-m-fashion-caption-12k) — 11.910 Ultra-HD H&M görseli

### Test Kümesi Sonuçları (`N = 8.803`, 2× TTA)

| Görev | Test Örneği | Doğruluk (%) | Macro-F1 (%) |
| :--- | :---: | :---: | :---: |
| **Cinsiyet (`gender`)** | 5.721 | **%97.95** | **%90.41** |
| **Kol Boyu (`sleeve_length`)** | 2.755 | **%95.64** | **%92.41** |
| **Kullanım Alanı (`usage`)** | 2.513 | **%94.35** | %60.39 |
| **Desen (`pattern`)** | 2.139 | **%91.91** | **%89.45** |
| **Kumaş / Materyal (`fabric`)** | 3.319 | **%89.39** | **%79.04** |
| **Kategori — 32 Sınıf (`articleType`)** | 8.803 | **%86.13** | **%87.39** |
| **Mevsim (`season`)** | 2.514 | **%82.18** | %68.74 |
| **Ana Renk — 16 Sınıf (`baseColour`)** | 5.966 | **%81.65** | **%77.60** |
| **Genel Ortalama (8 Görev)** | — | **%89.90** | **%80.68** |

---

## 🌐 Kurumsal REST API (`api.py`)

E-ticaret şirketlerinin ve harici sistemlerin ürün fotoğraflarını göndererek doğrudan yapılandırılmış JSON etiketleri alabilmesi için **FastAPI** tabanlı REST API modülü eklendi:

- **`GET /health`** — Servis ve model durum kontrolü
- **`POST /analyze`** — `X-API-Key` doğrulaması ile tek görseli analiz eder (`sure_ms`, özet, etiketler, 9 özellik, baskın renkler, doku metrikleri)
- **`POST /analyze/batch`** — Tek istekte en fazla 20 görseli toplu analiz edip JSON listesi döndürür (CORS destekli, 10 MB dosya korumalı)

```bash
pip install fastapi uvicorn
uvicorn api:app --host 0.0.0.0 --port 8000
# Swagger Dokümantasyonu: http://localhost:8000/docs
```

```bash
curl -X POST "http://localhost:8000/analyze" \
  -H "X-API-Key: demo-api-key-123" \
  -F "file=@ornek_kiyafet.jpg"
```

---

## 📁 Proje Klasör Yapısı

```text
├── app.py                  # 4 sekmeli Streamlit web arayüzü
├── api.py                  # Şirketlere yönelik FastAPI REST servisi (/analyze, /analyze/batch)
├── config.py               # Yollar, hiperparametreler, Türkçe etiket sözlükleri ve promptlar
├── colab_finetune.ipynb    # A100 GPU 4-veri setli Full End-to-End Fine-Tuning defteri
├── requirements.txt        # Python bağımlılıkları
├── scripts/
│   └── download_dataset.py # HD veri seti indirme ve %70/%15/%15 bölme betiği
├── src/
│   ├── image_processing.py # OpenCV pipeline (GrabCut, CIELAB K-Means, Canny/Sobel, Gabor)
│   ├── model.py            # MultiTaskFashionNet, FashionCLIPBackbone ve HybridFashionAnalyzer
│   ├── dataset.py          # Etiket kodlayıcıları ve PyTorch Dataset sınıfı
│   ├── train.py            # Yerel eğitim ve grafik üretim betiği
│   └── evaluate.py         # Test kümesi değerlendirme betiği
├── tests/
│   └── test_pipeline.py    # Pytest birim ve uçtan uca testler
└── models/                 # Eğitilmiş ağırlıklar, etiketler, metrikler ve grafikler
```

---

## 🚀 Kurulum ve Çalıştırma

```bash
# 1. Sanal ortam oluşturma ve bağımlılıkların kurulumu
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. (Opsiyonel) Yerel veri setini indirme ve modeli yeniden eğitme
python scripts/download_dataset.py
python -m src.train
python -m src.evaluate

# 3. Streamlit web arayüzünü başlatma
streamlit run app.py

# 4. Otomatik testleri çalıştırma
pytest tests/test_pipeline.py -v
```

### Arayüz Sekmeleri
- **Tekil Analiz:** Fotoğraf yükleme veya rastgele örnek seçimi, renk paleti, 9 özellik kartı, Top-3 olasılıklar ve JSON dışa aktarım.
- **Görüntü İşleme:** Orijinal, maske, segmentasyon, Canny/Sobel ve 4-yönlü Gabor görselleri + sayısal doku metrikleri.
- **Veri Seti & Metrikler:** 125.755 görsellik veri seti dağılımı, 8 görev test tablosu, eğitim grafikleri ve örnek galeri.
- **Toplu Analiz:** Çoklu fotoğraf yükleme ve sonuçları CSV olarak indirme.
