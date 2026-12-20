# 👕 Kıyafet Özellik Analiz Sistemi

**Görüntü İşleme Bitirme Projesi** — Klasik görüntü işleme (**OpenCV**) yöntemleri ile derin öğrenme (**FashionCLIP + Çoklu-Görev Sinir Ağı**) modellerini birleştiren hibrit kıyafet analiz uygulaması.

Sistem, verilen bir kıyafet fotoğrafından **9 temel özelliği** (kategori, renk, kol boyu, desen, kumaş, yaka tipi, kalıp, kullanım alanı, cinsiyet) çıkarır, baskın renk paletini hesaplar ve tüm görüntü işleme adımlarını **Streamlit** arayüzünde görselleştirir.

---

## 🎯 Projenin Amacı

Tek bir kıyafet görüntüsü üzerinden hem klasik görüntü işleme algoritmalarını (segmentasyon, renk uzayı dönüşümü, kenar ve doku analizi) hem de modern derin öğrenme modellerini (CLIP + çoklu-görev sınıflandırma) birlikte kullanarak kapsamlı, açıklanabilir ve Türkçe çıktı üreten bir giysi analiz sistemi geliştirmektir.

---

## 🏗️ Sistem Mimarisi

Proje iki ana analiz katmanını birleştirir:

1. **Klasik Görüntü İşleme Katmanı (`src/image_processing.py`)**
   - **GrabCut & CIELAB Segmentasyon:** Arka planı temizleyerek sadece giysi piksellerini ayırır.
   - **CIELAB K-Means Renk Paleti:** Maskelenmiş giysi piksellerinden algısal olarak doğru baskın renkleri (Türkçe renk adı, HEX, RGB ve yüzde) çıkarır.
   - **Canny Kenar & Sobel Gradyan Analizi:** Kumaş üzerindeki kenar yoğunluğunu ve doku karmaşıklığını hesaplar.
   - **4-Yönlü Gabor Filtre Bankası (0°, 45°, 90°, 135°):** Çizgili, kareli/ekose veya düz kumaş dokularını yönlü filtre enerjileri üzerinden analiz eder.

2. **Derin Öğrenme Katmanı (`src/model.py`)**
   - **FashionCLIP (`patrickjohncyh/fashion-clip`):** 512 boyutlu görsel gömme (embedding) vektörü üretir ve sıfır-atışlı (*Zero-Shot*) metin-görüntü benzerliği ile ince detayları (kol boyu, desen, kumaş, yaka, kalıp) tahmin eder.
   - **MultiTaskFashionNet:** FashionCLIP gömme vektörü (512-dim) + OpenCV HSV/Lab renk histogramını (48-dim) birleştiren 560 boyutlu hibrit vektör üzerinde eğitilen çoklu-görevli sinir ağıdır. Yerel eğitimde 5 temel başlık (*Kategori, Renk, Mevsim, Kullanım, Cinsiyet*), isteğe bağlı Colab A100 eğitiminde ise 8 başlık (*+ Kol Boyu, Desen, Kumaş*) ile çalışır.

---

## 📊 Veri Seti ve Model Sonuçları

- **4 Birleştirilmiş HD Veri Seti (Toplam 125.755 Görsel — Eğitim: 108.149 / Doğrulama: 8.803 / Test: 8.803):**
  - `Marqo/deepfashion-inshop` (46.247 gerçek mankenli görsel)
  - `benitomartin/fashion-product-images-small-384x512` (35.598 HD e-ticaret görseli)
  - `detection-datasets/fashionpedia` (32.000 gerçek sokak/moda HD kıyafet kırpımı)
  - `tomytjandra/h-and-m-fashion-caption-12k` (11.910 Ultra-HD H&M görseli)
- **Eğitim Yöntemi:** NVIDIA A100 GPU üzerinde 2 aşamalı **Full End-to-End Fine-Tuning** (4 Epoch Warmup + 25 Epoch 12-Blok ViT Fine-Tuning, BF16, Data Augmentation, 560-dim Hibrit Füzyon, 2× TTA).

### Final A100 8-Başlıklı Model Test Sonuçları (`N = 8.803`, 2× TTA)

| Görev | Test Örnek Sayısı | Test Doğruluğu (%) | Macro-F1 (%) |
| :--- | :---: | :---: | :---: |
| **Cinsiyet (`gender`)** | 5.721 | **%97.95** | **%90.41** |
| **Kol Boyu (`sleeve_length`)** | 2.755 | **%95.64** | **%92.41** |
| **Kullanım Alanı (`usage`)** | 2.513 | **%94.35** | %60.39 |
| **Desen (`pattern`)** | 2.139 | **%91.91** | **%89.45** |
| **Kumaş / Materyal (`fabric`)** | 3.319 | **%89.39** | **%79.04** |
| **Kategori — 32 Sınıf (`articleType`)** | 8.803 | **%86.13** | **%87.39** |
| **Mevsim (`season`)** | 2.514 | **%82.18** | %68.74 |
| **Ana Renk — 16 Sınıf (`baseColour`)** | 5.966 | **%81.65** | **%77.60** |
| **8 Görev Ortalaması** | — | **%89.90** | **%80.68** |

---

## 📁 Proje Klasör Yapısı

```text
├── app.py                  # 4 sekmeli Streamlit web arayüzü
├── config.py               # Yollar, hiperparametreler, Türkçe çeviriler ve promptlar
├── colab_finetune.ipynb    # A100 GPU 4-Veri Setli Full End-to-End Fine-Tuning defteri
├── requirements.txt        # Python bağımlılıkları
├── scripts/
│   └── download_dataset.py # Veri seti indirme ve train/val/test bölme betiği
├── src/
│   ├── image_processing.py # OpenCV pipeline (GrabCut, CIELAB K-Means, Canny/Sobel, Gabor)
│   ├── dataset.py          # Etiket kodlayıcılar ve PyTorch Dataset sınıfı
│   ├── model.py            # MultiTaskFashionNet ve HybridFashionAnalyzer
│   ├── train.py            # Öznitelik çıkarımı ve çoklu-görev model eğitimi
│   └── evaluate.py         # Test değerlendirme ve matplotlib grafikleri
├── tests/
│   └── test_pipeline.py    # Pytest birim ve uçtan uca testler
├── data/fashion_dataset/   # Görseller ve CSV dosyaları
└── models/                 # Eğitilmiş ağırlıklar, metrikler ve grafikler
```

---

## 🚀 Kurulum ve Çalıştırma

### 1. Sanal Ortam ve Paket Kurulumu

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Veri Setini İndirme

```bash
python scripts/download_dataset.py
```

### 3. Modeli Eğitme ve Değerlendirme

```bash
python -m src.train
python -m src.evaluate
```

### 4. Web Arayüzünü Başlatma

```bash
streamlit run app.py
```

Arayüzde 4 sekme yer alır:
- **Tekil Analiz:** Görsel yükleme veya veri setinden rastgele seçim, renk paleti, 10 özellik kartı, Top-3 olasılıklar ve JSON indirme.
- **Görüntü İşleme:** Orijinal, maske, segmentasyon, Canny/Sobel ve Gabor görselleri ile sayısal doku metrikleri.
- **Veri Seti & Metrikler:** Veri seti istatistikleri, görev bazlı test tablosu, eğitim grafikleri ve 12 görsellik örnek galeri.
- **Toplu Analiz:** Çoklu fotoğraf yükleme, toplu sonuç tablosu ve CSV dışa aktarım.

### 5. Testleri Çalıştırma

```bash
pytest tests/test_pipeline.py -v
```
