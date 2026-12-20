"""
Kıyafet Özellik Analiz Sistemi - Birim ve Entegrasyon Testleri (pytest)
"""
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch
from PIL import Image, ImageDraw

# Proje kök dizinini Python yoluna ekle
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import SUPERVISED_TASKS


def make_sample_red_tshirt(size=256):
    """Testler için beyaz arka plan üzerinde kırmızı çizgili basit tişört görseli üretir."""
    img = Image.new("RGB", (size, size), color=(252, 252, 252))
    draw = ImageDraw.Draw(img)

    red = (205, 32, 42)
    stripe = (242, 165, 165)

    # Gövde ve kısa kollar
    draw.rectangle([32, 56, 82, 122], fill=red)
    draw.rectangle([174, 56, 224, 122], fill=red)
    draw.rectangle([72, 44, 184, 218], fill=red)

    # Yatay çizgiler
    for y in range(60, 212, 16):
        x0 = 36 if y < 118 else 76
        x1 = 220 if y < 118 else 180
        draw.rectangle([x0, y, x1, y + 3], fill=stripe)

    # Yaka oyuğu
    draw.ellipse([104, 32, 152, 64], fill=(252, 252, 252))
    return img


def test_opencv_pipeline():
    """OpenCV segmentasyon, baskın renk ve doku analizini test eder."""
    from src.image_processing import run_cv_pipeline

    img = make_sample_red_tshirt()
    result = run_cv_pipeline(img)

    for key in ("dominant_colors", "primary_color_tr", "texture_metrics", "foreground_ratio", "visuals"):
        assert key in result

    # Ön plan oranı makul aralıkta olmalı
    fg = float(result["foreground_ratio"])
    assert 5.0 < fg < 95.0

    # Baskın renk kırmızı/bordo olarak tespit edilmeli
    colors = result["dominant_colors"]
    assert len(colors) >= 1
    names = [c["name_tr"] for c in colors]
    assert result["primary_color_tr"] in {"Kırmızı", "Bordo"} or "Kırmızı" in names

    # Doku metrikleri
    tex = result["texture_metrics"]
    assert float(tex["edge_density"]) > 0.0
    assert float(tex["texture_complexity"]) >= 0.0
    assert len(tex["cv_texture_hint_tr"]) > 0
    for orient in ("horizontal", "diagonal_45", "vertical", "diagonal_135"):
        assert float(tex["gabor_orientations"][orient]) >= 0.0

    # 5 görsel çıktının tamamı PIL.Image olmalı
    for v_key in ("mask_image", "segmented_image", "edge_image", "gabor_image", "palette_image"):
        assert isinstance(result["visuals"][v_key], Image.Image)


def test_multitask_fashion_net():
    """MultiTaskFashionNet toplu ve tekil (batch_size=1) ileri yayılım testi."""
    from src.model import MultiTaskFashionNet

    task_classes = {
        "articleType": 14,
        "baseColour": 12,
        "season": 4,
        "usage": 5,
        "gender": 5,
    }
    model = MultiTaskFashionNet(512, task_classes)

    # Toplu (batch=8) kontrol
    model.train()
    out_batch = model(torch.randn(8, 512))
    for task, n_cls in task_classes.items():
        assert out_batch[task].shape == (8, n_cls)
        assert torch.isfinite(out_batch[task]).all()

    # Tekil (batch=1) kontrol
    model.eval()
    with torch.no_grad():
        out_single = model(torch.randn(1, 512))
    for task, n_cls in task_classes.items():
        assert out_single[task].shape == (1, n_cls)
        probs = torch.softmax(out_single[task], dim=-1)
        assert torch.isclose(probs.sum(), torch.tensor(1.0), atol=1e-4)


def test_label_encoders_and_dataset():
    """Etiket kodlayıcıları ve FashionEmbeddingDataset sınıfını test eder."""
    from src.dataset import FashionEmbeddingDataset, build_label_encoders, encode_labels

    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "articleType": ["Tshirts", "Shirts", "Jeans", "Tshirts", "Jackets", "Sweaters"],
            "baseColour": ["Red", "Blue", "Black", "White", "Black", "Red"],
            "season": ["Summer", "Spring", "Winter", "Summer", "Winter", "Fall"],
            "usage": ["Casual", "Formal", "Casual", "Sports", "Casual", "Casual"],
            "gender": ["Men", "Men", "Women", "Unisex", "Men", "Women"],
        }
    )

    encoders = build_label_encoders(df)
    for task in SUPERVISED_TASKS:
        assert task in encoders and len(encoders[task]) > 0

    embeddings = torch.randn(len(df), 512)
    labels = encode_labels(df, encoders)
    dataset = FashionEmbeddingDataset(embeddings, labels)

    assert len(dataset) == len(df)
    emb, sample_labels = dataset[0]
    assert emb.shape == (512,)
    for task in SUPERVISED_TASKS:
        assert int(sample_labels[task]) >= 0


def test_hybrid_analyzer_end_to_end():
    """OpenCV + FashionCLIP + MultiTaskFashionNet uçtan uca analiz testi."""
    from src.model import HybridFashionAnalyzer

    try:
        analyzer = HybridFashionAnalyzer(load_supervised=True)
    except Exception as exc:
        pytest.skip(f"FashionCLIP yüklenemedi (çevrimdışı ortam olabilir): {exc}")

    result = analyzer.analyze(make_sample_red_tshirt())

    for key in (
        "summary_tr",
        "tags_tr",
        "headline_attributes",
        "supervised_loaded",
        "supervised_predictions",
        "zero_shot_attributes",
        "cv_analysis",
    ):
        assert key in result

    assert len(result["summary_tr"]) > 0
    assert len(result["tags_tr"]) > 0

    expected_attrs = {
        "kategori",
        "renk",
        "kol_boyu",
        "desen",
        "kumas",
        "yaka",
        "kalip",
        "mevsim",
        "kullanim",
        "cinsiyet",
    }
    assert expected_attrs.issubset(result["headline_attributes"].keys())
    assert len(result["zero_shot_attributes"]) > 0
