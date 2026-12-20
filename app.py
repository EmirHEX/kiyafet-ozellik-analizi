"""
Kıyafet Özellik Analiz Sistemi - Streamlit Web Arayüzü
Görüntü İşleme Bitirme Projesi (OpenCV + FashionCLIP + MultiTaskFashionNet)
"""
import hashlib
import io
import json
import random
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from config import (
    ARTICLE_TYPE_TR,
    COLOR_TR,
    GENDER_TR,
    IMAGES_DIR,
    METADATA_CSV,
    MODEL_CHECKPOINT_PATH,
    PLOTS_DIR,
    PRETRAINED_MODEL_NAME,
    SEASON_TR,
    TEST_CSV,
    TRAIN_CSV,
    TRAINING_METRICS_PATH,
    USAGE_TR,
    VAL_CSV,
)

# ---------------------------------------------------------------------------
# Sayfa Ayarları ve Basit Stil
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Kıyafet Özellik Analiz Sistemi",
    page_icon="👕",
    layout="wide",
)

st.markdown(
    """
    <style>
    .summary-box {
        background: #eef2ff;
        border-left: 5px solid #4f46e5;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.9rem;
    }
    .badge {
        display: inline-block;
        background: #e0e7ff;
        color: #3730a3;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 600;
        margin: 0.2rem 0.3rem 0.2rem 0;
    }
    .swatch {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.4rem 0.6rem;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        margin-bottom: 0.35rem;
        background: #ffffff;
    }
    .swatch-dot {
        display: inline-block;
        width: 18px;
        height: 18px;
        border-radius: 50%;
        border: 1px solid #94a3b8;
        margin-right: 8px;
        vertical-align: middle;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Hem 5 başlıklı yerel model hem 8 başlıklı Colab A100 modeli için Türkçe görev adları
TASK_TITLES_TR = {
    "articleType": "Kıyafet Kategorisi",
    "baseColour": "Ana Renk",
    "season": "Mevsim",
    "usage": "Kullanım Alanı",
    "gender": "Cinsiyet",
    "sleeve_length": "Kol Boyu",
    "pattern": "Desen",
    "fabric": "Kumaş / Materyal",
}

HEADLINE_LABELS_TR = [
    ("kategori", "Kategori"),
    ("renk", "Renk"),
    ("kol_boyu", "Kol Boyu"),
    ("desen", "Desen"),
    ("kumas", "Kumaş / Materyal"),
    ("yaka", "Yaka Tipi"),
    ("kalip", "Kalıp / Kesim"),
    ("kullanim", "Kullanım Alanı"),
    ("cinsiyet", "Cinsiyet"),
]


# ---------------------------------------------------------------------------
# Yardımcı Fonksiyonlar
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Modeller yükleniyor (FashionCLIP + MultiTaskFashionNet)...")
def load_analyzer():
    from src.model import HybridFashionAnalyzer

    return HybridFashionAnalyzer(load_supervised=True)


@st.cache_data(show_spinner=False)
def load_metadata():
    if METADATA_CSV.exists():
        return pd.read_csv(METADATA_CSV)
    return None


@st.cache_data(show_spinner=False)
def list_dataset_images():
    if not IMAGES_DIR.exists():
        return []
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    return sorted(p for p in IMAGES_DIR.iterdir() if p.is_file() and p.suffix.lower() in exts)


def load_training_metrics():
    if TRAINING_METRICS_PATH.exists():
        with open(TRAINING_METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def translate_meta(col, val):
    text = str(val)
    maps = {
        "articleType": ARTICLE_TYPE_TR,
        "baseColour": COLOR_TR,
        "season": SEASON_TR,
        "usage": USAGE_TR,
        "gender": GENDER_TR,
    }
    return maps.get(col, {}).get(text, text)


def analyze_cached(analyzer, pil_img):
    """Aynı görseli tekrar analiz etmemek için session_state önbelleği kullanır."""
    cache = st.session_state.setdefault("analysis_cache", {})
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    key = hashlib.md5(buf.getvalue()).hexdigest()
    if key not in cache:
        cache[key] = analyzer.analyze(pil_img)
    return cache[key]


def make_json_exportable(result):
    """JSON indirme için PIL görsellerini çıkarır."""
    cv = result.get("cv_analysis", {})
    return {
        "summary_tr": result.get("summary_tr", ""),
        "tags_tr": result.get("tags_tr", []),
        "headline_attributes": result.get("headline_attributes", {}),
        "supervised_loaded": result.get("supervised_loaded", False),
        "supervised_predictions": result.get("supervised_predictions", {}),
        "zero_shot_attributes": result.get("zero_shot_attributes", {}),
        "cv_analysis": {
            "dominant_colors": cv.get("dominant_colors", []),
            "primary_color_tr": cv.get("primary_color_tr", ""),
            "texture_metrics": cv.get("texture_metrics", {}),
            "foreground_ratio": cv.get("foreground_ratio", 0.0),
        },
    }


def to_percent(val):
    v = float(val)
    return v * 100.0 if v <= 1.0 else v


# ---------------------------------------------------------------------------
# Başlangıç Yüklemeleri
# ---------------------------------------------------------------------------
analyzer = None
analyzer_error = None
try:
    analyzer = load_analyzer()
except Exception as exc:
    analyzer_error = str(exc)

metadata_df = load_metadata()
dataset_images = list_dataset_images()
training_metrics = load_training_metrics()

st.session_state.setdefault("selected_sample", None)
st.session_state.setdefault("active_image", None)
st.session_state.setdefault("active_result", None)
st.session_state.setdefault("gallery_seed", 42)


# ---------------------------------------------------------------------------
# Yan Menü (Sidebar)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("👕 Kıyafet Analiz")
    st.caption("OpenCV + FashionCLIP + MultiTaskFashionNet")

    st.subheader("Sistem Durumu")
    sup_ok = bool(analyzer and getattr(analyzer, "supervised_loaded", MODEL_CHECKPOINT_PATH.exists()))
    ds_stats_sb = (training_metrics or {}).get("dataset_stats", {})
    if ds_stats_sb.get("total"):
        ds_text = f"{int(ds_stats_sb['total']):,} HD görsel"
    elif metadata_df is not None:
        ds_text = f"{len(metadata_df):,} görsel"
    else:
        ds_text = f"{len(dataset_images):,} dosya"
    st.write(f"- **FashionCLIP:** {'Aktif' if analyzer else 'Hata'}")
    st.write(f"- **MultiTaskFashionNet:** {'Aktif' if sup_ok else 'Eğitilmedi'}")
    st.write("- **OpenCV Pipeline:** Aktif")
    st.write(f"- **Eğitim Veri Seti:** {ds_text}")

    st.divider()
    st.subheader("Örnek Seçici")

    if dataset_images:
        if st.button("🎲 Rastgele Kıyafet Seç", use_container_width=True, type="primary"):
            st.session_state["selected_sample"] = str(random.choice(dataset_images))

        meta_map = {}
        if metadata_df is not None and "id" in metadata_df.columns:
            for row in metadata_df.to_dict(orient="records"):
                meta_map[str(row["id"])] = row

        label_to_path = {}
        for p in dataset_images[:200]:
            if p.stem in meta_map:
                r = meta_map[p.stem]
                art = translate_meta("articleType", r.get("articleType", ""))
                col = translate_meta("baseColour", r.get("baseColour", ""))
                label = f"{p.stem} - {art} ({col})"
            else:
                label = p.name
            label_to_path[label] = p

        chosen = st.selectbox("Veri setinden seç:", ["— Seçiniz —"] + list(label_to_path.keys()))
        if chosen != "— Seçiniz —":
            st.session_state["selected_sample"] = str(label_to_path[chosen])

        if st.session_state["selected_sample"]:
            if st.button("Seçimi Temizle", use_container_width=True):
                st.session_state["selected_sample"] = None
                st.session_state["active_image"] = None
                st.session_state["active_result"] = None
                st.rerun()
    else:
        st.info("Veri seti bulunamadı. `python download_dataset.py` ile indirebilirsiniz.")

    st.divider()
    st.caption(f"Model: `{PRETRAINED_MODEL_NAME}`")


# ---------------------------------------------------------------------------
# Ana Başlık ve Sekmeler
# ---------------------------------------------------------------------------
st.title("👕 Kıyafet Özellik Analiz Sistemi")
st.caption("Klasik Görüntü İşleme (OpenCV) ve Derin Öğrenme (FashionCLIP + Çoklu-Görev MLP) Hibrit Analizi")

if analyzer_error:
    st.error(f"Model yüklenirken hata oluştu: {analyzer_error}")

tab1, tab2, tab3, tab4 = st.tabs(
    ["🔍 Tekil Analiz", "🖼️ Görüntü İşleme", "📊 Veri Seti & Metrikler", "📦 Toplu Analiz"]
)


# ===========================================================================
# TAB 1: TEKİL ANALİZ
# ===========================================================================
with tab1:
    c_up, c_rnd = st.columns([3, 1], vertical_alignment="bottom")
    with c_up:
        uploaded = st.file_uploader("Kıyafet görseli yükleyin (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"])
    with c_rnd:
        if dataset_images and st.button("🎲 Rastgele Örnek", use_container_width=True):
            st.session_state["selected_sample"] = str(random.choice(dataset_images))

    current_img, current_name = None, None
    if uploaded is not None:
        current_img = Image.open(uploaded).convert("RGB")
        current_name = uploaded.name
    elif st.session_state["selected_sample"]:
        sample_path = Path(st.session_state["selected_sample"])
        if sample_path.exists():
            current_img = Image.open(sample_path).convert("RGB")
            current_name = sample_path.name

    if current_img is not None and analyzer is not None:
        with st.spinner("Kıyafet analiz ediliyor..."):
            result = analyze_cached(analyzer, current_img)

        st.session_state["active_image"] = current_img
        st.session_state["active_result"] = result

        col_left, col_right = st.columns([1, 1.3], gap="large")

        with col_left:
            st.image(current_img, caption=current_name or "Yüklenen Görsel", use_container_width=True)

            cv_data = result.get("cv_analysis", {})
            palette_img = cv_data.get("visuals", {}).get("palette_image")
            st.subheader("🎨 Baskın Renkler (CIELAB K-Means)")
            if palette_img is not None:
                st.image(palette_img, use_container_width=True)

            for c in cv_data.get("dominant_colors", []):
                hex_code = c.get("hex", "#888888")
                rgb = c.get("rgb", [0, 0, 0])
                pct = to_percent(c.get("percentage", 0.0))
                name_tr = c.get("name_tr", "Bilinmiyor")
                st.markdown(
                    f'<div class="swatch">'
                    f'<span><span class="swatch-dot" style="background:{hex_code};"></span>'
                    f'<b>{name_tr}</b> <small>({hex_code.upper()} | RGB {rgb[0]},{rgb[1]},{rgb[2]})</small></span>'
                    f'<b>%{pct:.1f}</b></div>',
                    unsafe_allow_html=True,
                )

            json_bytes = json.dumps(make_json_exportable(result), ensure_ascii=False, indent=2).encode("utf-8")
            stem = Path(current_name).stem if current_name else "kiyafet_analiz"
            st.download_button(
                "⬇️ Sonucu JSON Olarak İndir",
                data=json_bytes,
                file_name=f"{stem}_analiz.json",
                mime="application/json",
                use_container_width=True,
            )

        with col_right:
            summary_tr = result.get("summary_tr", "Analiz tamamlandı.")
            st.markdown(
                f'<div class="summary-box"><small><b>OTOMATİK ÖZET</b></small><br><span style="font-size:1.15rem;font-weight:700;">{summary_tr}</span></div>',
                unsafe_allow_html=True,
            )

            tags = result.get("tags_tr", [])
            if tags:
                badges_html = "".join(f'<span class="badge">{tag}</span>' for tag in tags)
                st.markdown(badges_html, unsafe_allow_html=True)

            st.subheader("📋 Çıkarılan Özellikler")
            headline = result.get("headline_attributes", {})
            g1, g2 = st.columns(2)
            for i, (key, title) in enumerate(HEADLINE_LABELS_TR):
                target = g1 if i % 2 == 0 else g2
                target.metric(label=title, value=headline.get(key, "—"))

            with st.expander("🧠 Detaylı Model Olasılıkları (Top-3)", expanded=False):
                st.markdown("##### MultiTaskFashionNet (Denetimli)")
                sup_preds = result.get("supervised_predictions", {})
                if result.get("supervised_loaded") and sup_preds:
                    visible_sup = [(t, p) for t, p in sup_preds.items() if t != "season"]
                    s_cols = st.columns(2)
                    for i, (task, pred) in enumerate(visible_sup):
                        with s_cols[i % 2]:
                            st.markdown(f"**{TASK_TITLES_TR.get(task, task)}**")
                            for item in pred.get("top_k", [])[:3]:
                                lbl = item.get("label_tr") or item.get("label_en", "")
                                conf = max(0.0, min(1.0, float(item.get("confidence", 0.0))))
                                st.progress(conf, text=f"{lbl} — %{conf * 100:.1f}")
                else:
                    st.info("Denetimli model henüz eğitilmedi (`python -m src.train`).")

                st.divider()
                st.markdown("##### FashionCLIP (Zero-Shot)")
                zs_attrs = result.get("zero_shot_attributes", {})
                if zs_attrs:
                    z_cols = st.columns(2)
                    for i, (attr_key, attr_data) in enumerate(zs_attrs.items()):
                        with z_cols[i % 2]:
                            st.markdown(f"**{attr_data.get('title_tr', attr_key)}**")
                            for item in attr_data.get("top_k", [])[:3]:
                                conf = max(0.0, min(1.0, float(item.get("confidence", 0.0))))
                                st.progress(conf, text=f"{item.get('label', '')} — %{conf * 100:.1f}")
    elif current_img is None:
        st.info("Analize başlamak için yukarıdan bir kıyafet görseli yükleyin veya sol menüden örnek seçin.")


# ===========================================================================
# TAB 2: GÖRÜNTÜ İŞLEME (OPENCV)
# ===========================================================================
with tab2:
    st.subheader("🖼️ Klasik Görüntü İşleme Aşamaları (OpenCV)")
    active_img = st.session_state["active_image"]
    active_res = st.session_state["active_result"]

    if active_img is None or active_res is None:
        st.info("Önce **Tekil Analiz** sekmesinden bir görsel analiz edin.")
    else:
        cv_info = active_res.get("cv_analysis", {})
        visuals = cv_info.get("visuals", {})
        tex = cv_info.get("texture_metrics", {})

        c1, c2, c3 = st.columns(3)
        c1.image(active_img, caption="1. Orijinal Görüntü", use_container_width=True)
        if visuals.get("mask_image") is not None:
            c2.image(visuals["mask_image"], caption="2. Ön Plan Maskesi (GrabCut / CIELAB)", use_container_width=True)
        if visuals.get("segmented_image") is not None:
            c3.image(visuals["segmented_image"], caption="3. Segmentasyon Çıktısı", use_container_width=True)

        c4, c5 = st.columns(2)
        if visuals.get("edge_image") is not None:
            c4.image(visuals["edge_image"], caption="4. Canny Kenar & Sobel Gradyan Haritası", use_container_width=True)
        if visuals.get("gabor_image") is not None:
            c5.image(visuals["gabor_image"], caption="5. 4-Yönlü Gabor Filtre Enerji Haritası", use_container_width=True)

        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Ön Plan Oranı", f"%{to_percent(cv_info.get('foreground_ratio', 0.0)):.1f}")
        m2.metric("Kenar Yoğunluğu", f"%{to_percent(tex.get('edge_density', 0.0)):.2f}")
        m3.metric("Doku Karmaşıklığı", f"{float(tex.get('texture_complexity', 0.0)):.2f}")
        m4.metric("Yönlülük Anizotropisi", f"{float(tex.get('orientation_anisotropy', 0.0)):.3f}")

        st.write(
            f"**OpenCV Doku Yorumu:** {tex.get('cv_texture_hint_tr', '—')}  |  "
            f"**OpenCV Birincil Renk:** {cv_info.get('primary_color_tr', '—')}"
        )

        gabor = tex.get("gabor_orientations", {})
        if gabor:
            st.subheader("📈 4-Yönlü Gabor Enerji Dağılımı")
            gabor_df = pd.DataFrame(
                {
                    "Enerji": [
                        float(gabor.get("horizontal", 0.0)),
                        float(gabor.get("diagonal_45", 0.0)),
                        float(gabor.get("vertical", 0.0)),
                        float(gabor.get("diagonal_135", 0.0)),
                    ]
                },
                index=["Yatay (0°)", "Diyagonal (45°)", "Dikey (90°)", "Diyagonal (135°)"],
            )
            st.bar_chart(gabor_df)


# ===========================================================================
# TAB 3: VERİ SETİ & METRİKLER
# ===========================================================================
with tab3:
    st.subheader("📊 Veri Seti İstatistikleri")
    metrics = training_metrics
    ds_stats = (metrics or {}).get("dataset_stats", {})
    class_dist = (metrics or {}).get("class_distribution", {})

    if ds_stats.get("total"):
        art_dist = class_dist.get("articleType", {})
        n_cats = len(art_dist) if art_dist else (metadata_df["articleType"].nunique() if metadata_df is not None else 0)

        d1, d2, d3, d4, d5 = st.columns(5)
        d1.metric("Toplam Görsel", f"{int(ds_stats['total']):,}")
        d2.metric("Eğitim (Train)", f"{int(ds_stats.get('train', 0)):,}")
        d3.metric("Doğrulama (Val)", f"{int(ds_stats.get('val', 0)):,}")
        d4.metric("Test", f"{int(ds_stats.get('test', 0)):,}")
        d5.metric("Kategori", f"{n_cats}")

        if ds_stats.get("training_mode"):
            st.caption(f"Eğitim Modu: **{ds_stats['training_mode']}**")

        sources = ds_stats.get("sources")
        if isinstance(sources, dict) and sources:
            src_labels = {
                "deepfashion_inshop": "DeepFashion In-Shop",
                "fashion_product_hd": "Fashion Product HD (384x512)",
                "fashionpedia_hd": "Fashionpedia Sokak/Moda HD",
                "hm_12k": "H&M Ultra-HD 12K",
            }
            src_text = " • ".join(f"**{src_labels.get(k, k)}:** {int(v):,}" for k, v in sources.items())
            st.info(f"Birleştirilen Veri Kaynakları — {src_text}")

        if art_dist:
            sorted_art = sorted(art_dist.items(), key=lambda x: x[1], reverse=True)
            cat_df = pd.DataFrame(
                {"Görsel Sayısı": [v for _, v in sorted_art]},
                index=[ARTICLE_TYPE_TR.get(k, k) for k, _ in sorted_art],
            )
            st.bar_chart(cat_df)
    elif metadata_df is not None:
        n_train = len(pd.read_csv(TRAIN_CSV)) if TRAIN_CSV.exists() else 0
        n_val = len(pd.read_csv(VAL_CSV)) if VAL_CSV.exists() else 0
        n_test = len(pd.read_csv(TEST_CSV)) if TEST_CSV.exists() else 0
        n_cats = metadata_df["articleType"].nunique() if "articleType" in metadata_df.columns else 0

        d1, d2, d3, d4, d5 = st.columns(5)
        d1.metric("Toplam Görsel", f"{len(metadata_df):,}")
        d2.metric("Eğitim (Train)", f"{n_train:,}" if n_train else "—")
        d3.metric("Doğrulama (Val)", f"{n_val:,}" if n_val else "—")
        d4.metric("Test", f"{n_test:,}" if n_test else "—")
        d5.metric("Kategori", f"{n_cats}")

        if "articleType" in metadata_df.columns:
            counts = metadata_df["articleType"].value_counts()
            cat_df = pd.DataFrame(
                {"Görsel Sayısı": counts.values},
                index=[ARTICLE_TYPE_TR.get(k, k) for k in counts.index],
            )
            st.bar_chart(cat_df)
    else:
        st.info("`data/fashion_dataset/metadata.csv` bulunamadı (`python scripts/download_dataset.py`).")

    st.divider()
    st.subheader("🎯 Test Performansı (Accuracy & Macro-F1)")
    if metrics:
        test_sec = metrics.get("test_metrics") or metrics.get("test") or metrics.get("tasks") or {}
        rows = []
        for task_name, info in test_sec.items():
            if not isinstance(info, dict):
                continue
            acc = to_percent(info.get("accuracy", info.get("acc", 0.0)))
            f1 = to_percent(info.get("macro_f1", info.get("f1_macro", info.get("f1", 0.0))))
            rows.append(
                {
                    "Görev": TASK_TITLES_TR.get(task_name, task_name),
                    "Teknik Ad": task_name,
                    "Test Doğruluğu (%)": round(acc, 2),
                    "Macro-F1 (%)": round(f1, 2),
                }
            )

        if rows:
            cols = st.columns(min(4, len(rows)))
            for i, r in enumerate(rows):
                cols[i % len(cols)].metric(
                    label=r["Görev"],
                    value=f"%{r['Test Doğruluğu (%)']:.1f}",
                    delta=f"F1: %{r['Macro-F1 (%)']:.1f}",
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            mean_acc = sum(r["Test Doğruluğu (%)"] for r in rows) / len(rows)
            mean_f1 = sum(r["Macro-F1 (%)"] for r in rows) / len(rows)
            st.caption(f"Ortalama Test Doğruluğu ({len(rows)} Görev): **%{mean_acc:.2f}** | Ortalama Macro-F1: **%{mean_f1:.2f}**")
    else:
        st.info("`models/training_metrics.json` bulunamadı (`python -m src.train` ve `python -m src.evaluate`).")

    plot_files = [
        ("loss_accuracy_curves.png", "Eğitim & Doğrulama Kayıp / Doğruluk Eğrileri"),
        ("task_f1_comparison.png", "Görev Bazlı Doğruluk ve Macro-F1 Karşılaştırması"),
        ("article_confusion_matrix.png", "Kıyafet Kategorisi Karışıklık Matrisi"),
    ]
    existing_plots = [(PLOTS_DIR / f, title) for f, title in plot_files if (PLOTS_DIR / f).exists()]
    if existing_plots:
        st.subheader("📈 Eğitim ve Değerlendirme Grafikleri")
        p_cols = st.columns(2)
        for i, (path, title) in enumerate(existing_plots):
            with p_cols[i % 2]:
                st.markdown(f"**{title}**")
                st.image(str(path), use_container_width=True)

    st.divider()
    st.subheader("🖼️ Veri Seti Örnek Galerisi (12 Görsel)")
    if metadata_df is not None and dataset_images:
        if st.button("🔄 Galeriyi Yenile"):
            st.session_state["gallery_seed"] = random.randint(1, 100000)

        img_by_stem = {p.stem: p for p in dataset_images}
        valid_rows = [
            {**row, "_path": img_by_stem[str(row["id"])]}
            for row in metadata_df.to_dict(orient="records")
            if str(row.get("id", "")) in img_by_stem
        ]
        rng = random.Random(st.session_state["gallery_seed"])
        samples = rng.sample(valid_rows, min(12, len(valid_rows)))

        for start in range(0, len(samples), 4):
            g_cols = st.columns(4)
            for col_i, item in enumerate(samples[start : start + 4]):
                with g_cols[col_i]:
                    img = Image.open(item["_path"]).convert("RGB")
                    art = translate_meta("articleType", item.get("articleType", ""))
                    col_tr = translate_meta("baseColour", item.get("baseColour", ""))
                    sea = translate_meta("season", item.get("season", ""))
                    st.image(img, use_container_width=True)
                    st.caption(f"**{art}** • {col_tr} ({sea})")
    else:
        st.caption("Veri seti indirildiğinde burada 12 örnek görsel listelenir.")


# ===========================================================================
# TAB 4: TOPLU ANALİZ
# ===========================================================================
with tab4:
    st.subheader("📦 Toplu Kıyafet Analizi")
    batch_files = st.file_uploader(
        "Birden fazla kıyafet görseli seçin",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="batch_uploader",
    )

    if batch_files and analyzer is not None:
        st.write(f"Seçilen görsel sayısı: **{len(batch_files)}**")
        if st.button("🚀 Toplu Analizi Başlat", type="primary"):
            bar = st.progress(0, text="Analiz başlıyor...")
            records = []
            for i, bf in enumerate(batch_files):
                bar.progress(i / len(batch_files), text=f"Analiz ediliyor ({i + 1}/{len(batch_files)}): {bf.name}")
                img = Image.open(bf).convert("RGB")
                res = analyze_cached(analyzer, img)
                hl = res.get("headline_attributes", {})
                records.append(
                    {
                        "Dosya": bf.name,
                        "Kategori": hl.get("kategori", "—"),
                        "Renk": hl.get("renk", "—"),
                        "Kol Boyu": hl.get("kol_boyu", "—"),
                        "Desen": hl.get("desen", "—"),
                        "Kumaş": hl.get("kumas", "—"),
                        "Yaka": hl.get("yaka", "—"),
                        "Kullanım": hl.get("kullanim", "—"),
                        "Özet": res.get("summary_tr", ""),
                    }
                )
            bar.progress(1.0, text=f"Tamamlandı! {len(batch_files)} görsel analiz edildi.")
            st.session_state["batch_df"] = pd.DataFrame(records)

    if "batch_df" in st.session_state and not st.session_state["batch_df"].empty:
        df = st.session_state["batch_df"]
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Sonuçları CSV Olarak İndir",
            data=df.to_csv(index=False).encode("utf-8-sig"),
            file_name="toplu_kiyafet_analizi.csv",
            mime="text/csv",
            use_container_width=True,
        )
