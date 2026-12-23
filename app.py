"""Kıyafet Özellik Analiz Sistemi — 4 Sekmeli Streamlit Web Arayüzü."""

import hashlib
import io
import json
import random
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from config import (
    ARTICLE_TYPE_TR, COLOR_TR, IMAGES_DIR, METADATA_CSV, MODEL_CHECKPOINT_PATH,
    PLOTS_DIR, PRETRAINED_MODEL_NAME, SEASON_TR, TEST_CSV, TRAIN_CSV, TRAINING_METRICS_PATH, VAL_CSV,
)

st.set_page_config(page_title="Kıyafet Özellik Analiz Sistemi", page_icon="👕", layout="wide")
st.markdown(
    """<style>
    .summary-box { background:#f1f5f9; border-left:5px solid #4f46e5; padding:1rem; border-radius:8px; margin-bottom:.8rem; }
    .badge { display:inline-block; background:#e0e7ff; color:#3730a3; padding:.22rem .65rem; border-radius:999px; font-size:.85rem; font-weight:600; margin:.2rem .3rem .2rem 0; }
    .swatch { display:flex; justify-content:space-between; align-items:center; padding:.4rem .6rem; border:1px solid #e2e8f0; border-radius:8px; margin-bottom:.3rem; background:#fff; }
    .dot { display:inline-block; width:16px; height:16px; border-radius:50%; border:1px solid #94a3b8; margin-right:8px; vertical-align:middle; }
    </style>""",
    unsafe_allow_html=True,
)

TASK_TITLES_TR = {
    "articleType": "Kıyafet Kategorisi", "baseColour": "Ana Renk", "season": "Mevsim",
    "usage": "Kullanım Alanı", "gender": "Cinsiyet", "sleeve_length": "Kol Boyu",
    "pattern": "Desen", "fabric": "Kumaş / Materyal",
}
HEADLINE_LABELS = [
    ("kategori", "Kategori"), ("renk", "Renk"), ("kol_boyu", "Kol Boyu"),
    ("desen", "Desen"), ("kumas", "Kumaş / Materyal"), ("yaka", "Yaka Tipi"),
    ("kalip", "Kalıp / Kesim"), ("kullanim", "Kullanım Alanı"), ("cinsiyet", "Cinsiyet"),
]
SOURCE_LABELS = {
    "deepfashion_inshop": "DeepFashion In-Shop", "fashion_product_hd": "Fashion Product HD",
    "fashionpedia_hd": "Fashionpedia Sokak/Moda", "hm_12k": "H&M Ultra-HD 12K",
}

to_pct = lambda v: float(v) * 100.0 if float(v) <= 1.0 else float(v)


@st.cache_resource(show_spinner="Modeller yükleniyor...")
def load_analyzer():
    from src.model import HybridFashionAnalyzer
    return HybridFashionAnalyzer(load_supervised=True)


@st.cache_data
def load_metadata():
    return pd.read_csv(METADATA_CSV) if METADATA_CSV.exists() else None


@st.cache_data
def load_metrics():
    return json.loads(TRAINING_METRICS_PATH.read_text(encoding="utf-8")) if TRAINING_METRICS_PATH.exists() else None


def analyze_cached(analyzer, pil_img):
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    key = hashlib.md5(buf.getvalue()).hexdigest()
    cache = st.session_state.setdefault("analysis_cache", {})
    if key not in cache:
        cache[key] = analyzer.analyze(pil_img)
    return cache[key]


def export_json(result):
    cv = result["cv_analysis"]
    return json.dumps({
        "summary_tr": result["summary_tr"], "tags_tr": result["tags_tr"],
        "headline_attributes": result["headline_attributes"],
        "supervised_predictions": result["supervised_predictions"],
        "zero_shot_attributes": result["zero_shot_attributes"],
        "cv_analysis": {"dominant_colors": cv["dominant_colors"], "primary_color_tr": cv["primary_color_tr"], "texture_metrics": cv["texture_metrics"], "foreground_ratio": cv["foreground_ratio"]},
    }, ensure_ascii=False, indent=2).encode("utf-8")


# Başlangıç yüklemeleri
analyzer, analyzer_err = None, None
try:
    analyzer = load_analyzer()
except Exception as e:
    analyzer_err = str(e)

metadata_df = load_metadata()
metrics = load_metrics()
ds_images = sorted([p for p in IMAGES_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]) if IMAGES_DIR.exists() else []
for k, v in [("selected_sample", None), ("active_image", None), ("active_result", None), ("gallery_seed", 42)]:
    st.session_state.setdefault(k, v)

# ---------------- YAN MENÜ ----------------
with st.sidebar:
    st.title("👕 Kıyafet Analiz")
    st.caption("OpenCV + FashionCLIP + MultiTaskFashionNet")
    ds_stats = (metrics or {}).get("dataset_stats", {})
    ds_text = f"{int(ds_stats['total']):,} HD görsel" if ds_stats.get("total") else f"{len(ds_images):,} dosya"
    st.write(f"- **FashionCLIP:** {'Aktif' if analyzer else 'Hata'}")
    st.write(f"- **MultiTaskFashionNet:** {'Aktif' if (analyzer and analyzer.supervised_loaded) else 'Eğitilmedi'}")
    st.write("- **OpenCV Pipeline:** Aktif")
    st.write(f"- **Eğitim Veri Seti:** {ds_text}")

    st.divider()
    if ds_images:
        if st.button("🎲 Rastgele Kıyafet Seç", use_container_width=True, type="primary"):
            st.session_state["selected_sample"] = str(random.choice(ds_images))
        chosen = st.selectbox("Örnek görsel seç:", ["— Seçiniz —"] + [p.name for p in ds_images[:100]])
        if chosen != "— Seçiniz —":
            st.session_state["selected_sample"] = str(IMAGES_DIR / chosen)
        if st.session_state["selected_sample"] and st.button("Seçimi Temizle", use_container_width=True):
            st.session_state["selected_sample"] = st.session_state["active_image"] = st.session_state["active_result"] = None
            st.rerun()
    st.caption(f"Model: `{PRETRAINED_MODEL_NAME}`")

# ---------------- ANA EKRAN & 4 SEKME ----------------
st.title("👕 Kıyafet Özellik Analiz Sistemi")
st.caption("OpenCV Klasik Görüntü İşleme + FashionCLIP & Çoklu-Görev Sinir Ağı Hibrit Analizi")
if analyzer_err:
    st.error(f"Model yüklenemedi: {analyzer_err}")

tab1, tab2, tab3, tab4 = st.tabs(["🔍 Tekil Analiz", "🖼️ Görüntü İşleme", "📊 Veri Seti & Metrikler", "📦 Toplu Analiz"])

# TAB 1: TEKİL ANALİZ
with tab1:
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    uploaded = c1.file_uploader("Kıyafet görseli yükleyin (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"])
    if ds_images and c2.button("🎲 Rastgele Örnek", use_container_width=True):
        st.session_state["selected_sample"] = str(random.choice(ds_images))

    img, name = None, None
    if uploaded:
        img, name = Image.open(uploaded).convert("RGB"), uploaded.name
    elif st.session_state["selected_sample"] and Path(st.session_state["selected_sample"]).exists():
        p = Path(st.session_state["selected_sample"])
        img, name = Image.open(p).convert("RGB"), p.name

    if img and analyzer:
        with st.spinner("Kıyafet analiz ediliyor..."):
            res = analyze_cached(analyzer, img)
        st.session_state["active_image"], st.session_state["active_result"] = img, res

        left, right = st.columns([1, 1.3], gap="large")
        with left:
            st.image(img, caption=name, use_container_width=True)
            cv = res["cv_analysis"]
            st.subheader("🎨 Baskın Renkler (CIELAB K-Means)")
            st.image(cv["visuals"]["palette_image"], use_container_width=True)
            for c in cv["dominant_colors"]:
                st.markdown(f'<div class="swatch"><span><span class="dot" style="background:{c["hex"]};"></span><b>{c["name_tr"]}</b> <small>({c["hex"]} | RGB {c["rgb"][0]},{c["rgb"][1]},{c["rgb"][2]})</small></span><b>%{to_pct(c["percentage"]):.1f}</b></div>', unsafe_allow_html=True)
            st.download_button("⬇️ Sonucu JSON İndir", export_json(res), file_name=f"{Path(name).stem}_analiz.json", mime="application/json", use_container_width=True)

        with right:
            st.markdown(f'<div class="summary-box"><small><b>OTOMATİK ÖZET</b></small><br><span style="font-size:1.15rem;font-weight:700;">{res["summary_tr"]}</span></div>', unsafe_allow_html=True)
            st.markdown("".join(f'<span class="badge">{t}</span>' for t in res["tags_tr"]), unsafe_allow_html=True)

            st.subheader("📋 Çıkarılan Özellikler")
            g1, g2 = st.columns(2)
            for i, (k, title) in enumerate(HEADLINE_LABELS):
                (g1 if i % 2 == 0 else g2).metric(title, res["headline_attributes"].get(k, "—"))

            with st.expander("🧠 Detaylı Model Olasılıkları (Top-3)"):
                st.markdown("##### MultiTaskFashionNet (Denetimli)")
                vis_sup = [(t, p) for t, p in res["supervised_predictions"].items() if t != "season"]
                sc = st.columns(2)
                for i, (t, p) in enumerate(vis_sup):
                    with sc[i % 2]:
                        st.markdown(f"**{TASK_TITLES_TR.get(t, t)}**")
                        for item in p["top_k"][:3]:
                            st.progress(max(0.0, min(1.0, item["confidence"])), text=f"{item['label_tr']} — %{item['confidence']*100:.1f}")
                st.divider()
                st.markdown("##### FashionCLIP (Zero-Shot)")
                zc = st.columns(2)
                for i, (_, info) in enumerate(res["zero_shot_attributes"].items()):
                    with zc[i % 2]:
                        st.markdown(f"**{info['title_tr']}**")
                        for item in info["top_k"][:3]:
                            st.progress(max(0.0, min(1.0, item["confidence"])), text=f"{item['label']} — %{item['confidence']*100:.1f}")
    else:
        st.info("Analiz için fotoğraf yükleyin veya **Rastgele Örnek** butonuna basın.")

# TAB 2: OPENCV GÖRÜNTÜ İŞLEME
with tab2:
    if st.session_state["active_image"] and st.session_state["active_result"]:
        cv = st.session_state["active_result"]["cv_analysis"]
        vis, tex = cv["visuals"], cv["texture_metrics"]
        r1 = st.columns(3)
        r1[0].image(st.session_state["active_image"], caption="1. Orijinal Görüntü", use_container_width=True)
        r1[1].image(vis["mask_image"], caption="2. Ön Plan Maskesi (GrabCut/Lab)", use_container_width=True)
        r1[2].image(vis["segmented_image"], caption="3. Segmentasyon Çıktısı", use_container_width=True)
        r2 = st.columns(2)
        r2[0].image(vis["edge_image"], caption="4. Canny Kenar & Sobel Haritası", use_container_width=True)
        r2[1].image(vis["gabor_image"], caption="5. 4-Yönlü Gabor Enerji Haritası", use_container_width=True)

        m = st.columns(4)
        m[0].metric("Ön Plan Oranı", f"%{to_pct(cv['foreground_ratio']):.1f}")
        m[1].metric("Kenar Yoğunluğu", f"%{to_pct(tex['edge_density']):.2f}")
        m[2].metric("Doku Karmaşıklığı", f"{tex['texture_complexity']:.2f}")
        m[3].metric("Yönlülük Anizotropisi", f"{tex['orientation_anisotropy']:.3f}")
        st.info(f"**Doku Yorumu:** {tex['cv_texture_hint_tr']}  |  **Baskın Renk:** {cv['primary_color_tr']}")

        g = tex["gabor_orientations"]
        st.bar_chart(pd.DataFrame({"Enerji": [g["horizontal"], g["diagonal_45"], g["vertical"], g["diagonal_135"]]}, index=["Yatay (0°)", "Diyagonal (45°)", "Dikey (90°)", "Diyagonal (135°)"]))
    else:
        st.info("Önce **Tekil Analiz** sekmesinden bir görsel analiz edin.")

# TAB 3: VERİ SETİ & METRİKLER
with tab3:
    st.subheader("📊 Veri Seti İstatistikleri")
    ds_stats, class_dist = (metrics or {}).get("dataset_stats", {}), (metrics or {}).get("class_distribution", {})
    if ds_stats.get("total"):
        art_dist = class_dist.get("articleType", {})
        c = st.columns(5)
        c[0].metric("Toplam Görsel", f"{int(ds_stats['total']):,}")
        c[1].metric("Eğitim (Train)", f"{int(ds_stats.get('train', 0)):,}")
        c[2].metric("Doğrulama (Val)", f"{int(ds_stats.get('val', 0)):,}")
        c[3].metric("Test", f"{int(ds_stats.get('test', 0)):,}")
        c[4].metric("Kategori", f"{len(art_dist)}")
        if ds_stats.get("training_mode"):
            st.caption(f"Eğitim Modu: **{ds_stats['training_mode']}**")
        if isinstance(ds_stats.get("sources"), dict):
            st.info("Birleştirilen Veri Kaynakları — " + " • ".join(f"**{SOURCE_LABELS.get(k, k)}:** {int(v):,}" for k, v in ds_stats["sources"].items()))
        if art_dist:
            s_art = sorted(art_dist.items(), key=lambda x: x[1], reverse=True)
            st.bar_chart(pd.DataFrame({"Görsel Sayısı": [v for _, v in s_art]}, index=[ARTICLE_TYPE_TR.get(k, k) for k, _ in s_art]))

    st.divider()
    st.subheader("🎯 Test Performansı (Accuracy & Macro-F1)")
    if metrics and metrics.get("test_metrics"):
        rows = [
            {"Görev": TASK_TITLES_TR.get(t, t), "Teknik Ad": t, "Test Doğruluğu (%)": round(to_pct(v["accuracy"]), 2), "Macro-F1 (%)": round(to_pct(v["macro_f1"]), 2)}
            for t, v in metrics["test_metrics"].items() if isinstance(v, dict)
        ]
        cols = st.columns(min(4, len(rows)))
        for i, r in enumerate(rows):
            cols[i % len(cols)].metric(r["Görev"], f"%{r['Test Doğruluğu (%)']:.1f}", delta=f"F1: %{r['Macro-F1 (%)']:.1f}")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption(f"Ortalama Doğruluk ({len(rows)} Görev): **%{sum(r['Test Doğruluğu (%)'] for r in rows)/len(rows):.2f}** | Ortalama Macro-F1: **%{sum(r['Macro-F1 (%)'] for r in rows)/len(rows):.2f}**")

    plots = [(PLOTS_DIR / f, t) for f, t in [("loss_accuracy_curves.png", "Eğitim & Doğrulama Eğrileri"), ("task_f1_comparison.png", "Görev Bazlı Performans"), ("article_confusion_matrix.png", "Karışıklık Matrisi")] if (PLOTS_DIR / f).exists()]
    if plots:
        st.subheader("📈 Eğitim Grafikleri")
        pc = st.columns(2)
        for i, (p, t) in enumerate(plots):
            pc[i % 2].image(str(p), caption=t, use_container_width=True)

    if metadata_df is not None and ds_images:
        st.divider()
        st.subheader("🖼️ Örnek Galeri")
        if st.button("🔄 Galeriyi Yenile"):
            st.session_state["gallery_seed"] = random.randint(1, 99999)
        by_id = {p.stem: p for p in ds_images}
        valid = [{**r, "_p": by_id[str(r["id"])]} for r in metadata_df.to_dict("records") if str(r.get("id", "")) in by_id]
        samples = random.Random(st.session_state["gallery_seed"]).sample(valid, min(12, len(valid)))
        for s in range(0, len(samples), 4):
            gc = st.columns(4)
            for j, item in enumerate(samples[s : s + 4]):
                gc[j].image(Image.open(item["_p"]).convert("RGB"), caption=f"{ARTICLE_TYPE_TR.get(item['articleType'], item['articleType'])} • {COLOR_TR.get(item['baseColour'], item['baseColour'])}", use_container_width=True)

# TAB 4: TOPLU ANALİZ
with tab4:
    st.subheader("📦 Toplu Kıyafet Analizi")
    files = st.file_uploader("Birden fazla görsel seçin", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True, key="batch_up")
    if files and analyzer and st.button("🚀 Toplu Analizi Başlat", type="primary"):
        bar, rows = st.progress(0), []
        for i, f in enumerate(files):
            bar.progress((i + 1) / len(files), text=f"Analiz ediliyor ({i + 1}/{len(files)}): {f.name}")
            r = analyze_cached(analyzer, Image.open(f).convert("RGB"))
            hl = r["headline_attributes"]
            rows.append({"Dosya": f.name, "Kategori": hl["kategori"], "Renk": hl["renk"], "Kol Boyu": hl["kol_boyu"], "Desen": hl["desen"], "Kumaş": hl["kumas"], "Yaka": hl["yaka"], "Kullanım": hl["kullanim"], "Özet": r["summary_tr"]})
        st.session_state["batch_df"] = pd.DataFrame(rows)

    if "batch_df" in st.session_state and not st.session_state["batch_df"].empty:
        df_b = st.session_state["batch_df"]
        st.dataframe(df_b, use_container_width=True, hide_index=True)
        st.download_button("⬇️ CSV İndir", df_b.to_csv(index=False).encode("utf-8-sig"), "toplu_kiyafet_analizi.csv", "text/csv", use_container_width=True)
