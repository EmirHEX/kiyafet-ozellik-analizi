"""OpenCV ile klasik görüntü işleme: segmentasyon, renk analizi ve doku/desen çıkarımı."""

import cv2
import numpy as np
from PIL import Image, ImageDraw
from sklearn.cluster import KMeans

import config

NEUTRAL_BG = np.array([245, 245, 248], dtype=np.uint8)
_REF_CACHE = None


def _get_reference_labs():
    """Referans RGB renklerini bir kez CIELAB uzayına çevirip önbellekte tutar."""
    global _REF_CACHE
    if _REF_CACHE is not None and len(_REF_CACHE[0]) == len(config.REFERENCE_COLORS_RGB):
        return _REF_CACHE
    names = list(config.REFERENCE_COLORS_RGB.keys())
    rgb = np.array([config.REFERENCE_COLORS_RGB[n] for n in names], dtype=np.uint8)
    labs = cv2.cvtColor(rgb.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    _REF_CACHE = (names, labs)
    return _REF_CACHE


def _largest_contour_mask(mask):
    """Maskede yalnızca en büyük kıyafet bölgesini bırakır."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask
    clean = np.zeros_like(mask, dtype=np.uint8)
    cv2.drawContours(clean, [max(contours, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)
    return clean


def segment_garment(image_rgb):
    """GrabCut (yetersiz kalırsa kenar rengi CIELAB farkı) ile kıyafeti arka plandan ayırır."""
    rgb = np.ascontiguousarray(np.asarray(image_rgb, dtype=np.uint8))
    h, w = rgb.shape[:2]

    # Hız için en uzun kenarı 512 px'e indir
    scale = min(1.0, 512.0 / max(h, w))
    small = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb
    sh, sw = small.shape[:2]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    # 1. Aşama: OpenCV GrabCut
    mask_small = None
    mx, my = max(1, int(sw * 0.08)), max(1, int(sh * 0.08))
    if sw > 2 * mx + 4 and sh > 2 * my + 4:
        gc_mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
        gc_mask[my : sh - my, mx : sw - mx] = cv2.GC_PR_FGD
        b = max(1, min(6, min(sh, sw) // 16))
        gc_mask[:b, :] = gc_mask[sh - b :, :] = gc_mask[:, :b] = gc_mask[:, sw - b :] = cv2.GC_BGD
        try:
            cv2.grabCut(
                cv2.cvtColor(small, cv2.COLOR_RGB2BGR), gc_mask,
                (mx, my, sw - 2 * mx, sh - 2 * my),
                np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64),
                5, cv2.GC_INIT_WITH_MASK,
            )
            cand = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
            cand = _largest_contour_mask(cv2.morphologyEx(cv2.morphologyEx(cand, cv2.MORPH_CLOSE, kernel), cv2.MORPH_OPEN, kernel))
            if 0.05 <= np.count_nonzero(cand) / cand.size <= 0.96:
                mask_small = cand
        except cv2.error:
            pass

    # 2. Aşama (Yedek): Kenar rengi CIELAB uzaklığı + Otsu eşikleme
    if mask_small is None:
        lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
        border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]], axis=0)
        dist = np.linalg.norm(lab - np.median(border, axis=0), axis=-1)
        dist_u8 = np.clip((dist / (dist.max() + 1e-6)) * 255, 0, 255).astype(np.uint8)
        _, cand = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cand[dist < 10.0] = 0
        cand = _largest_contour_mask(cv2.morphologyEx(cv2.morphologyEx(cand, cv2.MORPH_CLOSE, kernel), cv2.MORPH_OPEN, kernel))
        if np.count_nonzero(cand) / cand.size < 0.03:
            cand = np.zeros((sh, sw), dtype=np.uint8)
            cand[my : sh - my, mx : sw - mx] = 255
        mask_small = cand

    mask = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_LINEAR) if (sh, sw) != (h, w) else mask_small
    mask = np.where(mask > 127, 255, 0).astype(np.uint8)
    segmented = np.where(mask[:, :, None] > 0, rgb, NEUTRAL_BG).astype(np.uint8)
    return mask, segmented


def map_rgb_to_turkish_color(rgb):
    """RGB rengini kromatik ağırlıklı CIELAB mesafesiyle en yakın Türkçe renge eşler."""
    names, ref_labs = _get_reference_labs()
    target = cv2.cvtColor(np.clip(np.array(rgb, np.int32), 0, 255).astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_RGB2LAB).reshape(3).astype(np.float32)
    weights = np.array([0.65, 1.35, 1.35], dtype=np.float32)
    return names[int(np.argmin(np.linalg.norm((ref_labs - target) * weights, axis=1)))]


def extract_dominant_colors(image_rgb, mask, k=3):
    """Ön plan piksellerinde CIELAB K-Means kümeleme ile baskın k rengi çıkarır."""
    pixels = image_rgb[mask > 0]
    if len(pixels) == 0:
        pixels = image_rgb.reshape(-1, 3)
    if len(pixels) > 15000:
        idx = np.random.default_rng(42).choice(len(pixels), 15000, replace=False)
        pixels = pixels[idx]

    lab_pixels = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    n_clusters = min(k, len(np.unique(lab_pixels, axis=0)))
    km = KMeans(n_clusters=max(1, n_clusters), n_init=5, random_state=42).fit(lab_pixels)
    counts = np.bincount(km.labels_, minlength=n_clusters)
    centers_rgb = cv2.cvtColor(np.clip(np.round(km.cluster_centers_), 0, 255).astype(np.uint8).reshape(-1, 1, 3), cv2.COLOR_LAB2RGB).reshape(-1, 3)

    colors = []
    for i in np.argsort(-counts):
        r, g, b = int(centers_rgb[i, 0]), int(centers_rgb[i, 1]), int(centers_rgb[i, 2])
        colors.append({
            "name_tr": map_rgb_to_turkish_color((r, g, b)),
            "hex": f"#{r:02X}{g:02X}{b:02X}",
            "rgb": [r, g, b],
            "percentage": round(float(counts[i] / counts.sum() * 100.0), 1),
        })
    return colors


def analyze_texture_and_pattern(image_rgb, mask):
    """Canny kenar, Sobel gradyan ve 4-yönlü Gabor filtresi ile doku/desen analizi yapar."""
    blurred = cv2.GaussianBlur(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY), (5, 5), 1.0)
    edges = cv2.Canny(blurred, 50, 150)
    grad = cv2.magnitude(cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3))

    fg = mask > 0
    inner = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1) > 0
    eval_mask = inner if np.count_nonzero(inner) >= 50 else (fg if np.count_nonzero(fg) > 0 else np.ones_like(fg))

    edge_density = round(float(np.mean(edges[eval_mask] > 0) * 100.0), 2)
    complexity = round(min(100.0, float(np.mean(grad[eval_mask])) / 120.0 * 100.0), 2)

    # 4 yönlü Gabor filtre bankası (0°, 45°, 90°, 135°)
    gray_f = blurred.astype(np.float32) / 255.0
    orientations = [("horizontal", np.pi / 2), ("diagonal_45", np.pi / 4), ("vertical", 0.0), ("diagonal_135", 3 * np.pi / 4)]
    raw_e, combined = {}, np.zeros_like(gray_f)
    for key, theta in orientations:
        kern = cv2.getGaborKernel((15, 15), sigma=3.0, theta=float(theta), lambd=8.0, gamma=0.5, psi=0.0, ktype=cv2.CV_32F)
        resp = np.abs(cv2.filter2D(gray_f, cv2.CV_32F, kern))
        raw_e[key] = float(np.mean(resp[eval_mask]))
        combined += resp / 4.0

    vals = np.array(list(raw_e.values()), dtype=np.float64)
    gabor_pct = {k: round((v / (vals.sum() + 1e-8)) * 100.0, 2) for k, v in raw_e.items()}
    anisotropy = round(float(vals.max() / (vals.mean() + 1e-8)), 3)

    if edge_density < 4.5 and complexity < 18.0:
        hint = "Düz / Düşük Doku"
    elif anisotropy >= 1.28 and edge_density >= 4.5:
        hint = "Yönlü Desen / Çizgili Eğilim"
    elif edge_density >= 12.0 or complexity >= 35.0:
        hint = "Karmaşık / Yoğun Desen veya Örgü"
    else:
        hint = "Orta Düzey Doku / Hafif Desen"

    # Görselleştirme haritaları (Canny + Gabor)
    edge_vis = np.full_like(image_rgb, [18, 22, 32])
    edge_vis[(edges > 0) & fg] = [56, 224, 245]
    g_norm = np.clip(combined / (float(np.percentile(combined[fg], 99)) + 1e-6) * 255, 0, 255).astype(np.uint8) if np.any(fg) else np.zeros_like(edges)
    gabor_vis = cv2.cvtColor(cv2.applyColorMap(g_norm, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    gabor_vis[~fg] = [18, 22, 32]

    return {
        "edge_density": edge_density,
        "texture_complexity": complexity,
        "gabor_orientations": gabor_pct,
        "orientation_anisotropy": anisotropy,
        "cv_texture_hint_tr": hint,
        "edge_vis_rgb": edge_vis,
        "gabor_vis_rgb": gabor_vis,
    }


def extract_color_feature_vector(pil_image):
    """Model girişi için 48 boyutlu L2-normalize OpenCV ön plan HSV + CIELAB renk histogramı."""
    small = cv2.resize(np.asarray(pil_image.convert("RGB"), dtype=np.uint8), (160, 160), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]], axis=0).astype(np.float32)
    fg_mask = (np.linalg.norm(lab.astype(np.float32) - np.median(border, axis=0), axis=-1) > 14.0).astype(np.uint8) * 255
    if np.count_nonzero(fg_mask) < 250:
        fg_mask = np.zeros((160, 160), dtype=np.uint8)
        fg_mask[24:136, 24:136] = 255

    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    specs = [(hsv, 0, 16, [0, 180]), (hsv, 1, 8, [0, 256]), (hsv, 2, 8, [0, 256]), (lab, 1, 8, [0, 256]), (lab, 2, 8, [0, 256])]
    parts = [h / (float(h.sum()) + 1e-8) for h in (cv2.calcHist([src], [ch], fg_mask, [bins], rng).flatten() for src, ch, bins, rng in specs)]
    vec = np.concatenate(parts).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else vec


def create_palette_image(colors, width=420, height=70):
    """Baskın renkleri oranlarına göre yatay renk şeridi olarak çizer."""
    img = Image.new("RGB", (width, height), (245, 245, 248))
    if not colors:
        return img
    draw, total, x = ImageDraw.Draw(img), sum(max(0.0, float(c["percentage"])) for c in colors) or 1.0, 0
    for i, c in enumerate(colors):
        x2 = width if i == len(colors) - 1 else min(width, x + round(width * float(c["percentage"]) / total))
        if x2 > x:
            draw.rectangle([x, 0, x2 - 1, height - 1], fill=tuple(int(v) for v in c["rgb"]))
        x = x2
    return img


def run_cv_pipeline(pil_image):
    """Tüm klasik OpenCV adımlarını sırayla çalıştırıp sonuçları ve görselleri döndürür."""
    rgb = np.asarray(pil_image.convert("RGB"), dtype=np.uint8)
    mask, segmented = segment_garment(rgb)
    colors = extract_dominant_colors(rgb, mask, k=3)
    tex = analyze_texture_and_pattern(rgb, mask)

    return {
        "dominant_colors": colors,
        "primary_color_tr": colors[0]["name_tr"] if colors else "Bilinmiyor",
        "texture_metrics": {k: tex[k] for k in ("edge_density", "texture_complexity", "gabor_orientations", "orientation_anisotropy", "cv_texture_hint_tr")},
        "foreground_ratio": round(float(np.count_nonzero(mask) / mask.size * 100.0), 1),
        "visuals": {
            "mask_image": Image.fromarray(mask, mode="L").convert("RGB"),
            "segmented_image": Image.fromarray(segmented, mode="RGB"),
            "edge_image": Image.fromarray(tex["edge_vis_rgb"], mode="RGB"),
            "gabor_image": Image.fromarray(tex["gabor_vis_rgb"], mode="RGB"),
            "palette_image": create_palette_image(colors),
        },
    }
