"""OpenCV tabanlı klasik görüntü işleme modülü: segmentasyon, renk ve doku analizi."""

import cv2
import numpy as np
from PIL import Image, ImageDraw
from sklearn.cluster import KMeans

import config

# Arka plan temizlendikten sonra kullanılan açık gri renk
NEUTRAL_BG_RGB = np.array([245, 245, 248], dtype=np.uint8)

# Referans renklerin CIELAB karşılıkları (ilk çağrıda hesaplanır)
_REF_COLOR_NAMES = []
_REF_COLOR_LABS = None


def _to_rgb_uint8(image_rgb):
    """Görüntüyü (H, W, 3) boyutunda uint8 RGB dizisine çevirir."""
    arr = np.asarray(image_rgb)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _get_reference_labs():
    """config.REFERENCE_COLORS_RGB sözlüğünü CIELAB uzayına çevirip önbellekte tutar."""
    global _REF_COLOR_NAMES, _REF_COLOR_LABS
    if _REF_COLOR_LABS is not None and len(_REF_COLOR_NAMES) == len(config.REFERENCE_COLORS_RGB):
        return _REF_COLOR_NAMES, _REF_COLOR_LABS

    names = list(config.REFERENCE_COLORS_RGB.keys())
    rgb_values = np.array([config.REFERENCE_COLORS_RGB[n] for n in names], dtype=np.uint8)
    lab_values = cv2.cvtColor(rgb_values.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)

    _REF_COLOR_NAMES = names
    _REF_COLOR_LABS = lab_values.astype(np.float32)
    return _REF_COLOR_NAMES, _REF_COLOR_LABS


def _keep_largest_contour(binary_mask):
    """Maskede yalnızca en büyük konturu tutup içini doldurur."""
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return binary_mask
    largest = max(contours, key=cv2.contourArea)
    cleaned = np.zeros_like(binary_mask, dtype=np.uint8)
    cv2.drawContours(cleaned, [largest], -1, 255, thickness=cv2.FILLED)
    return cleaned


def _lab_border_segmentation(work_rgb):
    """GrabCut yetersiz kalırsa kenar rengi farkı ve Otsu eşikleme ile maske üretir."""
    h, w = work_rgb.shape[:2]
    lab = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    border = max(2, min(h, w) // 25)
    border_pixels = np.concatenate(
        [
            lab[:border, :, :].reshape(-1, 3),
            lab[h - border :, :, :].reshape(-1, 3),
            lab[:, :border, :].reshape(-1, 3),
            lab[:, w - border :, :].reshape(-1, 3),
        ],
        axis=0,
    )

    bg_lab = np.median(border_pixels, axis=0)
    dist = np.linalg.norm(lab - bg_lab, axis=2)

    dist_u8 = np.clip(dist, 0, 255).astype(np.uint8)
    otsu_thresh, _ = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = max(14.0, float(otsu_thresh))
    mask = np.where(dist > thresh, 255, 0).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = _keep_largest_contour(mask)

    # Tamamen düz bir görüntü gelirse merkez bölgeyi maske olarak döndür
    fg_ratio = np.count_nonzero(mask) / mask.size
    if fg_ratio < 0.03 or fg_ratio > 0.98:
        mask = np.zeros((h, w), dtype=np.uint8)
        mx = max(1, int(w * 0.10))
        my = max(1, int(h * 0.10))
        mask[my : max(my + 1, h - my), mx : max(mx + 1, w - mx)] = 255

    return mask


def segment_garment(image_rgb):
    """Kıyafeti arka plandan ayırır; (mask_uint8, segmented_rgb) döndürür."""
    rgb = _to_rgb_uint8(image_rgb)
    orig_h, orig_w = rgb.shape[:2]

    # Hız için büyük görüntüleri en fazla 512 piksele indir
    max_dim = max(orig_h, orig_w)
    if max_dim > 512:
        scale = 512.0 / max_dim
        work_w = max(16, int(round(orig_w * scale)))
        work_h = max(16, int(round(orig_h * scale)))
        work_rgb = cv2.resize(rgb, (work_w, work_h), interpolation=cv2.INTER_AREA)
    else:
        work_rgb = rgb
        work_h, work_w = orig_h, orig_w

    mask_small = None
    margin_x = max(2, int(round(work_w * 0.08)))
    margin_y = max(2, int(round(work_h * 0.08)))
    border_bg = max(2, min(work_h, work_w) // 40)

    if work_w - 2 * margin_x > 4 and work_h - 2 * margin_y > 4:
        gc_mask = np.full((work_h, work_w), cv2.GC_PR_BGD, dtype=np.uint8)
        gc_mask[margin_y : work_h - margin_y, margin_x : work_w - margin_x] = cv2.GC_PR_FGD

        # En dış kenarları kesin arka plan olarak işaretle
        gc_mask[:border_bg, :] = cv2.GC_BGD
        gc_mask[work_h - border_bg :, :] = cv2.GC_BGD
        gc_mask[:, :border_bg] = cv2.GC_BGD
        gc_mask[:, work_w - border_bg :] = cv2.GC_BGD

        bgd_model = np.zeros((1, 65), dtype=np.float64)
        fgd_model = np.zeros((1, 65), dtype=np.float64)
        work_bgr = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2BGR)

        try:
            rect = (margin_x, margin_y, work_w - 2 * margin_x, work_h - 2 * margin_y)
            cv2.grabCut(work_bgr, gc_mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_MASK)
            candidate = np.where(
                (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
            ).astype(np.uint8)

            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel, iterations=1)
            candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, kernel, iterations=1)
            candidate = _keep_largest_contour(candidate)

            fg_ratio = np.count_nonzero(candidate) / candidate.size
            if 0.05 <= fg_ratio <= 0.96:
                mask_small = candidate
        except cv2.error:
            mask_small = None

    if mask_small is None:
        mask_small = _lab_border_segmentation(work_rgb)

    if (work_h, work_w) != (orig_h, orig_w):
        resized = cv2.resize(mask_small, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        mask_uint8 = np.where(resized > 127, 255, 0).astype(np.uint8)
    else:
        mask_uint8 = np.where(mask_small > 0, 255, 0).astype(np.uint8)

    segmented_rgb = np.where(mask_uint8[:, :, None] > 0, rgb, NEUTRAL_BG_RGB).astype(np.uint8)
    return mask_uint8, segmented_rgb


def map_rgb_to_turkish_color(rgb):
    """Verilen RGB rengini kromatik ağırlıklı CIELAB mesafesiyle en yakın Türkçe renge eşler."""
    names, ref_labs = _get_reference_labs()
    if not names:
        return "Bilinmiyor"

    rgb_arr = np.clip(np.array(rgb, dtype=np.int32), 0, 255).astype(np.uint8).reshape(1, 1, 3)
    target_lab = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2LAB).reshape(3).astype(np.float32)

    # Gölge/ışık (L) yerine renk tonu (a, b) daha baskın olacak şekilde ağırlıklı mesafe
    weights = np.array([0.65, 1.35, 1.35], dtype=np.float32)
    diff = (ref_labs - target_lab) * weights
    distances = np.linalg.norm(diff, axis=1)
    return names[int(np.argmin(distances))]


def extract_dominant_colors(image_rgb, mask, k=3):
    """Ön plan piksellerinden CIELAB uzayında K-Means ile en baskın k rengi bulur."""
    rgb = _to_rgb_uint8(image_rgb)
    k = max(1, int(k))

    fg_pixels = rgb[mask > 0]
    if fg_pixels.size == 0:
        fg_pixels = rgb.reshape(-1, 3)
    if fg_pixels.size == 0:
        return []

    # K-Means hızı için en fazla 15.000 piksel örnekle
    if len(fg_pixels) > 15000:
        rng = np.random.default_rng(42)
        indices = rng.choice(len(fg_pixels), size=15000, replace=False)
        sampled_rgb = fg_pixels[indices]
    else:
        sampled_rgb = fg_pixels

    sampled_lab_u8 = cv2.cvtColor(sampled_rgb.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)
    sampled_lab = sampled_lab_u8.astype(np.float32)

    unique_count = len(np.unique(sampled_lab_u8, axis=0))
    effective_k = min(k, unique_count)

    if effective_k <= 1:
        center_lab = np.clip(np.round(np.mean(sampled_lab, axis=0)), 0, 255).astype(np.uint8)
        center_rgb = cv2.cvtColor(center_lab.reshape(1, 1, 3), cv2.COLOR_LAB2RGB).reshape(3)
        r, g, b = int(center_rgb[0]), int(center_rgb[1]), int(center_rgb[2])
        return [
            {
                "name_tr": map_rgb_to_turkish_color((r, g, b)),
                "hex": f"#{r:02X}{g:02X}{b:02X}",
                "rgb": [r, g, b],
                "percentage": 100.0,
            }
        ]

    kmeans = KMeans(n_clusters=effective_k, n_init=5, random_state=42)
    labels = kmeans.fit_predict(sampled_lab)

    centers_lab = np.clip(np.round(kmeans.cluster_centers_), 0, 255).astype(np.uint8)
    centers_rgb = cv2.cvtColor(centers_lab.reshape(-1, 1, 3), cv2.COLOR_LAB2RGB).reshape(-1, 3)

    counts = np.bincount(labels, minlength=effective_k)
    total = float(counts.sum()) if counts.sum() > 0 else 1.0
    order = np.argsort(-counts)

    results = []
    for idx in order:
        count = int(counts[idx])
        if count == 0:
            continue
        r, g, b = int(centers_rgb[idx, 0]), int(centers_rgb[idx, 1]), int(centers_rgb[idx, 2])
        results.append(
            {
                "name_tr": map_rgb_to_turkish_color((r, g, b)),
                "hex": f"#{r:02X}{g:02X}{b:02X}",
                "rgb": [r, g, b],
                "percentage": round((count / total) * 100.0, 1),
            }
        )

    return results


def analyze_texture_and_pattern(image_rgb, mask):
    """Canny kenarları, Sobel gradyanı ve 4 yönlü Gabor filtreleriyle doku analizi yapar."""
    rgb = _to_rgb_uint8(image_rgb)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)

    edges = cv2.Canny(blurred, 50, 150)
    grad_x = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(grad_x, grad_y)

    # Dış kenarın doku puanını etkilememesi için maskeyi hafifçe daralt
    mask_u8 = np.where(mask > 0, 255, 0).astype(np.uint8)
    fg_bool = mask_u8 > 0
    if np.count_nonzero(fg_bool) > 200:
        erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        inner_mask = cv2.erode(mask_u8, erode_kernel, iterations=1)
        eval_bool = inner_mask > 0 if np.count_nonzero(inner_mask) >= 50 else fg_bool
    elif np.count_nonzero(fg_bool) > 0:
        eval_bool = fg_bool
    else:
        eval_bool = np.ones(gray.shape, dtype=bool)

    edge_density = round(float(np.mean(edges[eval_bool] > 0) * 100.0), 2)
    mean_grad = float(np.mean(grad_mag[eval_bool]))
    texture_complexity = round(min(100.0, (mean_grad / 120.0) * 100.0), 2)

    # 4 yönlü Gabor filtre bankası
    gray_norm = blurred.astype(np.float32) / 255.0
    orientations = [
        ("horizontal", float(np.pi / 2.0)),
        ("diagonal_45", float(np.pi / 4.0)),
        ("vertical", 0.0),
        ("diagonal_135", float(3.0 * np.pi / 4.0)),
    ]

    raw_energies = {}
    combined_gabor = np.zeros_like(gray_norm, dtype=np.float32)

    for key, theta in orientations:
        kernel = cv2.getGaborKernel(
            ksize=(15, 15),
            sigma=3.0,
            theta=theta,
            lambd=8.0,
            gamma=0.5,
            psi=0.0,
            ktype=cv2.CV_32F,
        )
        response = np.abs(cv2.filter2D(gray_norm, cv2.CV_32F, kernel))
        raw_energies[key] = float(np.mean(response[eval_bool]))
        combined_gabor += response

    combined_gabor /= len(orientations)

    energy_values = np.array(list(raw_energies.values()), dtype=np.float64)
    energy_sum = float(energy_values.sum())
    mean_energy = float(energy_values.mean())

    if energy_sum > 1e-8:
        gabor_orientations = {
            k: round((v / energy_sum) * 100.0, 2) for k, v in raw_energies.items()
        }
        orientation_anisotropy = round(float(energy_values.max() / (mean_energy + 1e-8)), 3)
    else:
        gabor_orientations = {k: 25.0 for k, _ in orientations}
        orientation_anisotropy = 1.0

    # Doku metriklerinden Türkçe özet üret
    if edge_density < 4.5 and texture_complexity < 18.0:
        cv_texture_hint_tr = "Düz / Düşük Doku"
    elif orientation_anisotropy >= 1.28 and edge_density >= 4.5:
        cv_texture_hint_tr = "Yönlü Desen / Çizgili Eğilim"
    elif edge_density >= 12.0 or texture_complexity >= 35.0:
        cv_texture_hint_tr = "Karmaşık / Yoğun Desen veya Örgü"
    else:
        cv_texture_hint_tr = "Orta Düzey Doku / Hafif Desen"

    # Canny kenar görselleştirmesi
    edge_vis_rgb = np.full_like(rgb, (15, 20, 30), dtype=np.uint8)
    dimmed_fg = (rgb.astype(np.float32) * 0.22).astype(np.uint8)
    edge_vis_rgb[fg_bool] = dimmed_fg[fg_bool]
    edge_vis_rgb[(edges > 0) & fg_bool] = np.array([0, 235, 255], dtype=np.uint8)

    # Gabor ısı haritası görselleştirmesi
    gabor_masked = np.where(fg_bool, combined_gabor, 0.0)
    fg_vals = gabor_masked[fg_bool]
    if fg_vals.size > 0 and float(np.percentile(fg_vals, 99)) > 1e-6:
        vmax = float(np.percentile(fg_vals, 99))
        gabor_u8 = np.clip((gabor_masked / vmax) * 255.0, 0, 255).astype(np.uint8)
    else:
        gabor_u8 = np.zeros(gray.shape, dtype=np.uint8)

    gabor_bgr = cv2.applyColorMap(gabor_u8, cv2.COLORMAP_INFERNO)
    gabor_vis_rgb = cv2.cvtColor(gabor_bgr, cv2.COLOR_BGR2RGB)
    gabor_vis_rgb[~fg_bool] = np.array([18, 18, 24], dtype=np.uint8)

    return {
        "edge_density": edge_density,
        "texture_complexity": texture_complexity,
        "gabor_orientations": gabor_orientations,
        "orientation_anisotropy": orientation_anisotropy,
        "cv_texture_hint_tr": cv_texture_hint_tr,
        "edge_vis_rgb": edge_vis_rgb,
        "gabor_vis_rgb": gabor_vis_rgb,
    }


def extract_color_feature_vector(pil_image):
    """Model girişine eklenmek üzere 48 boyutlu ön plan HSV + CIELAB renk histogramı çıkarır."""
    rgb = np.asarray(pil_image.convert("RGB"), dtype=np.uint8)
    small = cv2.resize(rgb, (160, 160), interpolation=cv2.INTER_AREA)

    # Kenar piksellerine göre hızlı ön plan maskesi
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    border = np.concatenate(
        [lab[0, :, :], lab[-1, :, :], lab[:, 0, :], lab[:, -1, :]], axis=0
    ).astype(np.float32)
    bg_lab = np.median(border, axis=0)
    dist = np.linalg.norm(lab.astype(np.float32) - bg_lab, axis=-1)
    fg_mask = (dist > 14.0).astype(np.uint8) * 255

    # Ön plan çok küçükse merkez kırpımını kullan
    if int(np.count_nonzero(fg_mask)) < 250:
        fg_mask = np.zeros((160, 160), dtype=np.uint8)
        fg_mask[24:136, 24:136] = 255

    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)

    # 16 H + 8 S + 8 V + 8 Lab-a + 8 Lab-b = 48 boyut
    h_hist = cv2.calcHist([hsv], [0], fg_mask, [16], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], fg_mask, [8], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv], [2], fg_mask, [8], [0, 256]).flatten()
    a_hist = cv2.calcHist([lab], [1], fg_mask, [8], [0, 256]).flatten()
    b_hist = cv2.calcHist([lab], [2], fg_mask, [8], [0, 256]).flatten()

    parts = []
    for hist in (h_hist, s_hist, v_hist, a_hist, b_hist):
        total = float(hist.sum())
        parts.append(hist / (total + 1e-8))

    vec = np.concatenate(parts).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


def create_palette_image(colors, width=420, height=70):
    """Baskın renklerden yatay renk paleti çubuğu oluşturur."""
    width = max(10, int(width))
    height = max(10, int(height))

    canvas = Image.new("RGB", (width, height), color=(235, 235, 240))
    if not colors:
        return canvas

    draw = ImageDraw.Draw(canvas)
    percentages = [max(0.0, float(c.get("percentage", 0.0))) for c in colors]
    total_pct = sum(percentages)
    if total_pct <= 0.0:
        percentages = [100.0 / len(colors)] * len(colors)
        total_pct = 100.0

    cursor_x = 0
    last_idx = len(colors) - 1
    for idx, (color_info, pct) in enumerate(zip(colors, percentages)):
        rgb_vals = color_info.get("rgb", [180, 180, 180])
        rgb_tuple = (
            int(np.clip(rgb_vals[0], 0, 255)),
            int(np.clip(rgb_vals[1], 0, 255)),
            int(np.clip(rgb_vals[2], 0, 255)),
        )
        if idx == last_idx:
            next_x = width
        else:
            seg_w = int(round((pct / total_pct) * width))
            next_x = min(width, cursor_x + seg_w)

        if next_x > cursor_x:
            draw.rectangle([cursor_x, 0, next_x, height], fill=rgb_tuple)
            cursor_x = next_x

    return canvas


def run_cv_pipeline(pil_image):
    """Segmentasyon, baskın renk çıkarımı ve doku analizini tek adımda çalıştırır."""
    image_rgb = np.array(pil_image.convert("RGB"), dtype=np.uint8)

    mask_uint8, segmented_rgb = segment_garment(image_rgb)
    colors = extract_dominant_colors(image_rgb, mask_uint8, k=3)
    texture_result = analyze_texture_and_pattern(image_rgb, mask_uint8)
    palette_image = create_palette_image(colors)
    foreground_ratio = round(float(np.mean(mask_uint8 > 0) * 100.0), 1)

    return {
        "dominant_colors": colors,
        "primary_color_tr": colors[0]["name_tr"] if colors else "Bilinmiyor",
        "texture_metrics": {
            "edge_density": texture_result["edge_density"],
            "texture_complexity": texture_result["texture_complexity"],
            "gabor_orientations": texture_result["gabor_orientations"],
            "orientation_anisotropy": texture_result["orientation_anisotropy"],
            "cv_texture_hint_tr": texture_result["cv_texture_hint_tr"],
        },
        "foreground_ratio": foreground_ratio,
        "visuals": {
            "mask_image": Image.fromarray(mask_uint8, mode="L").convert("RGB"),
            "segmented_image": Image.fromarray(segmented_rgb, mode="RGB"),
            "edge_image": Image.fromarray(texture_result["edge_vis_rgb"], mode="RGB"),
            "gabor_image": Image.fromarray(texture_result["gabor_vis_rgb"], mode="RGB"),
            "palette_image": palette_image,
        },
    }
