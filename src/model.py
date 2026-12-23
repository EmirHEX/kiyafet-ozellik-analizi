"""Derin öğrenme modeli (MultiTaskFashionNet) ve hibrit kıyafet analiz motoru."""

import json

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor

import config
from src.image_processing import extract_color_feature_vector, run_cv_pipeline

BOTTOMS_TR = {"Kot Pantolon", "Kumaş Pantolon", "Eşofman Altı", "Şort", "Etek"}
BOTTOMS_EN = {"Jeans", "Trousers", "Track Pants", "Shorts", "Skirts"}
ACCESSORIES_TR = {
    "Günlük Ayakkabı", "Spor Ayakkabı", "Klasik Ayakkabı", "Topuklu Ayakkabı",
    "Sandalet", "Terlik", "Babet / Düz Ayakkabı", "Sırt Çantası", "El / Omuz Çantası",
    "Cüzdan", "Güneş Gözlüğü", "Kol Saati", "Kemer", "Şapka / Kep", "Kravat", "Atkı / Şal", "Çorap",
}
ACCESSORIES_EN = {
    "Casual Shoes", "Sports Shoes", "Formal Shoes", "Heels", "Sandals", "Flip Flops", "Flats",
    "Backpacks", "Handbags", "Wallets", "Sunglasses", "Watches", "Belts", "Caps", "Ties", "Scarves", "Socks",
}

TRANSLATION_MAPS = {
    "articleType": config.ARTICLE_TYPE_TR,
    "baseColour": config.COLOR_TR,
    "season": config.SEASON_TR,
    "usage": config.USAGE_TR,
    "gender": config.GENDER_TR,
    "sleeve_length": {"Short Sleeve": "Kısa Kollu", "Long Sleeve": "Uzun Kollu", "Sleeveless": "Kolsuz / Askılı", "Three-Quarter": "Üç Çeyrek (3/4) Kollu"},
    "pattern": {"Solid": "Düz / Desensiz", "Striped": "Çizgili", "Plaid": "Ekose / Kareli", "Floral": "Çiçekli", "Graphic": "Baskılı / Logolu", "Polka Dot": "Puantiyeli", "Animal Print": "Leopar / Hayvan Desenli"},
    "fabric": {"Knit": "Triko / Örgü", "Cotton": "Pamuklu", "Denim": "Kot / Denim", "Leather": "Deri / Suni Deri", "Linen": "Keten", "Velvet": "Kadife / Fitilli Kadife", "Satin": "Saten / İpek", "Wool": "Polar / Yünlü"},
}


def _extract_tensor(out):
    """CLIP çıktısından doğrudan embedding tensörünü alır."""
    if isinstance(out, torch.Tensor):
        return out
    for attr in ("image_embeds", "text_embeds", "pooler_output"):
        val = getattr(out, attr, None)
        if isinstance(val, torch.Tensor):
            return val
    return out[0]


class MultiTaskFashionNet(nn.Module):
    """560 boyutlu hibrit vektörden (512 CLIP + 48 renk histogramı) çoklu görev tahmini yapar."""

    def __init__(self, input_dim, num_classes_dict, hidden_dim=512, dropout=0.3):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes_dict = dict(num_classes_dict)
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout
        self.task_names = list(num_classes_dict.keys())

        self.trunk = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout))
        self.res_block = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout))
        self.res_block2 = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout))
        self.heads = nn.ModuleDict({task: nn.Linear(hidden_dim, n_cls) for task, n_cls in num_classes_dict.items()})

    def forward(self, x):
        h = self.trunk(x)
        h = h + self.res_block(h)
        features = h + self.res_block2(h)
        return {task: head(features) for task, head in self.heads.items()}


class FashionCLIPBackbone:
    """Fine-tune edilmiş (veya hazır) FashionCLIP ile L2-normalize görsel/metin gömmeleri çıkarır."""

    def __init__(self, model_name=None, device=None):
        if model_name is not None:
            self.model_name = model_name
        elif config.FINETUNED_CLIP_DIR.exists() and any(config.FINETUNED_CLIP_DIR.iterdir()):
            self.model_name = str(config.FINETUNED_CLIP_DIR)
        else:
            self.model_name = config.PRETRAINED_MODEL_NAME

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.processor = CLIPProcessor.from_pretrained(self.model_name)
        self.model = CLIPModel.from_pretrained(self.model_name).to(self.device).eval()

    @torch.no_grad()
    def encode_images(self, images, batch_size=32):
        if not images:
            return torch.empty((0, config.CLIP_EMBED_DIM), dtype=torch.float32)
        chunks = []
        for i in range(0, len(images), batch_size):
            batch = [img.convert("RGB") for img in images[i : i + batch_size]]
            inputs = {k: v.to(self.device) for k, v in self.processor(images=batch, return_tensors="pt", padding=True).items()}
            emb = F.normalize(_extract_tensor(self.model.get_image_features(**inputs)).float(), p=2, dim=-1)
            chunks.append(emb.cpu())
        return torch.cat(chunks, dim=0)

    @torch.no_grad()
    def encode_texts(self, texts):
        if not texts:
            return torch.empty((0, config.CLIP_EMBED_DIM), dtype=torch.float32, device=self.device)
        inputs = {k: v.to(self.device) for k, v in self.processor(text=texts, return_tensors="pt", padding=True, truncation=True).items()}
        return F.normalize(_extract_tensor(self.model.get_text_features(**inputs)).float(), p=2, dim=-1)


class HybridFashionAnalyzer:
    """OpenCV + FashionCLIP Zero-Shot + Denetimli MultiTaskFashionNet hibrit analiz motoru."""

    def __init__(self, device=None, load_supervised=True):
        self.backbone = FashionCLIPBackbone(device=device)
        self.device = self.backbone.device

        # Zero-Shot metin gömmelerini bir kez hesaplayıp önbelleğe al
        self.zero_shot_cache = {}
        for key, cfg in config.ZERO_SHOT_ATTRIBUTES.items():
            self.zero_shot_cache[key] = {
                "title_tr": cfg["title_tr"],
                "labels_tr": [opt[0] for opt in cfg["options"]],
                "text_embs": self.backbone.encode_texts([opt[1] for opt in cfg["options"]]),
            }

        self.supervised_model = None
        self.label_encoders = {}
        self.supervised_loaded = False
        if load_supervised and config.MODEL_CHECKPOINT_PATH.exists() and config.LABEL_ENCODERS_PATH.exists():
            self._load_supervised()

    def _load_supervised(self):
        with open(config.LABEL_ENCODERS_PATH, "r", encoding="utf-8") as f:
            self.label_encoders = json.load(f)
        ckpt = torch.load(config.MODEL_CHECKPOINT_PATH, map_location=self.device, weights_only=False)
        num_classes = ckpt.get("num_classes_dict") or {t: len(e["id2label"]) for t, e in self.label_encoders.items()}
        model = MultiTaskFashionNet(
            input_dim=int(ckpt.get("input_dim", config.CLIP_EMBED_DIM)),
            num_classes_dict=num_classes,
            hidden_dim=int(ckpt.get("hidden_dim", config.TRAIN_CONFIG["hidden_dim"])),
            dropout=float(ckpt.get("dropout", config.TRAIN_CONFIG["dropout"])),
        )
        model.load_state_dict(ckpt.get("state_dict") or ckpt.get("model_state_dict") or ckpt)
        self.supervised_model = model.to(self.device).eval()
        self.supervised_loaded = True

    @torch.no_grad()
    def predict_zero_shot(self, image_emb, top_k=3):
        emb = F.normalize(image_emb.to(self.device).float().reshape(1, -1), p=2, dim=-1)
        results = {}
        for key, entry in self.zero_shot_cache.items():
            probs = F.softmax((emb @ entry["text_embs"].T) * 20.0, dim=-1).squeeze(0)
            vals, idxs = torch.topk(probs, k=min(top_k, len(entry["labels_tr"])))
            items = [{"label": entry["labels_tr"][int(i)], "confidence": round(float(p), 4)} for p, i in zip(vals, idxs)]
            results[key] = {"title_tr": entry["title_tr"], "top_label": items[0]["label"], "confidence": items[0]["confidence"], "top_k": items}
        return results

    @torch.no_grad()
    def predict_supervised(self, image_emb, top_k=3):
        if not self.supervised_loaded:
            return {}
        logits_dict = self.supervised_model(image_emb.to(self.device).float().reshape(1, -1))
        results = {}
        for task, logits in logits_dict.items():
            probs = F.softmax(logits, dim=-1).squeeze(0)
            id2label = self.label_encoders.get(task, {}).get("id2label", {})
            vals, idxs = torch.topk(probs, k=min(top_k, probs.shape[0]))
            items = []
            for p, i in zip(vals, idxs):
                en = id2label.get(str(int(i)), str(int(i)))
                tr = TRANSLATION_MAPS.get(task, {}).get(en, en)
                items.append({"label_en": en, "label_tr": tr, "confidence": round(float(p), 4)})
            results[task] = {"top_label_en": items[0]["label_en"], "top_label_tr": items[0]["label_tr"], "confidence": items[0]["confidence"], "top_k": items}
        return results

    def _fuse(self, cv_info, zs, sup):
        # 1) Kategori
        zs_cat = zs.get("category_fine", {})
        sup_cat = sup.get("articleType")
        if sup_cat and not (sup_cat["confidence"] < 0.45 and zs_cat.get("confidence", 0) >= 0.50):
            kategori, sup_cat_en = sup_cat["top_label_tr"], sup_cat["top_label_en"]
        else:
            kategori, sup_cat_en = zs_cat.get("top_label", "Kıyafet"), (sup_cat["top_label_en"] if sup_cat else None)

        is_bottoms = kategori in BOTTOMS_TR or sup_cat_en in BOTTOMS_EN
        is_accessory = kategori in ACCESSORIES_TR or sup_cat_en in ACCESSORIES_EN

        # 2) Renk (OpenCV + Model)
        cv_color = cv_info.get("primary_color_tr")
        cv_color = None if cv_color in (None, "Bilinmiyor") else cv_color
        sup_color = sup["baseColour"]["top_label_tr"] if "baseColour" in sup else None
        primary_color = cv_color or sup_color or "Belirsiz"
        renk_display = f"{cv_color} (Model: {sup_color})" if (cv_color and sup_color and cv_color.lower() != sup_color.lower()) else primary_color

        # 3) Kol, Desen, Kumaş, Yaka, Kalıp (denetimli başlık varsa öncelikli)
        pick = lambda k, zs_k: sup[k]["top_label_tr"] if (k in sup and sup[k]["confidence"] >= 0.50) else zs.get(zs_k, {}).get("top_label", "Belirtilmedi")
        desen, kumas = pick("pattern", "pattern"), pick("fabric", "fabric")
        if is_accessory:
            kol_boyu, yaka, kalip, omit_sleeve = "Uygulanmaz", "Uygulanmaz", "Uygulanmaz", True
        elif is_bottoms:
            kol_boyu, yaka, kalip, omit_sleeve = "Alt Giyim (Yok)", "Alt Giyim (Yok)", zs.get("fit", {}).get("top_label", "Belirtilmedi"), True
        else:
            kol_boyu = pick("sleeve_length", "sleeve_length")
            omit_sleeve = kol_boyu == "Alt Giyim (Kol Yok)"
            yaka, kalip = zs.get("neckline", {}).get("top_label", "Belirtilmedi"), zs.get("fit", {}).get("top_label", "Belirtilmedi")

        mevsim = sup["season"]["top_label_tr"] if "season" in sup else "Belirtilmedi"
        kullanim = sup["usage"]["top_label_tr"] if "usage" in sup else "Belirtilmedi"
        cinsiyet = sup["gender"]["top_label_tr"] if "gender" in sup else "Belirtilmedi"

        # Özet cümlesi ve rozetler
        parts = [p for p in [primary_color if primary_color != "Belirsiz" else "", "" if omit_sleeve else kol_boyu, "Düz" if desen == "Düz / Desensiz" else desen, kumas] if p and p != "Belirtilmedi"]
        summary = f"{', '.join(parts)} {kategori}".strip() if parts else kategori
        if kullanim != "Belirtilmedi":
            summary += f" — {kullanim}"
        if cinsiyet != "Belirtilmedi":
            summary += f" ({cinsiyet})"

        skip = {"", "Belirtilmedi", "Belirsiz", "Bel / Alt Giyim", "Alt Giyim (Yok)", "Uygulanmaz"}
        raw_tags = [kategori, primary_color, sup_color or "", "" if omit_sleeve else kol_boyu, desen, kumas, yaka, kalip, kullanim, cinsiyet]
        tags = list(dict.fromkeys(t for t in raw_tags if t not in skip))

        headline = {"kategori": kategori, "renk": renk_display, "kol_boyu": kol_boyu, "desen": desen, "kumas": kumas, "yaka": yaka, "kalip": kalip, "mevsim": mevsim, "kullanim": kullanim, "cinsiyet": cinsiyet}
        return summary, tags, headline

    def analyze(self, pil_image):
        rgb = pil_image.convert("RGB")
        cv_info = run_cv_pipeline(rgb)
        emb = self.backbone.encode_images([rgb])
        zs = self.predict_zero_shot(emb)

        sup_in = emb
        if self.supervised_loaded and self.supervised_model.input_dim == config.HYBRID_FEATURE_DIM:
            color_vec = torch.from_numpy(extract_color_feature_vector(rgb)).float().unsqueeze(0)
            sup_in = torch.cat([emb, color_vec], dim=-1)
        sup = self.predict_supervised(sup_in)

        summary, tags, headline = self._fuse(cv_info, zs, sup)
        return {
            "summary_tr": summary, "tags_tr": tags, "headline_attributes": headline,
            "supervised_loaded": self.supervised_loaded, "supervised_predictions": sup,
            "zero_shot_attributes": zs, "cv_analysis": cv_info,
        }

    def analyze_batch(self, pil_images):
        return [self.analyze(img) for img in pil_images]
