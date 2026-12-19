"""Derin öğrenme modeli (MultiTaskFashionNet) ve hibrit analiz motoru."""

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
    "Sandalet", "Terlik", "Babet / Düz Ayakkabı", "Sırt Çantası",
    "El / Omuz Çantası", "Cüzdan", "Güneş Gözlüğü", "Kol Saati",
    "Kemer", "Şapka / Kep", "Kravat", "Atkı / Şal", "Çorap",
}
ACCESSORIES_EN = {
    "Casual Shoes", "Sports Shoes", "Formal Shoes", "Heels", "Sandals",
    "Flip Flops", "Flats", "Backpacks", "Handbags", "Wallets",
    "Sunglasses", "Watches", "Belts", "Caps", "Ties", "Scarves", "Socks",
}


def _extract_tensor(out):
    """CLIP çıktısı ister Tensor ister BaseModelOutputWithPooling olsun tensörü alır."""
    if isinstance(out, torch.Tensor):
        return out
    for attr in ("image_embeds", "text_embeds", "pooler_output"):
        val = getattr(out, attr, None)
        if isinstance(val, torch.Tensor):
            return val
    return out[0]


def _get_cv_primary_color(cv_analysis):
    """OpenCV analiz sonucundan birincil Türkçe renk adını döndürür."""
    primary = cv_analysis.get("primary_color_tr")
    if primary and primary != "Bilinmiyor":
        return primary
    colors = cv_analysis.get("dominant_colors", [])
    if colors:
        return colors[0].get("name_tr")
    return None


class MultiTaskFashionNet(nn.Module):
    """FashionCLIP (ve opsiyonel renk histogramı) vektöründen çoklu görev tahmini yapan ağ."""

    def __init__(self, input_dim, num_classes_dict, hidden_dim=512, dropout=0.3):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes_dict = dict(num_classes_dict)
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout
        self.task_names = list(num_classes_dict.keys())

        # Paylaşılan giriş katmanı
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # İki adet artık (residual) blok
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res_block2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Her görev için ayrı çıkış başlığı
        self.heads = nn.ModuleDict(
            {task: nn.Linear(hidden_dim, n_cls) for task, n_cls in num_classes_dict.items()}
        )

    def forward(self, x):
        h = self.trunk(x)
        h = h + self.res_block(h)
        features = h + self.res_block2(h)
        return {task: head(features) for task, head in self.heads.items()}


class FashionCLIPBackbone:
    """FashionCLIP modelini yükler, görüntü ve metinler için L2-normalize gömmeler üretir."""

    def __init__(self, model_name=None, device=None):
        if model_name is not None:
            self.model_name = model_name
        elif config.FINETUNED_CLIP_DIR.exists() and any(config.FINETUNED_CLIP_DIR.iterdir()):
            self.model_name = str(config.FINETUNED_CLIP_DIR)
        else:
            self.model_name = config.PRETRAINED_MODEL_NAME

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.processor = CLIPProcessor.from_pretrained(self.model_name)
        self.model = CLIPModel.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def encode_images(self, images, batch_size=32):
        """PIL görüntü listesini (N, 512) boyutunda normalize CPU tensörüne çevirir."""
        if not images:
            return torch.empty((0, 512), dtype=torch.float32)

        all_embeddings = []
        for start in range(0, len(images), batch_size):
            batch = [img.convert("RGB") for img in images[start : start + batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            raw_out = self.model.get_image_features(**inputs)
            emb = _extract_tensor(raw_out).float()
            emb = F.normalize(emb, p=2, dim=-1)
            all_embeddings.append(emb.cpu())

        return torch.cat(all_embeddings, dim=0)

    @torch.no_grad()
    def encode_texts(self, texts):
        """Metin listesini (N, 512) boyutunda normalize gömme tensörüne çevirir."""
        if not texts:
            return torch.empty((0, 512), dtype=torch.float32, device=self.device)

        inputs = self.processor(
            text=texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        raw_out = self.model.get_text_features(**inputs)
        emb = _extract_tensor(raw_out).float()
        return F.normalize(emb, p=2, dim=-1)


class HybridFashionAnalyzer:
    """OpenCV analizi, FashionCLIP Zero-Shot ve denetimli MultiTaskFashionNet'i birleştirir."""

    _TRANSLATION_MAPS = {
        "articleType": config.ARTICLE_TYPE_TR,
        "baseColour": config.COLOR_TR,
        "season": config.SEASON_TR,
        "usage": config.USAGE_TR,
        "gender": config.GENDER_TR,
        "sleeve_length": {
            "Short Sleeve": "Kısa Kollu",
            "Long Sleeve": "Uzun Kollu",
            "Sleeveless": "Kolsuz / Askılı",
            "Three-Quarter": "Üç Çeyrek (3/4) Kollu",
        },
        "pattern": {
            "Solid": "Düz / Desensiz",
            "Striped": "Çizgili",
            "Plaid": "Ekose / Kareli",
            "Floral": "Çiçekli",
            "Graphic": "Baskılı / Logolu",
            "Polka Dot": "Puantiyeli",
            "Animal Print": "Leopar / Hayvan Desenli",
        },
        "fabric": {
            "Knit": "Triko / Örgü",
            "Cotton": "Pamuklu",
            "Denim": "Kot / Denim",
            "Leather": "Deri / Suni Deri",
            "Linen": "Keten",
            "Velvet": "Kadife / Fitilli Kadife",
            "Satin": "Saten / İpek",
            "Wool": "Polar / Yünlü",
        },
    }

    def __init__(self, device=None, load_supervised=True):
        self.backbone = FashionCLIPBackbone(device=device)
        self.device = self.backbone.device

        # Zero-shot metin gömmelerini bir kez hesaplayıp önbelleğe al
        self.zero_shot_cache = {}
        for attr_key, attr_cfg in config.ZERO_SHOT_ATTRIBUTES.items():
            labels_tr = [opt[0] for opt in attr_cfg["options"]]
            prompts_en = [opt[1] for opt in attr_cfg["options"]]
            self.zero_shot_cache[attr_key] = {
                "title_tr": attr_cfg["title_tr"],
                "labels_tr": labels_tr,
                "prompts_en": prompts_en,
                "text_embs": self.backbone.encode_texts(prompts_en),
            }

        self.supervised_model = None
        self.label_encoders = {}
        self.supervised_loaded = False

        if (
            load_supervised
            and config.MODEL_CHECKPOINT_PATH.exists()
            and config.LABEL_ENCODERS_PATH.exists()
        ):
            self._load_supervised_model()

    def _load_supervised_model(self):
        with open(config.LABEL_ENCODERS_PATH, "r", encoding="utf-8") as f:
            self.label_encoders = json.load(f)

        checkpoint = torch.load(
            config.MODEL_CHECKPOINT_PATH,
            map_location=self.device,
            weights_only=False,
        )

        input_dim = int(checkpoint.get("input_dim", 512))
        num_classes_dict = checkpoint.get("num_classes_dict")
        if num_classes_dict is None:
            num_classes_dict = {
                task: len(enc["id2label"]) for task, enc in self.label_encoders.items()
            }
        hidden_dim = int(checkpoint.get("hidden_dim", config.TRAIN_CONFIG["hidden_dim"]))
        dropout = float(checkpoint.get("dropout", config.TRAIN_CONFIG["dropout"]))

        model = MultiTaskFashionNet(
            input_dim=input_dim,
            num_classes_dict=num_classes_dict,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

        state_dict = checkpoint.get("state_dict") or checkpoint.get("model_state_dict") or checkpoint
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()

        self.supervised_model = model
        self.supervised_loaded = True

    @classmethod
    def _translate_label(cls, task, label):
        return cls._TRANSLATION_MAPS.get(task, {}).get(label, label)

    @torch.no_grad()
    def predict_zero_shot(self, image_emb, top_k=3):
        """Görüntü gömmesini metin gömmeleriyle karşılaştırarak zero-shot tahmin yapar."""
        emb = image_emb.to(self.device).float()
        if emb.ndim == 1:
            emb = emb.unsqueeze(0)
        emb = F.normalize(emb, p=2, dim=-1)

        results = {}
        for attr_key, entry in self.zero_shot_cache.items():
            logits = (emb @ entry["text_embs"].T) * 20.0
            probs = F.softmax(logits, dim=-1).squeeze(0)

            k = min(top_k, len(entry["labels_tr"]))
            top_probs, top_indices = torch.topk(probs, k=k)

            top_k_items = [
                {
                    "label": entry["labels_tr"][int(idx.item())],
                    "confidence": round(float(prob.item()), 4),
                }
                for prob, idx in zip(top_probs, top_indices)
            ]

            results[attr_key] = {
                "title_tr": entry["title_tr"],
                "top_label": top_k_items[0]["label"],
                "confidence": top_k_items[0]["confidence"],
                "top_k": top_k_items,
            }

        return results

    @torch.no_grad()
    def predict_supervised(self, image_emb, top_k=3):
        """Eğitilmiş MultiTaskFashionNet ile çoklu görev tahmini yapar."""
        if not self.supervised_loaded or self.supervised_model is None:
            return {}

        emb = image_emb.to(self.device).float()
        if emb.ndim == 1:
            emb = emb.unsqueeze(0)

        logits_dict = self.supervised_model(emb)
        results = {}

        for task, logits in logits_dict.items():
            probs = F.softmax(logits, dim=-1).squeeze(0)
            id2label = self.label_encoders.get(task, {}).get("id2label", {})

            k = min(top_k, int(probs.shape[0]))
            top_probs, top_indices = torch.topk(probs, k=k)

            top_k_items = []
            for prob, idx in zip(top_probs, top_indices):
                idx_int = int(idx.item())
                label_en = id2label.get(str(idx_int), str(idx_int))
                top_k_items.append(
                    {
                        "label_en": label_en,
                        "label_tr": self._translate_label(task, label_en),
                        "confidence": round(float(prob.item()), 4),
                    }
                )

            results[task] = {
                "top_label_en": top_k_items[0]["label_en"],
                "top_label_tr": top_k_items[0]["label_tr"],
                "confidence": top_k_items[0]["confidence"],
                "top_k": top_k_items,
            }

        return results

    def _fuse_attributes(self, cv_analysis, zero_shot, supervised):
        """Üç kaynağın tahminlerini tek bir Türkçe özet ve etiket listesinde birleştirir."""
        # 1) Kategori
        zs_cat_entry = zero_shot.get("category_fine", {})
        zs_cat = zs_cat_entry.get("top_label", "Kıyafet")
        zs_cat_conf = float(zs_cat_entry.get("confidence", 0.0))

        sup_cat_entry = supervised.get("articleType")
        sup_cat_en = sup_cat_entry["top_label_en"] if sup_cat_entry else None
        if sup_cat_entry is not None:
            if float(sup_cat_entry["confidence"]) < 0.45 and zs_cat_conf >= 0.50:
                kategori = zs_cat
            else:
                kategori = sup_cat_entry["top_label_tr"]
        else:
            kategori = zs_cat

        is_bottoms = kategori in BOTTOMS_TR or (sup_cat_en in BOTTOMS_EN if sup_cat_en else False)

        # 2) Renk (OpenCV baskın renk + denetimli model)
        cv_color = _get_cv_primary_color(cv_analysis)
        sup_color = supervised["baseColour"]["top_label_tr"] if "baseColour" in supervised else None
        primary_color = cv_color or sup_color or "Belirsiz"
        if cv_color and sup_color and cv_color.lower() != sup_color.lower():
            renk_display = f"{cv_color} (Model: {sup_color})"
        else:
            renk_display = primary_color

        # 3) Kol boyu, desen ve kumaş (8 başlıklı model varsa yüksek güvenli tahmini önceliklendir)
        sup_sleeve = supervised.get("sleeve_length")
        if sup_sleeve and float(sup_sleeve["confidence"]) >= 0.50:
            raw_sleeve = sup_sleeve["top_label_tr"]
        else:
            raw_sleeve = zero_shot.get("sleeve_length", {}).get("top_label", "Belirtilmedi")
        is_accessory = kategori in ACCESSORIES_TR or (sup_cat_en in ACCESSORIES_EN if sup_cat_en else False)

        if is_accessory:
            kol_boyu = "Uygulanmaz"
            omit_sleeve = True
        elif is_bottoms:
            kol_boyu = "Alt Giyim (Yok)"
            omit_sleeve = True
        else:
            omit_sleeve = raw_sleeve == "Alt Giyim (Kol Yok)"
            kol_boyu = raw_sleeve

        sup_pattern = supervised.get("pattern")
        if sup_pattern and float(sup_pattern["confidence"]) >= 0.50:
            desen = sup_pattern["top_label_tr"]
        else:
            desen = zero_shot.get("pattern", {}).get("top_label", "Belirtilmedi")

        sup_fabric = supervised.get("fabric")
        if sup_fabric and float(sup_fabric["confidence"]) >= 0.50:
            kumas = sup_fabric["top_label_tr"]
        else:
            kumas = zero_shot.get("fabric", {}).get("top_label", "Belirtilmedi")

        if is_accessory:
            yaka = "Uygulanmaz"
            kalip = "Uygulanmaz"
        elif is_bottoms:
            yaka = "Alt Giyim (Yok)"
            kalip = zero_shot.get("fit", {}).get("top_label", "Belirtilmedi")
        else:
            yaka = zero_shot.get("neckline", {}).get("top_label", "Belirtilmedi")
            kalip = zero_shot.get("fit", {}).get("top_label", "Belirtilmedi")

        mevsim = supervised["season"]["top_label_tr"] if "season" in supervised else "Belirtilmedi"
        kullanim = supervised["usage"]["top_label_tr"] if "usage" in supervised else "Belirtilmedi"
        cinsiyet = supervised["gender"]["top_label_tr"] if "gender" in supervised else "Belirtilmedi"

        # Türkçe özet cümlesi
        summary_parts = []
        if primary_color and primary_color != "Belirsiz":
            summary_parts.append(primary_color)
        if not omit_sleeve and kol_boyu != "Belirtilmedi":
            summary_parts.append(kol_boyu)
        if desen and desen != "Belirtilmedi":
            summary_parts.append("Düz" if desen == "Düz / Desensiz" else desen)
        if kumas and kumas != "Belirtilmedi":
            summary_parts.append(kumas)

        core_desc = ", ".join(summary_parts)
        summary_tr = f"{core_desc} {kategori}".strip() if core_desc else kategori

        meta_bits = [m for m in (kullanim,) if m != "Belirtilmedi"]
        if meta_bits:
            summary_tr += f" — {' / '.join(meta_bits)}"
        if cinsiyet != "Belirtilmedi":
            summary_tr += f" ({cinsiyet})"

        # Tekrarsız etiket listesi
        candidate_tags = [kategori, primary_color]
        if sup_color and sup_color.lower() != primary_color.lower():
            candidate_tags.append(sup_color)
        if not omit_sleeve and kol_boyu != "Belirtilmedi":
            candidate_tags.append(kol_boyu)
        if desen != "Belirtilmedi":
            candidate_tags.append(desen)
        if kumas != "Belirtilmedi":
            candidate_tags.append(kumas)
        if yaka not in ("Belirtilmedi", "Bel / Alt Giyim", "Alt Giyim (Yok)", "Uygulanmaz"):
            candidate_tags.append(yaka)
        if kalip not in ("Belirtilmedi", "Uygulanmaz"):
            candidate_tags.append(kalip)
        for meta_tag in (kullanim, cinsiyet):
            if meta_tag != "Belirtilmedi":
                candidate_tags.append(meta_tag)

        tags_tr = []
        for tag in candidate_tags:
            if tag and tag != "Belirsiz" and tag not in tags_tr:
                tags_tr.append(tag)

        headline_attributes = {
            "kategori": kategori,
            "renk": renk_display,
            "kol_boyu": kol_boyu,
            "desen": desen,
            "kumas": kumas,
            "yaka": yaka,
            "kalip": kalip,
            "mevsim": mevsim,
            "kullanim": kullanim,
            "cinsiyet": cinsiyet,
        }

        return summary_tr, tags_tr, headline_attributes

    def analyze(self, pil_image):
        """Tek bir kıyafet görüntüsü üzerinde tam hibrit analiz yapar."""
        rgb_image = pil_image.convert("RGB")

        cv_analysis = run_cv_pipeline(rgb_image)
        image_emb = self.backbone.encode_images([rgb_image])
        zero_shot = self.predict_zero_shot(image_emb)

        # Model 560 boyutlu hibrit giriş bekliyorsa 48 boyutlu renk histogramını ekle
        sup_input = image_emb
        if (
            self.supervised_loaded
            and self.supervised_model is not None
            and self.supervised_model.input_dim == config.HYBRID_FEATURE_DIM
        ):
            color_vec = torch.from_numpy(extract_color_feature_vector(rgb_image)).float().unsqueeze(0)
            sup_input = torch.cat([image_emb, color_vec], dim=-1)

        supervised = self.predict_supervised(sup_input)
        summary_tr, tags_tr, headline_attributes = self._fuse_attributes(
            cv_analysis, zero_shot, supervised
        )

        return {
            "summary_tr": summary_tr,
            "tags_tr": tags_tr,
            "headline_attributes": headline_attributes,
            "supervised_loaded": self.supervised_loaded,
            "supervised_predictions": supervised,
            "zero_shot_attributes": zero_shot,
            "cv_analysis": cv_analysis,
        }

    def analyze_batch(self, pil_images):
        """Birden fazla görüntüyü sırayla analiz eder."""
        return [self.analyze(img) for img in pil_images]
