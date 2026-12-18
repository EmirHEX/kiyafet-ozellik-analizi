"""Proje genelinde kullanılan dosya yolları, sabitler ve etiket sözlükleri."""

from pathlib import Path

# Dizin ve dosya yolları
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "fashion_dataset"
IMAGES_DIR = DATA_DIR / "images"
MODELS_DIR = BASE_DIR / "models"
PLOTS_DIR = MODELS_DIR / "plots"

METADATA_CSV = DATA_DIR / "metadata.csv"
TRAIN_CSV = DATA_DIR / "train.csv"
VAL_CSV = DATA_DIR / "val.csv"
TEST_CSV = DATA_DIR / "test.csv"

EMBEDDINGS_CACHE_PATH = MODELS_DIR / "fashionclip_embeddings.pt"
MODEL_CHECKPOINT_PATH = MODELS_DIR / "fashion_multihead.pt"
FINETUNED_CLIP_DIR = MODELS_DIR / "fashionclip_finetuned"
LABEL_ENCODERS_PATH = MODELS_DIR / "label_encoders.json"
TRAINING_METRICS_PATH = MODELS_DIR / "training_metrics.json"

# Önceden eğitilmiş model ve veri seti adları
PRETRAINED_MODEL_NAME = "patrickjohncyh/fashion-clip"
HF_DATASET_NAME = "benitomartin/fashion-product-images-small-384x512"

# Hibrit özellik boyutları (512 FashionCLIP + 48 OpenCV renk histogramı)
CLIP_EMBED_DIM = 512
COLOR_HIST_DIM = 48
HYBRID_FEATURE_DIM = CLIP_EMBED_DIM + COLOR_HIST_DIM

# Veri seti ayarları
DEFAULT_DATASET_SIZE = 6000
TARGET_ARTICLE_TYPES = [
    "Tshirts",
    "Shirts",
    "Jackets",
    "Sweaters",
    "Sweatshirts",
    "Jeans",
    "Trousers",
    "Dresses",
    "Tops",
    "Shorts",
    "Kurtas",
    "Track Pants",
    "Skirts",
    "Coats",
]

# Yakın renk tonlarını ana renklere birleştirme haritası
COLOR_MERGE_MAP = {
    "Grey Melange": "Grey",
    "Charcoal": "Grey",
    "Silver": "Grey",
    "Steel": "Grey",
    "Off White": "White",
    "Cream": "Beige",
    "Khaki": "Beige",
    "Tan": "Beige",
    "Nude": "Beige",
    "Skin": "Beige",
    "Burgundy": "Maroon",
    "Wine": "Maroon",
    "Sea Green": "Green",
    "Fluorescent Green": "Green",
    "Lime Green": "Green",
    "Teal": "Blue",
    "Turquoise Blue": "Blue",
    "Coral": "Pink",
    "Peach": "Pink",
    "Magenta": "Pink",
    "Rose": "Pink",
    "Mustard": "Yellow",
    "Gold": "Yellow",
    "Rust": "Orange",
    "Copper": "Orange",
    "Lavender": "Purple",
    "Mauve": "Purple",
    "Coffee Brown": "Brown",
    "Taupe": "Brown",
    "Mushroom Brown": "Brown",
    "Bronze": "Brown",
}

# Eğitim hiperparametreleri
TRAIN_CONFIG = {
    "seed": 42,
    "batch_size": 128,
    "epochs": 35,
    "learning_rate": 1.5e-3,
    "weight_decay": 1e-2,
    "hidden_dim": 768,
    "dropout": 0.3,
    "val_ratio": 0.15,
    "test_ratio": 0.15,
}

# Denetimli çoklu görev başlıkları
SUPERVISED_TASKS = ["articleType", "baseColour", "season", "usage", "gender"]

# Türkçe etiket çevirileri
ARTICLE_TYPE_TR = {
    "Tshirts": "Tişört",
    "Shirts": "Gömlek",
    "Jackets": "Ceket / Mont",
    "Coats": "Kaban / Mont",
    "Sweaters": "Kazak / Triko",
    "Sweatshirts": "Sweatshirt",
    "Cardigans": "Hırka",
    "Jeans": "Kot Pantolon",
    "Trousers": "Kumaş Pantolon",
    "Track Pants": "Eşofman Altı",
    "Dresses": "Elbise",
    "Tops": "Bluz / Üst",
    "Shorts": "Şort",
    "Skirts": "Etek",
    "Kurtas": "Tunik / Uzun Üst",
    "Casual Shoes": "Günlük Ayakkabı",
    "Sports Shoes": "Spor Ayakkabı",
    "Formal Shoes": "Klasik Ayakkabı",
    "Heels": "Topuklu Ayakkabı",
    "Sandals": "Sandalet",
    "Flip Flops": "Terlik",
    "Flats": "Babet / Düz Ayakkabı",
    "Backpacks": "Sırt Çantası",
    "Handbags": "El / Omuz Çantası",
    "Wallets": "Cüzdan",
    "Sunglasses": "Güneş Gözlüğü",
    "Watches": "Kol Saati",
    "Belts": "Kemer",
    "Caps": "Şapka / Kep",
    "Ties": "Kravat",
    "Scarves": "Atkı / Şal",
    "Socks": "Çorap",
}

COLOR_TR = {
    "Black": "Siyah",
    "White": "Beyaz",
    "Blue": "Mavi",
    "Navy Blue": "Lacivert",
    "Red": "Kırmızı",
    "Grey": "Gri",
    "Green": "Yeşil",
    "Pink": "Pembe",
    "Yellow": "Sarı",
    "Purple": "Mor",
    "Orange": "Turuncu",
    "Brown": "Kahverengi",
    "Beige": "Bej",
    "Maroon": "Bordo",
    "Olive": "Haki",
    "Turquoise Blue": "Turkuaz",
    "Peach": "Şeftali",
    "Cream": "Krem",
    "Multi": "Çok Renkli",
    "Charcoal": "Antrasit",
    "Off White": "Kırık Beyaz",
    "Teal": "Petrol Yeşili",
    "Khaki": "Haki / Bej",
    "Lavender": "Lavanta",
    "Magenta": "Fuşya / Magenta",
    "Mustard": "Hardal",
    "Burgundy": "Bordo",
    "Coral": "Mercan",
    "Rust": "Kiremit / Pas",
    "Sea Green": "Su Yeşili",
    "Grey Melange": "Melanj Gri",
}

SEASON_TR = {
    "Summer": "Yaz",
    "Winter": "Kış",
    "Fall": "Sonbahar",
    "Spring": "İlkbahar",
}

USAGE_TR = {
    "Casual": "Günlük",
    "Formal": "Resmi / Klasik",
    "Sports": "Spor",
    "Ethnic": "Etnik / Geleneksel",
    "Smart Casual": "Şık Günlük",
    "Party": "Parti / Abiye",
}

GENDER_TR = {
    "Men": "Erkek",
    "Women": "Kadın",
    "Boys": "Erkek Çocuk",
    "Girls": "Kız Çocuk",
    "Unisex": "Unisex",
}

# Zero-shot analiz için (Türkçe etiket, İngilizce CLIP metni) çiftleri
ZERO_SHOT_ATTRIBUTES = {
    "category_fine": {
        "title_tr": "Detaylı Kıyafet Türü",
        "options": [
            ("Tişört", "a photo of a t-shirt"),
            ("Gömlek", "a photo of a button-down shirt"),
            ("Mont / Kaban", "a photo of a winter coat or puffer jacket"),
            ("Ceket / Blazer", "a photo of a jacket or blazer"),
            ("Kazak / Triko", "a photo of a knitted sweater or pullover"),
            ("Hırka", "a photo of a cardigan"),
            ("Sweatshirt / Kapüşonlu", "a photo of a hoodie or sweatshirt"),
            ("Elbise", "a photo of a dress"),
            ("Bluz", "a photo of a blouse or top"),
            ("Kot Pantolon", "a photo of denim jeans"),
            ("Kumaş Pantolon", "a photo of formal trousers or pants"),
            ("Eşofman Altı", "a photo of sweatpants or joggers"),
            ("Şort", "a photo of shorts"),
            ("Etek", "a photo of a skirt"),
            ("Yelek", "a photo of a vest or waistcoat"),
        ],
    },
    "sleeve_length": {
        "title_tr": "Kol Boyu",
        "options": [
            ("Kısa Kollu", "short sleeve clothing"),
            ("Uzun Kollu", "long sleeve clothing"),
            ("Kolsuz / Askılı", "sleeveless or tank top clothing"),
            ("Üç Çeyrek (3/4) Kollu", "three-quarter sleeve clothing"),
            ("Alt Giyim (Kol Yok)", "bottoms pants trousers skirt or shorts with no sleeves"),
        ],
    },
    "pattern": {
        "title_tr": "Desen",
        "options": [
            ("Düz / Desensiz", "solid plain single color fabric without pattern"),
            ("Çizgili", "striped pattern clothing with stripes"),
            ("Ekose / Kareli", "plaid checkered or tartan pattern clothing"),
            ("Çiçekli", "floral flower pattern clothing"),
            ("Baskılı / Logolu", "graphic print or logo printed clothing"),
            ("Puantiyeli", "polka dot spotted pattern clothing"),
            ("Kamuflaj", "camouflage pattern clothing"),
            ("Leopar / Hayvan Desenli", "animal print leopard pattern clothing"),
        ],
    },
    "fabric": {
        "title_tr": "Kumaş / Materyal",
        "options": [
            ("Triko / Örgü", "knitted wool knitwear sweater fabric"),
            ("Pamuklu", "cotton jersey fabric clothing"),
            ("Kot / Denim", "denim jeans fabric clothing"),
            ("Deri / Suni Deri", "leather or faux leather jacket fabric"),
            ("Şişme / Polyester (Mont)", "puffer quilted nylon waterproof coat fabric"),
            ("Keten", "linen woven breathable fabric"),
            ("Kadife / Fitilli Kadife", "velvet or corduroy fabric"),
            ("Saten / İpek", "satin or silk glossy fabric"),
            ("Polar / Yünlü", "fleece or thick wool fabric"),
        ],
    },
    "neckline": {
        "title_tr": "Yaka Tipi",
        "options": [
            ("Bisiklet Yaka", "crew neck round neckline clothing"),
            ("V Yaka", "v-neck neckline clothing"),
            ("Gömlek / Polo Yaka", "collared shirt or polo collar neckline"),
            ("Boğazlı / Balıkçı Yaka", "turtleneck high neck clothing"),
            ("Kapüşonlu", "hooded clothing with a hood"),
            ("Fermuarlı Dik Yaka", "zip-up stand collar jacket neckline"),
            ("Bel / Alt Giyim", "waistband of pants jeans shorts or skirt"),
        ],
    },
    "fit": {
        "title_tr": "Kalıp / Kesim",
        "options": [
            ("Dar Kesim (Slim Fit)", "slim fit tight fitted clothing"),
            ("Normal Kesim (Regular Fit)", "regular fit standard cut clothing"),
            ("Bol / Oversize Kesim", "oversized loose baggy fit clothing"),
        ],
    },
}

# OpenCV baskın renk eşleştirme için referans RGB değerleri
REFERENCE_COLORS_RGB = {
    "Siyah": (22, 22, 24),
    "Beyaz": (244, 244, 244),
    "Gri": (140, 140, 142),
    "Antrasit": (62, 65, 70),
    "Kırmızı": (200, 35, 45),
    "Bordo": (118, 22, 38),
    "Pembe": (235, 135, 170),
    "Fuşya": (195, 45, 125),
    "Turuncu": (230, 120, 35),
    "Sarı": (235, 205, 50),
    "Hardal": (195, 155, 45),
    "Yeşil": (45, 145, 70),
    "Koyu Yeşil": (28, 82, 46),
    "Haki": (105, 115, 65),
    "Turkuaz": (45, 175, 180),
    "Açık Mavi": (115, 175, 230),
    "Mavi": (42, 105, 200),
    "Lacivert": (24, 42, 92),
    "Mor": (122, 55, 160),
    "Koyu Mor": (72, 45, 98),
    "Lila": (175, 140, 210),
    "Kahverengi": (112, 68, 40),
    "Bej": (208, 190, 158),
    "Krem": (240, 232, 210),
}
