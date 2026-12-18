# Hugging Face üzerinden kıyafet veri setini indirip eğitim/doğrulama/test olarak böler.

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from datasets import load_dataset
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

import config

INVALID_STRINGS = {"", "nan", "none", "null", "n/a", "na"}


def clean_str(value):
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in INVALID_STRINGS:
        return ""
    return text


def sanitize_id(raw_id, fallback_idx):
    text = clean_str(raw_id)
    if not text:
        return f"item_{fallback_idx}"
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", text)
    return safe or f"item_{fallback_idx}"


def parse_args():
    parser = argparse.ArgumentParser(description="Kıyafet veri setini indirir ve böler.")
    parser.add_argument(
        "--limit",
        type=int,
        default=config.DEFAULT_DATASET_SIZE,
        help=f"İndirilecek örnek sayısı (varsayılan: {config.DEFAULT_DATASET_SIZE})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.TRAIN_CONFIG["seed"],
        help=f"Rastgelelik tohumu (varsayılan: {config.TRAIN_CONFIG['seed']})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Dosyalar zaten varsa bile yeniden indir.",
    )
    return parser.parse_args()


def print_summary(df, train_df, val_df, test_df):
    print("\nVERİ SETİ ÖZETİ")
    print(f"Toplam örnek  : {len(df)}")
    print(f"Eğitim (Train): {len(train_df)} ({len(train_df) / len(df) * 100:.1f}%)")
    print(f"Doğrulama     : {len(val_df)} ({len(val_df) / len(df) * 100:.1f}%)")
    print(f"Test          : {len(test_df)} ({len(test_df) / len(df) * 100:.1f}%)")

    for task in config.SUPERVISED_TASKS:
        counts = df[task].value_counts()
        print(f"\n[{task}] - {len(counts)} sınıf:")
        for label, cnt in counts.items():
            print(f"  {label:<24s}: {cnt:>5d}")
    print()


def download_and_prepare(limit, seed, force):
    existing_csvs = [
        config.METADATA_CSV,
        config.TRAIN_CSV,
        config.VAL_CSV,
        config.TEST_CSV,
    ]
    if not force and all(p.exists() for p in existing_csvs):
        print("[BİLGİ] Veri seti dosyaları zaten mevcut. Yeniden indirmek için --force kullanın.")
        df = pd.read_csv(config.METADATA_CSV)
        train_df = pd.read_csv(config.TRAIN_CSV)
        val_df = pd.read_csv(config.VAL_CSV)
        test_df = pd.read_csv(config.TEST_CSV)
        print_summary(df, train_df, val_df, test_df)
        return

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    if force and config.IMAGES_DIR.exists():
        for old_img in config.IMAGES_DIR.glob("*.jpg"):
            try:
                old_img.unlink()
            except OSError:
                pass
    config.IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    # Her kıyafet türü için üst sınır belirleyip dengeli örnek topla
    target_set = set(config.TARGET_ARTICLE_TYPES)
    num_targets = len(config.TARGET_ARTICLE_TYPES)
    if limit >= 2000:
        per_class_cap = max(limit // num_targets + 200, 500)
    elif limit >= 500:
        per_class_cap = max(limit // num_targets + 30, 150)
    else:
        per_class_cap = max(limit // num_targets + 5, 10)

    print(f"[BİLGİ] '{config.HF_DATASET_NAME}' indiriliyor (hedef={limit}, sınıf sınırı={per_class_cap})...")
    stream = load_dataset(config.HF_DATASET_NAME, split="train", streaming=True)

    records = []
    class_counts = Counter()
    seen_ids = set()

    pbar = tqdm(total=limit, desc="Görseller indiriliyor", unit="örnek")
    for idx, row in enumerate(stream):
        if len(records) >= limit:
            break

        article_type = clean_str(row.get("articleType"))
        if article_type not in target_set:
            continue
        if class_counts[article_type] >= per_class_cap:
            continue

        base_colour = clean_str(row.get("baseColour"))
        base_colour = config.COLOR_MERGE_MAP.get(base_colour, base_colour)
        season = clean_str(row.get("season"))
        usage = clean_str(row.get("usage"))
        gender = clean_str(row.get("gender"))
        if not (base_colour and season and usage and gender):
            continue

        img = row.get("image")
        if img is None:
            continue

        row_id = sanitize_id(row.get("id"), idx)
        if row_id in seen_ids:
            row_id = f"{row_id}_{idx}"
        seen_ids.add(row_id)

        image_filename = f"{row_id}.jpg"
        image_full_path = config.IMAGES_DIR / image_filename
        image_rel_path = f"images/{image_filename}"

        try:
            if not isinstance(img, Image.Image):
                img = Image.fromarray(img)
            img.convert("RGB").save(image_full_path, format="JPEG", quality=92)
        except Exception:
            continue

        display_name = clean_str(row.get("productDisplayName")) or f"{base_colour} {article_type}"

        records.append({
            "id": row_id,
            "image_path": image_rel_path,
            "articleType": article_type,
            "baseColour": base_colour,
            "season": season,
            "usage": usage,
            "gender": gender,
            "productDisplayName": display_name,
        })
        class_counts[article_type] += 1
        pbar.update(1)

    pbar.close()

    if not records:
        raise RuntimeError("Hiç geçerli örnek indirilemedi. İnternet bağlantısını kontrol edin.")

    df = pd.DataFrame(records)

    # 5'ten az örneği olan nadir renkleri 'Other' olarak birleştir
    color_counts = df["baseColour"].value_counts()
    rare_colors = set(color_counts[color_counts < 5].index)
    if rare_colors:
        df.loc[df["baseColour"].isin(rare_colors), "baseColour"] = "Other"

    # Katmanlı bölünmede sorun çıkmaması için çok az örneği olan sınıfları ele
    for task in config.SUPERVISED_TASKS:
        min_required = 7 if task == "articleType" else 5
        counts = df[task].value_counts()
        valid_labels = counts[counts >= min_required].index
        if len(valid_labels) < len(counts):
            if df[df[task].isin(valid_labels)].shape[0] < max(30, int(len(df) * 0.5)):
                valid_labels = counts[counts >= 3].index
            df = df[df[task].isin(valid_labels)].reset_index(drop=True)

    art_counts = df["articleType"].value_counts()
    df = df[df["articleType"].isin(art_counts[art_counts >= 3].index)].reset_index(drop=True)

    # %70 eğitim, %15 doğrulama, %15 test olacak şekilde katmanlı böl
    val_ratio = config.TRAIN_CONFIG["val_ratio"]
    test_ratio = config.TRAIN_CONFIG["test_ratio"]
    temp_ratio = val_ratio + test_ratio

    train_df, temp_df = train_test_split(
        df,
        test_size=temp_ratio,
        random_state=seed,
        stratify=df["articleType"],
    )

    test_relative_ratio = test_ratio / temp_ratio
    temp_min_count = temp_df["articleType"].value_counts().min()
    stratify_temp = temp_df["articleType"] if temp_min_count >= 2 else None

    val_df, test_df = train_test_split(
        temp_df,
        test_size=test_relative_ratio,
        random_state=seed,
        stratify=stratify_temp,
    )

    df = df.reset_index(drop=True)
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    columns = [
        "id",
        "image_path",
        "articleType",
        "baseColour",
        "season",
        "usage",
        "gender",
        "productDisplayName",
    ]
    df[columns].to_csv(config.METADATA_CSV, index=False, encoding="utf-8")
    train_df[columns].to_csv(config.TRAIN_CSV, index=False, encoding="utf-8")
    val_df[columns].to_csv(config.VAL_CSV, index=False, encoding="utf-8")
    test_df[columns].to_csv(config.TEST_CSV, index=False, encoding="utf-8")

    print(f"[BAŞARILI] CSV dosyaları '{config.DATA_DIR}' klasörüne kaydedildi.")
    print_summary(df, train_df, val_df, test_df)


def main():
    args = parse_args()
    download_and_prepare(limit=args.limit, seed=args.seed, force=args.force)


if __name__ == "__main__":
    main()
