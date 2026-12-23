"""Hugging Face üzerinden HD moda veri setini indirip train/val/test olarak böler."""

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

INVALID = {"", "nan", "none", "null", "n/a", "na"}


def clean(val):
    text = "" if val is None else str(val).strip()
    return "" if text.lower() in INVALID else text


def download_and_prepare(limit, seed, force):
    csvs = [config.METADATA_CSV, config.TRAIN_CSV, config.VAL_CSV, config.TEST_CSV]
    if not force and all(p.exists() for p in csvs):
        print("[BİLGİ] Veri seti zaten mevcut. Yeniden indirmek için --force kullanın.")
        return

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    if force and config.IMAGES_DIR.exists():
        for old in config.IMAGES_DIR.glob("*.jpg"):
            old.unlink(missing_ok=True)
    config.IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    targets = set(config.TARGET_ARTICLE_TYPES)
    cap = max(limit // len(targets) + 200, 500) if limit >= 2000 else max(limit // len(targets) + 30, 150)
    stream = load_dataset(config.HF_DATASET_NAME, split="train", streaming=True)

    records, counts, seen = [], Counter(), set()
    pbar = tqdm(total=limit, desc="HD görseller indiriliyor", unit="örnek")
    for idx, row in enumerate(stream):
        if len(records) >= limit:
            break
        art = clean(row.get("articleType"))
        if art not in targets or counts[art] >= cap:
            continue
        col = config.COLOR_MERGE_MAP.get(clean(row.get("baseColour")), clean(row.get("baseColour")))
        sea, use, gen, img = clean(row.get("season")), clean(row.get("usage")), clean(row.get("gender")), row.get("image")
        if not (col and sea and use and gen) or img is None:
            continue

        rid = re.sub(r"[^A-Za-z0-9_-]", "_", clean(row.get("id")) or f"item_{idx}")
        if rid in seen:
            rid = f"{rid}_{idx}"
        seen.add(rid)

        try:
            (img if isinstance(img, Image.Image) else Image.fromarray(img)).convert("RGB").save(config.IMAGES_DIR / f"{rid}.jpg", "JPEG", quality=92)
        except Exception:
            continue

        records.append({
            "id": rid, "image_path": f"images/{rid}.jpg", "articleType": art,
            "baseColour": col, "season": sea, "usage": use, "gender": gen,
            "productDisplayName": clean(row.get("productDisplayName")) or f"{col} {art}",
        })
        counts[art] += 1
        pbar.update(1)
    pbar.close()

    df = pd.DataFrame(records)
    col_cnt = df["baseColour"].value_counts()
    df.loc[df["baseColour"].isin(col_cnt[col_cnt < 5].index), "baseColour"] = "Other"
    for task in config.SUPERVISED_TASKS:
        vc = df[task].value_counts()
        df = df[df[task].isin(vc[vc >= (7 if task == "articleType" else 5)].index)].reset_index(drop=True)

    # %70 Eğitim / %15 Doğrulama / %15 Test katmanlı bölünme
    train_df, temp_df = train_test_split(df, test_size=0.30, random_state=seed, stratify=df["articleType"])
    val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=seed, stratify=temp_df["articleType"])

    for frame, path in [(df, config.METADATA_CSV), (train_df, config.TRAIN_CSV), (val_df, config.VAL_CSV), (test_df, config.TEST_CSV)]:
        frame.reset_index(drop=True).to_csv(path, index=False, encoding="utf-8")

    print(f"[BAŞARILI] Toplam {len(df)} görsel kaydedildi (Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}).")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="HD moda veri setini indirir ve böler.")
    p.add_argument("--limit", type=int, default=config.DEFAULT_DATASET_SIZE)
    p.add_argument("--seed", type=int, default=config.TRAIN_CONFIG["seed"])
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    download_and_prepare(a.limit, a.seed, a.force)
