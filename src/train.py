"""Çoklu görevli kıyafet sınıflandırıcı (MultiTaskFashionNet) eğitim ve grafik üretim betiği."""

import argparse
import copy
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from src.dataset import FashionEmbeddingDataset, build_label_encoders, encode_labels, save_label_encoders
from src.image_processing import extract_color_feature_vector
from src.model import FashionCLIPBackbone, MultiTaskFashionNet

TASK_WEIGHTS = {"articleType": 1.5, "baseColour": 1.2, "season": 1.0, "usage": 1.0, "gender": 1.0}
TASK_TITLES_TR = {"articleType": "Kıyafet Türü", "baseColour": "Ana Renk", "season": "Mevsim", "usage": "Kullanım Tarzı", "gender": "Cinsiyet"}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_hybrid_features(backbone, df, split_name, batch_size=32):
    """Her görsel için 512-dim FashionCLIP + 48-dim OpenCV renk histogramı = 560-dim vektör çıkarır."""
    chunks = []
    for start in tqdm(range(0, len(df), batch_size), desc=f"Hibrit gömme [{split_name}]", unit="yığın"):
        images, color_vecs = [], []
        for _, row in df.iloc[start : start + batch_size].iterrows():
            path = config.DATA_DIR / str(row["image_path"])
            if not path.exists():
                path = config.IMAGES_DIR / f"{row['id']}.jpg"
            with Image.open(path) as img:
                rgb = img.convert("RGB")
                images.append(rgb)
                color_vecs.append(extract_color_feature_vector(rgb))
        clip_emb = backbone.encode_images(images, batch_size=batch_size).cpu()
        color_t = torch.from_numpy(np.stack(color_vecs, axis=0)).float()
        chunks.append(torch.cat([clip_emb, color_t], dim=-1))
    return torch.cat(chunks, dim=0)


def load_or_extract_embeddings(train_df, val_df, test_df, recompute=False):
    cache = config.EMBEDDINGS_CACHE_PATH
    if cache.exists() and not recompute:
        data = torch.load(cache, map_location="cpu", weights_only=True)
        if data["train"].shape == (len(train_df), config.HYBRID_FEATURE_DIM) and len(data["val"]) == len(val_df) and len(data["test"]) == len(test_df):
            print(f"[BİLGİ] Önbellekten gömmeler yüklendi: {cache}")
            return data

    backbone = FashionCLIPBackbone()
    data = {
        "train": extract_hybrid_features(backbone, train_df, "train"),
        "val": extract_hybrid_features(backbone, val_df, "val"),
        "test": extract_hybrid_features(backbone, test_df, "test"),
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, cache)
    return data


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device):
    model.eval()
    total_loss, total_n = 0.0, 0
    y_true = {t: [] for t in config.SUPERVISED_TASKS}
    y_pred = {t: [] for t in config.SUPERVISED_TASKS}

    for emb, labels in loader:
        emb = emb.to(device)
        outs = model(emb)
        loss = sum(TASK_WEIGHTS[t] * criterion(outs[t], labels[t].to(device)) for t in config.SUPERVISED_TASKS)
        total_loss += loss.item() * emb.size(0)
        total_n += emb.size(0)
        for t in config.SUPERVISED_TASKS:
            y_true[t].extend(labels[t].tolist())
            y_pred[t].extend(outs[t].argmax(dim=1).cpu().tolist())

    y_true_np = {t: np.array(v) for t, v in y_true.items()}
    y_pred_np = {t: np.array(v) for t, v in y_pred.items()}
    acc = {t: float(accuracy_score(y_true_np[t], y_pred_np[t])) for t in config.SUPERVISED_TASKS}
    return total_loss / max(total_n, 1), acc, y_true_np, y_pred_np


def save_plots(history, test_metrics, y_true, y_pred, encoders):
    config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    ep = range(1, len(history["train_loss"]) + 1)

    # 1) Kayıp & Doğruluk Eğrisi
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    ax[0].plot(ep, history["train_loss"], label="Eğitim Kaybı", color="#2563EB", lw=2)
    ax[0].plot(ep, history["val_loss"], label="Doğrulama Kaybı", color="#DC2626", lw=2, ls="--")
    ax[0].set_title("Eğitim ve Doğrulama Kaybı"); ax[0].set_xlabel("Epoch"); ax[0].grid(alpha=0.4); ax[0].legend()
    ax[1].plot(ep, [v * 100 for v in history["val_acc_mean"]], label="Ortalama Doğruluk", color="#059669", lw=2)
    ax[1].plot(ep, [v * 100 for v in history["val_acc_per_task"]["articleType"]], label="Kıyafet Türü", color="#7C3AED", lw=2, ls="-.")
    ax[1].set_title("Doğrulama Doğruluğu (%)"); ax[1].set_xlabel("Epoch"); ax[1].set_ylim(0, 105); ax[1].grid(alpha=0.4); ax[1].legend()
    plt.tight_layout(); fig.savefig(config.PLOTS_DIR / "loss_accuracy_curves.png", bbox_inches="tight"); plt.close(fig)

    # 2) Görev Bazlı Accuracy & Macro-F1
    tasks = config.SUPERVISED_TASKS
    x = np.arange(len(tasks))
    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    ax.bar(x - 0.18, [test_metrics[t]["accuracy"] * 100 for t in tasks], 0.36, label="Doğruluk (%)", color="#2563EB")
    ax.bar(x + 0.18, [test_metrics[t]["macro_f1"] * 100 for t in tasks], 0.36, label="Makro-F1 (%)", color="#10B981")
    ax.set_xticks(x); ax.set_xticklabels([TASK_TITLES_TR[t] for t in tasks]); ax.set_ylim(0, 110); ax.grid(axis="y", alpha=0.4); ax.legend()
    plt.tight_layout(); fig.savefig(config.PLOTS_DIR / "task_f1_comparison.png", bbox_inches="tight"); plt.close(fig)

    # 3) Karışıklık Matrisi
    id2art = encoders["articleType"]["id2label"]
    names = [config.ARTICLE_TYPE_TR.get(id2art[str(i)], id2art[str(i)]) for i in range(len(id2art))]
    cm = confusion_matrix(y_true["articleType"], y_pred["articleType"], labels=list(range(len(names))))
    fig, ax = plt.subplots(figsize=(10, 8), dpi=150)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right"); ax.set_yticklabels(names)
    ax.set_title("Kıyafet Türü Karışıklık Matrisi"); plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout(); fig.savefig(config.PLOTS_DIR / "article_confusion_matrix.png", bbox_inches="tight"); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="MultiTaskFashionNet eğitim betiği.")
    parser.add_argument("--epochs", type=int, default=config.TRAIN_CONFIG["epochs"])
    parser.add_argument("--batch-size", type=int, default=config.TRAIN_CONFIG["batch_size"])
    parser.add_argument("--lr", type=float, default=config.TRAIN_CONFIG["learning_rate"])
    parser.add_argument("--recompute-embeddings", action="store_true")
    args = parser.parse_args()

    set_seed(config.TRAIN_CONFIG["seed"])
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df = pd.read_csv(config.TRAIN_CSV), pd.read_csv(config.VAL_CSV), pd.read_csv(config.TEST_CSV)
    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    encoders = build_label_encoders(all_df, config.SUPERVISED_TASKS)
    save_label_encoders(encoders, config.LABEL_ENCODERS_PATH)

    embs = load_or_extract_embeddings(train_df, val_df, test_df, recompute=args.recompute_embeddings)
    train_loader = DataLoader(FashionEmbeddingDataset(embs["train"], encode_labels(train_df, encoders)), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(FashionEmbeddingDataset(embs["val"], encode_labels(val_df, encoders)), batch_size=args.batch_size)
    test_loader = DataLoader(FashionEmbeddingDataset(embs["test"], encode_labels(test_df, encoders)), batch_size=args.batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = {t: len(encoders[t]["label2id"]) for t in config.SUPERVISED_TASKS}
    model = MultiTaskFashionNet(embs["train"].shape[1], num_classes, config.TRAIN_CONFIG["hidden_dim"], config.TRAIN_CONFIG["dropout"]).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=config.TRAIN_CONFIG["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = {"train_loss": [], "val_loss": [], "val_acc_mean": [], "val_acc_per_task": {t: [] for t in config.SUPERVISED_TASKS}}
    best_acc, best_state = -1.0, None

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss, tr_n = 0.0, 0
        for emb, labels in train_loader:
            emb = emb.to(device)
            optimizer.zero_grad()
            outs = model(emb)
            loss = sum(TASK_WEIGHTS[t] * criterion(outs[t], labels[t].to(device)) for t in config.SUPERVISED_TASKS)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * emb.size(0)
            tr_n += emb.size(0)
        scheduler.step()

        val_loss, val_acc, _, _ = evaluate_loader(model, val_loader, criterion, device)
        val_mean = float(np.mean(list(val_acc.values())))
        history["train_loss"].append(tr_loss / max(tr_n, 1))
        history["val_loss"].append(val_loss)
        history["val_acc_mean"].append(val_mean)
        for t in config.SUPERVISED_TASKS:
            history["val_acc_per_task"][t].append(val_acc[t])

        if val_mean > best_acc:
            best_acc, best_state = val_mean, copy.deepcopy(model.state_dict())
        print(f"Epoch {epoch:02d}/{args.epochs} | Val Mean Acc: {val_mean*100:.2f}% | ArticleType: {val_acc['articleType']*100:.2f}%")

    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "input_dim": embs["train"].shape[1], "num_classes_dict": num_classes, "hidden_dim": config.TRAIN_CONFIG["hidden_dim"], "dropout": config.TRAIN_CONFIG["dropout"], "best_val_acc": best_acc}, config.MODEL_CHECKPOINT_PATH)

    _, test_acc, y_true, y_pred = evaluate_loader(model, test_loader, criterion, device)
    test_metrics = {t: {"accuracy": test_acc[t], "macro_f1": float(f1_score(y_true[t], y_pred[t], average="macro", zero_division=0))} for t in config.SUPERVISED_TASKS}
    payload = {
        "dataset_stats": {"total": len(all_df), "train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "hyperparameters": {"epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr, "hidden_dim": config.TRAIN_CONFIG["hidden_dim"]},
        "history": history, "test_metrics": test_metrics,
        "class_distribution": {t: all_df[t].value_counts().to_dict() for t in config.SUPERVISED_TASKS},
    }
    config.TRAINING_METRICS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    save_plots(history, test_metrics, y_true, y_pred, encoders)
    print(f"[BAŞARILI] Eğitim tamamlandı! Ortalama Test Doğruluğu: {np.mean([v['accuracy'] for v in test_metrics.values()])*100:.2f}%")


if __name__ == "__main__":
    main()
