# Çoklu görevli kıyafet sınıflandırıcı eğitim betiği.
# FashionCLIP (512) + renk histogramı (48) = 560 boyutlu hibrit vektörle MultiTaskFashionNet eğitir.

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
from src.dataset import (
    FashionEmbeddingDataset,
    build_label_encoders,
    encode_labels,
    save_label_encoders,
)
from src.image_processing import extract_color_feature_vector
from src.model import FashionCLIPBackbone, MultiTaskFashionNet

# Görev bazlı kayıp ağırlıkları
TASK_WEIGHTS = {
    "articleType": 1.5,
    "baseColour": 1.2,
    "season": 1.0,
    "usage": 1.0,
    "gender": 1.0,
}

TASK_TITLES_TR = {
    "articleType": "Kıyafet Türü",
    "baseColour": "Ana Renk",
    "season": "Mevsim",
    "usage": "Kullanım Tarzı",
    "gender": "Cinsiyet",
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(description="Çoklu görevli kıyafet sınıflandırıcı eğitimi.")
    parser.add_argument(
        "--epochs",
        type=int,
        default=config.TRAIN_CONFIG["epochs"],
        help=f"Epoch sayısı (varsayılan: {config.TRAIN_CONFIG['epochs']})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=config.TRAIN_CONFIG["batch_size"],
        help=f"Batch boyutu (varsayılan: {config.TRAIN_CONFIG['batch_size']})",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=config.TRAIN_CONFIG["learning_rate"],
        help=f"Öğrenme oranı (varsayılan: {config.TRAIN_CONFIG['learning_rate']})",
    )
    parser.add_argument(
        "--recompute-embeddings",
        action="store_true",
        help="Önbellekteki gömmeleri yoksayıp yeniden hesapla.",
    )
    return parser.parse_args()


def resolve_image_path(row):
    rel_path = config.DATA_DIR / str(row["image_path"])
    if rel_path.exists():
        return rel_path
    fallback_path = config.IMAGES_DIR / f"{row['id']}.jpg"
    if fallback_path.exists():
        return fallback_path
    raise FileNotFoundError(f"Görsel bulunamadı: {rel_path} veya {fallback_path}")


def extract_split_embeddings(backbone, df, split_name, batch_size=32):
    # Görsellerden 512-dim FashionCLIP + 48-dim OpenCV renk histogramı = 560-dim vektör çıkarır
    all_chunks = []
    total = len(df)
    pbar = tqdm(range(0, total, batch_size), desc=f"Özellik çıkarımı [{split_name}]", unit="batch")

    for start in pbar:
        end = min(start + batch_size, total)
        batch_rows = df.iloc[start:end]
        images = []
        color_vecs = []

        for _, row in batch_rows.iterrows():
            img_path = resolve_image_path(row)
            with Image.open(img_path) as img:
                rgb_img = img.convert("RGB")
                images.append(rgb_img)
                color_vecs.append(extract_color_feature_vector(rgb_img))

        emb_chunk = backbone.encode_images(images, batch_size=batch_size).cpu()
        color_tensor = torch.from_numpy(np.stack(color_vecs, axis=0)).float()
        hybrid_chunk = torch.cat([emb_chunk, color_tensor], dim=-1)
        all_chunks.append(hybrid_chunk)

    return torch.cat(all_chunks, dim=0)


def load_or_extract_embeddings(train_df, val_df, test_df, recompute=False):
    # Önbellek uygunsa diskten yükler, değilse yeniden hesaplayıp kaydeder
    cache_path = config.EMBEDDINGS_CACHE_PATH
    if cache_path.exists() and not recompute:
        try:
            cached = torch.load(cache_path, map_location="cpu", weights_only=True)
            if (
                isinstance(cached, dict)
                and all(k in cached for k in ("train", "val", "test"))
                and cached["train"].shape[0] == len(train_df)
                and cached["val"].shape[0] == len(val_df)
                and cached["test"].shape[0] == len(test_df)
                and cached["train"].shape[1] == config.HYBRID_FEATURE_DIM
            ):
                print(f"[BİLGİ] Önbellekteki gömmeler yüklendi: {cache_path}")
                return cached
            print("[UYARI] Önbellek boyutları uyuşmuyor, yeniden hesaplanacak.")
        except Exception as exc:
            print(f"[UYARI] Önbellek okunamadı ({exc}), yeniden hesaplanacak.")

    print("[BİLGİ] FashionCLIP yükleniyor ve hibrit özellikler çıkarılıyor...")
    backbone = FashionCLIPBackbone()
    embeddings = {
        "train": extract_split_embeddings(backbone, train_df, "train", batch_size=32),
        "val": extract_split_embeddings(backbone, val_df, "val", batch_size=32),
        "test": extract_split_embeddings(backbone, test_df, "test", batch_size=32),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(embeddings, cache_path)
    print(f"[BAŞARILI] Gömmeler kaydedildi: {cache_path}")
    return embeddings


def evaluate_loader(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_samples = 0

    y_true = {t: [] for t in config.SUPERVISED_TASKS}
    y_pred = {t: [] for t in config.SUPERVISED_TASKS}

    with torch.no_grad():
        for embeddings, labels_dict in loader:
            embeddings = embeddings.to(device)
            batch_size = embeddings.size(0)
            outputs = model(embeddings)

            batch_loss = torch.tensor(0.0, device=device)
            for task in config.SUPERVISED_TASKS:
                targets = labels_dict[task].to(device)
                logits = outputs[task]
                batch_loss = batch_loss + TASK_WEIGHTS[task] * criterion(logits, targets)

                preds = logits.argmax(dim=1)
                y_true[task].extend(targets.cpu().tolist())
                y_pred[task].extend(preds.cpu().tolist())

            total_loss += batch_loss.item() * batch_size
            total_samples += batch_size

    avg_loss = total_loss / max(total_samples, 1)
    y_true_np = {t: np.array(v, dtype=np.int64) for t, v in y_true.items()}
    y_pred_np = {t: np.array(v, dtype=np.int64) for t, v in y_pred.items()}
    acc_per_task = {
        t: float(accuracy_score(y_true_np[t], y_pred_np[t]))
        for t in config.SUPERVISED_TASKS
    }
    return avg_loss, acc_per_task, y_true_np, y_pred_np


def plot_loss_accuracy_curves(history, output_path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

    # Kayıp grafiği
    axes[0].plot(epochs, history["train_loss"], label="Eğitim Kaybı", color="#2563EB", linewidth=2.2)
    axes[0].plot(epochs, history["val_loss"], label="Doğrulama Kaybı", color="#DC2626", linewidth=2.2, linestyle="--")
    axes[0].set_title("Eğitim ve Doğrulama Kayıp Eğrisi", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Dönem (Epoch)", fontsize=10)
    axes[0].set_ylabel("Toplam Ağırlıklı Kayıp (Cross-Entropy)", fontsize=10)
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(frameon=True)

    # Doğruluk grafiği
    val_mean_pct = [v * 100.0 for v in history["val_acc_mean"]]
    art_val_pct = [v * 100.0 for v in history["val_acc_per_task"]["articleType"]]
    axes[1].plot(epochs, val_mean_pct, label="Ortalama Doğrulama Doğruluğu (5 Görev)", color="#059669", linewidth=2.2)
    axes[1].plot(epochs, art_val_pct, label="Kıyafet Türü (articleType) Doğruluğu", color="#7C3AED", linewidth=2.2, linestyle="-.")
    axes[1].set_title("Doğrulama Doğruluğu Gelişimi", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Dönem (Epoch)", fontsize=10)
    axes[1].set_ylabel("Doğruluk (%)", fontsize=10)
    axes[1].set_ylim(0, 105)
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(frameon=True, loc="lower right")

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_task_f1_comparison(test_metrics, output_path):
    tasks = config.SUPERVISED_TASKS
    labels_tr = [TASK_TITLES_TR.get(t, t) for t in tasks]
    accs = [test_metrics[t]["accuracy"] * 100.0 for t in tasks]
    f1s = [test_metrics[t]["macro_f1"] * 100.0 for t in tasks]

    x = np.arange(len(tasks))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 5.5), dpi=150)
    rects1 = ax.bar(x - width / 2, accs, width, label="Test Doğruluğu (%)", color="#2563EB", alpha=0.9)
    rects2 = ax.bar(x + width / 2, f1s, width, label="Makro-F1 Skoru (%)", color="#10B981", alpha=0.9)

    ax.set_title("Çoklu Görev Test Performansı (Doğruluk ve Makro-F1)", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Skor (%)", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_tr, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(frameon=True, loc="upper right")

    for rect in list(rects1) + list(rects2):
        height = rect.get_height()
        ax.annotate(
            f"{height:.1f}%",
            xy=(rect.get_x() + rect.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_article_confusion_matrix(cm, class_names_en, output_path):
    labels_tr = [config.ARTICLE_TYPE_TR.get(lbl, lbl) for lbl in class_names_en]
    n_classes = len(labels_tr)

    fig_size = max(8.5, n_classes * 0.72)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.88), dpi=150)
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel("Örnek Sayısı", rotation=-90, va="bottom", fontsize=10)

    ax.set(
        xticks=np.arange(n_classes),
        yticks=np.arange(n_classes),
        xticklabels=labels_tr,
        yticklabels=labels_tr,
        title="Kıyafet Türü (articleType) Karışıklık Matrisi (Test Kümesi)",
        ylabel="Gerçek Sınıf",
        xlabel="Tahmin Edilen Sınıf",
    )
    ax.title.set_fontsize(13)
    ax.title.set_fontweight("bold")
    ax.xaxis.label.set_fontsize(11)
    ax.yaxis.label.set_fontsize(11)

    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor", fontsize=9)
    plt.setp(ax.get_yticklabels(), fontsize=9)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(n_classes):
        for j in range(n_classes):
            val = int(cm[i, j])
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                color="white" if val > thresh else "black",
                fontsize=8.5,
                fontweight="bold" if i == j else "normal",
            )

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    seed = config.TRAIN_CONFIG["seed"]
    set_seed(seed)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    for csv_path in (config.TRAIN_CSV, config.VAL_CSV, config.TEST_CSV):
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Veri seti bulunamadı: {csv_path}. Önce 'python scripts/download_dataset.py' çalıştırın."
            )

    train_df = pd.read_csv(config.TRAIN_CSV)
    val_df = pd.read_csv(config.VAL_CSV)
    test_df = pd.read_csv(config.TEST_CSV)
    combined_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    # Etiket kodlayıcıları oluşturup kaydet
    encoders = build_label_encoders(combined_df, tasks=config.SUPERVISED_TASKS)
    save_label_encoders(encoders, config.LABEL_ENCODERS_PATH)
    print(f"[BİLGİ] Etiket kodlayıcıları kaydedildi: {config.LABEL_ENCODERS_PATH}")

    # Hibrit gömmeleri yükle veya çıkar
    embeddings = load_or_extract_embeddings(
        train_df, val_df, test_df, recompute=args.recompute_embeddings
    )

    train_labels = encode_labels(train_df, encoders)
    val_labels = encode_labels(val_df, encoders)
    test_labels = encode_labels(test_df, encoders)

    train_ds = FashionEmbeddingDataset(embeddings["train"], train_labels)
    val_ds = FashionEmbeddingDataset(embeddings["val"], val_labels)
    test_ds = FashionEmbeddingDataset(embeddings["test"], test_labels)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    # Model, kayıp fonksiyonu ve optimizer kurulumu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_dim = int(embeddings["train"].shape[1])
    num_classes_dict = {
        task: len(encoders[task]["label2id"]) for task in config.SUPERVISED_TASKS
    }
    hidden_dim = config.TRAIN_CONFIG["hidden_dim"]
    dropout = config.TRAIN_CONFIG["dropout"]
    weight_decay = config.TRAIN_CONFIG["weight_decay"]

    model = MultiTaskFashionNet(
        input_dim=input_dim,
        num_classes_dict=num_classes_dict,
        hidden_dim=hidden_dim,
        dropout=dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_acc_mean": [],
        "val_acc_per_task": {task: [] for task in config.SUPERVISED_TASKS},
    }

    best_val_acc = -1.0
    best_state_dict = None

    print(
        f"\n[BİLGİ] Eğitim başlıyor | Cihaz: {device} | Epoch: {args.epochs} | "
        f"Batch: {args.batch_size} | LR: {args.lr}"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        total_train = 0

        for batch_emb, batch_labels in train_loader:
            batch_emb = batch_emb.to(device)
            bs = batch_emb.size(0)

            optimizer.zero_grad()
            outputs = model(batch_emb)
            loss = torch.tensor(0.0, device=device)
            for task in config.SUPERVISED_TASKS:
                targets = batch_labels[task].to(device)
                loss = loss + TASK_WEIGHTS[task] * criterion(outputs[task], targets)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * bs
            total_train += bs

        scheduler.step()
        train_loss = running_loss / max(total_train, 1)

        val_loss, val_acc_per_task, _, _ = evaluate_loader(model, val_loader, criterion, device)
        val_acc_mean = float(np.mean(list(val_acc_per_task.values())))

        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        history["val_acc_mean"].append(val_acc_mean)
        for task in config.SUPERVISED_TASKS:
            history["val_acc_per_task"][task].append(float(val_acc_per_task[task]))

        # En iyi doğrulama başarımında ağırlıkları kaydet
        marker = ""
        if val_acc_mean > best_val_acc:
            best_val_acc = val_acc_mean
            best_state_dict = copy.deepcopy(model.state_dict())
            checkpoint = {
                "state_dict": best_state_dict,
                "input_dim": input_dim,
                "num_classes_dict": num_classes_dict,
                "hidden_dim": hidden_dim,
                "dropout": dropout,
                "best_val_acc": best_val_acc,
            }
            torch.save(checkpoint, config.MODEL_CHECKPOINT_PATH)
            marker = " *"

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Val Mean Acc: {val_acc_mean * 100:5.2f}% | "
            f"ArticleType: {val_acc_per_task['articleType'] * 100:5.2f}% | "
            f"Color: {val_acc_per_task['baseColour'] * 100:5.2f}%{marker}"
        )

    print(f"[BAŞARILI] En iyi model kaydedildi (Val Mean Acc: {best_val_acc * 100:.2f}%): {config.MODEL_CHECKPOINT_PATH}")

    # En iyi modeli test kümesinde değerlendir
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    test_loss, _, y_true_test, y_pred_test = evaluate_loader(model, test_loader, criterion, device)

    test_metrics = {}
    acc_list = []
    f1_list = []

    print("\nTEST KÜMESİ SONUÇLARI")
    print(f"{'Görev':<24s} | {'Doğruluk':>12s} | {'Makro-F1':>12s}")

    for task in config.SUPERVISED_TASKS:
        acc = float(accuracy_score(y_true_test[task], y_pred_test[task]))
        macro_f1 = float(f1_score(y_true_test[task], y_pred_test[task], average="macro", zero_division=0))
        test_metrics[task] = {
            "accuracy": acc,
            "macro_f1": macro_f1,
        }
        acc_list.append(acc)
        f1_list.append(macro_f1)
        print(f"{task:<24s} | {acc * 100:>11.2f}% | {macro_f1 * 100:>11.2f}%")

    mean_acc = float(np.mean(acc_list))
    mean_f1 = float(np.mean(f1_list))
    test_metrics["mean_accuracy"] = mean_acc
    test_metrics["mean_macro_f1"] = mean_f1
    test_metrics["test_loss"] = float(test_loss)
    print(f"{'ORTALAMA':<24s} | {mean_acc * 100:>11.2f}% | {mean_f1 * 100:>11.2f}%\n")

    # Kıyafet türü karışıklık matrisi
    article_id2label = encoders["articleType"]["id2label"]
    num_article_classes = len(article_id2label)
    article_labels_en = [article_id2label[str(i)] for i in range(num_article_classes)]
    cm_article = confusion_matrix(
        y_true_test["articleType"],
        y_pred_test["articleType"],
        labels=list(range(num_article_classes)),
    )

    class_distribution = {
        task: {
            str(k): int(v)
            for k, v in combined_df[task].astype(str).value_counts().to_dict().items()
        }
        for task in config.SUPERVISED_TASKS
    }

    metrics_payload = {
        "dataset_stats": {
            "total_samples": int(len(combined_df)),
            "train_samples": int(len(train_df)),
            "val_samples": int(len(val_df)),
            "test_samples": int(len(test_df)),
            "num_classes": num_classes_dict,
        },
        "hyperparameters": {
            "pretrained_backbone": config.PRETRAINED_MODEL_NAME,
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "dropout": dropout,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "weight_decay": weight_decay,
            "label_smoothing": 0.05,
            "task_weights": TASK_WEIGHTS,
            "seed": seed,
            "device": str(device),
        },
        "best_val_acc": best_val_acc,
        "history": history,
        "test_metrics": test_metrics,
        "article_confusion_matrix": {
            "labels": article_labels_en,
            "matrix": cm_article.tolist(),
        },
        "class_distribution": class_distribution,
    }

    with config.TRAINING_METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)
    print(f"[BAŞARILI] Metrikler kaydedildi: {config.TRAINING_METRICS_PATH}")

    # Değerlendirme grafiklerini çizip kaydet
    loss_acc_plot = config.PLOTS_DIR / "loss_accuracy_curves.png"
    f1_plot = config.PLOTS_DIR / "task_f1_comparison.png"
    cm_plot = config.PLOTS_DIR / "article_confusion_matrix.png"

    plot_loss_accuracy_curves(history, loss_acc_plot)
    plot_task_f1_comparison(test_metrics, f1_plot)
    plot_article_confusion_matrix(cm_article, article_labels_en, cm_plot)

    print(f"[BAŞARILI] Grafikler '{config.PLOTS_DIR}' klasörüne kaydedildi:")
    print(f"  - {loss_acc_plot.name}")
    print(f"  - {f1_plot.name}")
    print(f"  - {cm_plot.name}")


if __name__ == "__main__":
    main()
