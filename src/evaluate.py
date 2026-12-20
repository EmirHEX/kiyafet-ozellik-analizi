# Eğitilmiş MultiTaskFashionNet modelini test kümesi üzerinde değerlendirir.

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader

import config
from src.dataset import FashionEmbeddingDataset, encode_labels, load_label_encoders
from src.model import MultiTaskFashionNet

TASK_TITLES_TR = {
    "articleType": "Kıyafet Türü",
    "baseColour": "Ana Renk",
    "season": "Mevsim",
    "usage": "Kullanım Tarzı",
    "gender": "Cinsiyet",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Eğitilmiş modeli test kümesinde değerlendirir.")
    parser.add_argument(
        "--test-csv",
        type=Path,
        default=config.TEST_CSV,
        help=f"Test CSV yolu (varsayılan: {config.TEST_CSV})",
    )
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=config.EMBEDDINGS_CACHE_PATH,
        help=f"Gömme önbelleği yolu (varsayılan: {config.EMBEDDINGS_CACHE_PATH})",
    )
    parser.add_argument(
        "--encoders",
        type=Path,
        default=config.LABEL_ENCODERS_PATH,
        help=f"Etiket kodlayıcı JSON yolu (varsayılan: {config.LABEL_ENCODERS_PATH})",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=config.MODEL_CHECKPOINT_PATH,
        help=f"Model ağırlık dosyası (varsayılan: {config.MODEL_CHECKPOINT_PATH})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=config.TRAIN_CONFIG["batch_size"],
        help=f"Batch boyutu (varsayılan: {config.TRAIN_CONFIG['batch_size']})",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    for label, path in (
        ("Test CSV", args.test_csv),
        ("Gömmeler", args.embeddings),
        ("Etiket kodlayıcıları", args.encoders),
        ("Model checkpoint", args.checkpoint),
    ):
        if not path.exists():
            raise FileNotFoundError(f"{label} bulunamadı: {path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_df = pd.read_csv(args.test_csv)
    encoders = load_label_encoders(args.encoders)
    emb_bundle = torch.load(args.embeddings, map_location="cpu", weights_only=True)
    test_emb = emb_bundle["test"]

    if test_emb.shape[0] != len(test_df):
        raise ValueError(
            f"Test gömme sayısı ({test_emb.shape[0]}) ile test.csv satır sayısı "
            f"({len(test_df)}) uyuşmuyor."
        )

    # Kayıtlı model ağırlıklarını yükle
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = MultiTaskFashionNet(
        input_dim=int(checkpoint["input_dim"]),
        num_classes_dict=checkpoint["num_classes_dict"],
        hidden_dim=int(checkpoint.get("hidden_dim", config.TRAIN_CONFIG["hidden_dim"])),
        dropout=float(checkpoint.get("dropout", config.TRAIN_CONFIG["dropout"])),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    test_labels = encode_labels(test_df, encoders)
    test_ds = FashionEmbeddingDataset(test_emb, test_labels)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    y_true = {t: [] for t in config.SUPERVISED_TASKS}
    y_pred = {t: [] for t in config.SUPERVISED_TASKS}

    with torch.no_grad():
        for batch_emb, batch_labels in test_loader:
            batch_emb = batch_emb.to(device)
            outputs = model(batch_emb)
            for task in config.SUPERVISED_TASKS:
                preds = outputs[task].argmax(dim=1).cpu().tolist()
                targets = batch_labels[task].tolist()
                y_true[task].extend(targets)
                y_pred[task].extend(preds)

    # Görev bazlı özet tablo
    print(f"\nTEST KÜMESİ DEĞERLENDİRME ÖZETİ (N = {len(test_df)})")
    print(f"{'Görev':<30s} | {'Doğruluk':>10s} | {'Makro-F1':>10s} | {'Ağırlıklı-F1':>12s}")

    accs = []
    macro_f1s = []
    weighted_f1s = []

    for task in config.SUPERVISED_TASKS:
        yt = np.array(y_true[task], dtype=np.int64)
        yp = np.array(y_pred[task], dtype=np.int64)

        acc = float(accuracy_score(yt, yp))
        mf1 = float(f1_score(yt, yp, average="macro", zero_division=0))
        wf1 = float(f1_score(yt, yp, average="weighted", zero_division=0))

        accs.append(acc)
        macro_f1s.append(mf1)
        weighted_f1s.append(wf1)

        task_display = f"{TASK_TITLES_TR.get(task, task)} ({task})"
        print(
            f"{task_display:<30s} | {acc * 100:>9.2f}% | "
            f"{mf1 * 100:>9.2f}% | {wf1 * 100:>11.2f}%"
        )

    print(
        f"{'ORTALAMA':<30s} | {np.mean(accs) * 100:>9.2f}% | "
        f"{np.mean(macro_f1s) * 100:>9.2f}% | {np.mean(weighted_f1s) * 100:>11.2f}%"
    )

    # Her görev için ayrıntılı sınıf raporu
    for task in config.SUPERVISED_TASKS:
        id2label = encoders[task]["id2label"]
        label_ids = list(range(len(id2label)))
        target_names = [id2label[str(i)] for i in label_ids]

        print(f"\n[{TASK_TITLES_TR.get(task, task)} ({task}) - Sınıf Raporu]")
        report = classification_report(
            y_true[task],
            y_pred[task],
            labels=label_ids,
            target_names=target_names,
            zero_division=0,
            digits=4,
        )
        print(report)


if __name__ == "__main__":
    main()
