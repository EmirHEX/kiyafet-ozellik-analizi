"""Eğitilmiş MultiTaskFashionNet modelini test kümesi üzerinde değerlendirir."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score

import config
from src.dataset import encode_labels, load_label_encoders
from src.model import MultiTaskFashionNet

TASK_TITLES = {
    "articleType": "Kıyafet Türü", "baseColour": "Ana Renk",
    "season": "Mevsim", "usage": "Kullanım Tarzı", "gender": "Cinsiyet",
}


def main():
    test_df = pd.read_csv(config.TEST_CSV)
    encoders = load_label_encoders(config.LABEL_ENCODERS_PATH)
    embs = torch.load(config.EMBEDDINGS_CACHE_PATH, map_location="cpu", weights_only=True)["test"]
    ckpt = torch.load(config.MODEL_CHECKPOINT_PATH, map_location="cpu", weights_only=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultiTaskFashionNet(
        input_dim=int(ckpt["input_dim"]),
        num_classes_dict=ckpt["num_classes_dict"],
        hidden_dim=int(ckpt.get("hidden_dim", config.TRAIN_CONFIG["hidden_dim"])),
        dropout=float(ckpt.get("dropout", config.TRAIN_CONFIG["dropout"])),
    ).to(device).eval()
    model.load_state_dict(ckpt.get("state_dict") or ckpt)

    labels_dict = encode_labels(test_df, encoders)
    with torch.no_grad():
        logits = model(embs.to(device))

    print(f"\nTEST DEĞERLENDİRME ÖZETİ (N = {len(test_df)})")
    print("-" * 64)
    accs, f1s = [], []
    for task in config.SUPERVISED_TASKS:
        if task not in logits:
            continue
        y_true = labels_dict[task].numpy()
        y_pred = logits[task].argmax(dim=1).cpu().numpy()
        acc = accuracy_score(y_true, y_pred)
        mf1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        accs.append(acc); f1s.append(mf1)
        print(f"{TASK_TITLES.get(task, task):<20s} | Doğruluk: {acc*100:6.2f}% | Makro-F1: {mf1*100:6.2f}%")

    print("-" * 64)
    print(f"{'ORTALAMA':<20s} | Doğruluk: {np.mean(accs)*100:6.2f}% | Makro-F1: {np.mean(f1s)*100:6.2f}%\n")

    for task in config.SUPERVISED_TASKS:
        if task not in logits:
            continue
        id2lbl = encoders[task]["id2label"]
        names = [id2lbl[str(i)] for i in range(len(id2lbl))]
        print(f"--- {TASK_TITLES.get(task, task)} ---")
        print(classification_report(labels_dict[task].numpy(), logits[task].argmax(dim=1).cpu().numpy(), labels=list(range(len(names))), target_names=names, digits=4, zero_division=0))


if __name__ == "__main__":
    main()
