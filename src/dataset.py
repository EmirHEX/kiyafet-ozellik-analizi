# PyTorch veri kümesi ve etiket kodlayıcı yardımcı fonksiyonları.

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import Dataset

import config


def build_label_encoders(df, tasks=config.SUPERVISED_TASKS):
    # Her görev için alfabetik sıralı label2id ve id2label sözlükleri oluşturur
    encoders = {}
    for task in tasks:
        unique_labels = sorted(df[task].astype(str).unique().tolist())
        label2id = {lbl: idx for idx, lbl in enumerate(unique_labels)}
        id2label = {str(idx): lbl for idx, lbl in enumerate(unique_labels)}
        encoders[task] = {
            "label2id": label2id,
            "id2label": id2label,
        }
    return encoders


def save_label_encoders(encoders, path=config.LABEL_ENCODERS_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(encoders, f, ensure_ascii=False, indent=2)


def load_label_encoders(path=config.LABEL_ENCODERS_PATH):
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def encode_labels(df, encoders, tasks=config.SUPERVISED_TASKS):
    # Metin etiketlerini PyTorch için sayısal tensörlere çevirir
    labels_dict = {}
    for task in tasks:
        label2id = encoders[task]["label2id"]
        encoded = [int(label2id[str(val)]) for val in df[task].tolist()]
        labels_dict[task] = torch.tensor(encoded, dtype=torch.long)
    return labels_dict


class FashionEmbeddingDataset(Dataset):
    # Önceden çıkarılmış gömme vektörleri ve çoklu görev etiketlerini tutar
    def __init__(self, embeddings, labels_dict):
        super().__init__()
        self.embeddings = embeddings.float()
        self.labels_dict = {task: tensor.long() for task, tensor in labels_dict.items()}
        self.num_samples = self.embeddings.shape[0]

        for task, tensor in self.labels_dict.items():
            if tensor.shape[0] != self.num_samples:
                raise ValueError(
                    f"'{task}' görevindeki etiket sayısı ({tensor.shape[0]}) ile "
                    f"gömme sayısı ({self.num_samples}) uyuşmuyor."
                )

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        emb = self.embeddings[idx]
        labels = {task: tensor[idx] for task, tensor in self.labels_dict.items()}
        return emb, labels
