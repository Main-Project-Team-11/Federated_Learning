"""
data/multimodal_dataset.py
PyTorch Multimodal Dataset and Client DataLoader Module.

Provides:
  - MultimodalDataset: PyTorch Dataset for paired Chest X-ray images and clinical features (Age, Sex).
  - get_client_loader(client_id, batch_size, shuffle, num_workers)
  - get_val_loader(batch_size, shuffle, num_workers)
  - get_test_loader(batch_size, shuffle, num_workers)

Contract:
  batch = {
      "image": torch.Tensor,     # [B, 3, 224, 224], float32, ImageNet normalized
      "clinical": torch.Tensor,  # [B, 2], float32 (Age normalized, Sex binary: M=0, F=1)
      "label": torch.Tensor,     # [B, 1], float32 (0.0 or 1.0)
      "patient_id": list,        # [B] strings
      "sample_id": list,         # [B] strings (debugging metadata)
      "dataset_source": list     # [B] strings (debugging metadata)
  }
"""
import json
import os
import pathlib
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
import pandas as pd
import numpy as np

# Training set clinical normalization constants (fitted on Train partition)
TRAIN_AGE_MEAN = 47.70
TRAIN_AGE_STD = 16.80

VITAL_COLS = ["spo2", "resp_rate", "heart_rate", "temp_c", "sbp", "dbp"]
DEFAULT_CLINICAL_STATS = {
    "age": {"mean": TRAIN_AGE_MEAN, "std": TRAIN_AGE_STD},
    "spo2": {"mean": 96.0, "std": 4.0},
    "resp_rate": {"mean": 20.0, "std": 5.0},
    "heart_rate": {"mean": 85.0, "std": 18.0},
    "temp_c": {"mean": 37.0, "std": 0.8},
    "sbp": {"mean": 120.0, "std": 22.0},
    "dbp": {"mean": 65.0, "std": 14.0},
}


def _load_clinical_stats(data_dir: str) -> dict | None:
    """Load train-fitted clinical_stats.json from data_dir if present."""
    stats_path = os.path.join(data_dir, "clinical_stats.json")
    if os.path.exists(stats_path):
        with open(stats_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None

# Resolve data directory:
# 1. Use FEDMED_DATA_DIR environment variable if set (recommended for all team members).
# 2. Fall back to a path relative to this file so it works on any machine
#    without code changes, as long as the project structure is preserved.
#
# How to set the env variable (set once, never touch this file again):
#   Windows PowerShell : $env:FEDMED_DATA_DIR = "C:\your\path\to\data_prep"
#   Windows CMD        : set FEDMED_DATA_DIR=C:\your\path\to\data_prep
#   Linux / macOS      : export FEDMED_DATA_DIR=/your/path/to/data_prep
_FALLBACK_DATA_DIR = str(pathlib.Path(__file__).resolve().parent.parent / "data_prep")
DEFAULT_DATA_DIR = os.environ.get("FEDMED_DATA_DIR", _FALLBACK_DATA_DIR)
FEDMED_IMAGE_ROOT = os.environ.get("FEDMED_IMAGE_ROOT", "")


def _resolve_image_path(img_path: str) -> str:
    """Resolve local or Colab image paths when FEDMED_IMAGE_ROOT is configured."""
    if not FEDMED_IMAGE_ROOT or os.path.exists(img_path):
        return img_path
    normalized = str(img_path).replace("\\", "/")
    for marker in ("FedMed_Data/", "fedmed_images/"):
        if marker in normalized:
            rel = normalized.split(marker, 1)[1]
            return os.path.join(FEDMED_IMAGE_ROOT, rel)
    return os.path.join(FEDMED_IMAGE_ROOT, os.path.basename(normalized))


def get_default_image_transform():
    """Standard image preprocessing for Vision Transformer (ViT) input."""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


class MultimodalDataset(Dataset):
    """
    Multimodal Dataset combining Chest X-ray images with clinical tabular data (Age, Sex).
    Loads images lazily on demand to ensure memory efficiency across 100k+ records.
    """
    def __init__(self, df: pd.DataFrame, transform=None, age_mean=TRAIN_AGE_MEAN, age_std=TRAIN_AGE_STD, clinical_stats=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform or get_default_image_transform()
        stats = clinical_stats or DEFAULT_CLINICAL_STATS
        age_cfg = stats.get("age", {})
        self.age_mean = float(age_cfg.get("mean", age_mean))
        age_std_val = float(age_cfg.get("std", age_std))
        self.age_std = age_std_val if age_std_val > 0 else 1.0

        # Pre-extract clinical and label arrays for fast indexing
        self.image_paths = self.df["image_path"].values
        self.patient_ids = self.df["patient_id"].astype(str).values
        self.sample_ids = self.df["sample_id"].astype(str).values
        self.dataset_sources = self.df["dataset_source"].astype(str).values
        
        # Clinical preprocessing:
        # 1. Age: z-score normalized
        ages = self.df["age"].values.astype(np.float32)
        norm_ages = np.nan_to_num((ages - self.age_mean) / self.age_std, nan=0.0).astype(np.float32)
        
        # 2. Sex: Binary encoded (M=0.0, F=1.0)
        sexes = np.where(self.df["sex"].values == "F", 1.0, 0.0).astype(np.float32)
        
        # 3. Auto-detect 8-parameter MIMIC schema (Age, Sex + 6 ICU vitals) vs 2-parameter schema
        if all(col in self.df.columns for col in VITAL_COLS):
            feature_cols = [norm_ages, sexes]
            for col in VITAL_COLS:
                col_cfg = stats.get(col, DEFAULT_CLINICAL_STATS[col])
                c_mean = float(col_cfg.get("mean", 0.0))
                c_std = float(col_cfg.get("std", 1.0)) or 1.0
                vals = pd.to_numeric(self.df[col], errors="coerce").to_numpy(dtype=np.float32)
                norm_vals = np.nan_to_num((vals - c_mean) / c_std, nan=0.0).astype(np.float32)
                feature_cols.append(norm_vals)
            self.clinical_features = np.stack(feature_cols, axis=1).astype(np.float32)
        else:
            # Combined clinical features: shape [N, 2]
            self.clinical_features = np.stack([norm_ages, sexes], axis=1).astype(np.float32)
        
        # Binary labels: shape [N, 1]
        self.labels = self.df["binary_label"].values.astype(np.float32).reshape(-1, 1)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        
        img_path = _resolve_image_path(self.image_paths[idx])
        
        if os.path.exists(img_path):
            try:
                with Image.open(img_path) as pil_img:
                    image = pil_img.convert("RGB")
                    image_tensor = self.transform(image)
            except Exception:
                image_tensor = torch.zeros(3, 224, 224, dtype=torch.float32)
        else:
            # Fallback for un-extracted scans: zero tensor allows seamless pipeline execution
            image_tensor = torch.zeros(3, 224, 224, dtype=torch.float32)

        # 2. Clinical feature tensor [2]
        clinical_tensor = torch.tensor(self.clinical_features[idx], dtype=torch.float32)

        # 3. Label tensor [1]
        label_tensor = torch.tensor(self.labels[idx], dtype=torch.float32)

        # 4. Return complete sample dictionary
        return {
            "image": image_tensor,
            "clinical": clinical_tensor,
            "label": label_tensor,
            "patient_id": self.patient_ids[idx],
            "sample_id": self.sample_ids[idx],
            "dataset_source": self.dataset_sources[idx]
        }


def get_client_loader(
    client_id: int,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
    data_dir: str = DEFAULT_DATA_DIR,
    non_iid: bool = False,
):
    """
    Returns a PyTorch DataLoader for a specific simulated hospital client training partition.
    client_id: 1, 2, or 3
    non_iid: If True, loads Stage 8 Dirichlet Non-IID partition instead of IID partition.
    """
    suffix = "_non_iid" if non_iid else ""
    file_path = os.path.join(data_dir, f"client_{client_id}{suffix}.parquet")
    if not os.path.exists(file_path):
        file_path = os.path.join(data_dir, f"client_{client_id}{suffix}.csv")
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Client partition file not found: {file_path}")
    
    df = pd.read_parquet(file_path) if file_path.endswith(".parquet") else pd.read_csv(file_path)
    dataset = MultimodalDataset(df, clinical_stats=_load_clinical_stats(data_dir))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)


def get_val_loader(batch_size: int = 32, shuffle: bool = False, num_workers: int = 0, data_dir: str = DEFAULT_DATA_DIR):
    """Returns a PyTorch DataLoader for the held-out validation partition."""
    file_path = os.path.join(data_dir, "val.parquet")
    if not os.path.exists(file_path):
        file_path = os.path.join(data_dir, "val.csv")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Validation partition file not found: {file_path}")
    
    df = pd.read_parquet(file_path) if file_path.endswith(".parquet") else pd.read_csv(file_path)
    dataset = MultimodalDataset(df, clinical_stats=_load_clinical_stats(data_dir))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)


def get_test_loader(batch_size: int = 32, shuffle: bool = False, num_workers: int = 0, data_dir: str = DEFAULT_DATA_DIR):
    """Returns a PyTorch DataLoader for the held-out test partition."""
    file_path = os.path.join(data_dir, "test.parquet")
    if not os.path.exists(file_path):
        file_path = os.path.join(data_dir, "test.csv")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Test partition file not found: {file_path}")
    
    df = pd.read_parquet(file_path) if file_path.endswith(".parquet") else pd.read_csv(file_path)
    dataset = MultimodalDataset(df, clinical_stats=_load_clinical_stats(data_dir))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)


