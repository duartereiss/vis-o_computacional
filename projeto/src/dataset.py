"""Fase 2: leitura dos dados processados (Fase 1), augmentations e FDA.

Usado por train.py e evaluate.py.
"""
import random
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text())
PROC = ROOT / CFG["data"]["processed_dir"]
IGNORE = 255

# normalização do ImageNet (o encoder foi pré-treinado com estes valores)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def read_split(split):
    """Lê data/processed/splits/<split>.csv -> lista de dicts {image, mask, condition, split}."""
    df = pd.read_csv(PROC / "splits" / f"{split}.csv")
    df["split"] = split
    return df.to_dict("records")


def to_tensor(img, mask):
    """BGR uint8 (H,W,3) -> tensor normalizado (3,H,W); máscara -> tensor long (H,W)."""
    img = (cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - MEAN) / STD
    return torch.from_numpy(img.transpose(2, 0, 1)), torch.from_numpy(mask.astype(np.int64))


# --- Augmentations --------------------------------------------------------------------------

def train_transform():
    """Augmentations comuns a todas as experiências: escala, recorte 512x512, espelho."""
    crop = CFG["data"]["crop"]
    lo, hi = CFG["data"]["scale"]
    return A.Compose([
        A.RandomScale(scale_limit=(lo - 1, hi - 1), p=1),
        A.PadIfNeeded(crop, crop, border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=IGNORE),
        A.RandomCrop(crop, crop),
        A.HorizontalFlip(p=0.5),
    ])


def weather_transform():
    """M3: mau tempo artificial (uma de: chuva, neve, escuridão). Sem nevoeiro."""
    return A.OneOf([
        A.RandomRain(rain_type="heavy", brightness_coefficient=0.8, p=1),
        # "bleach" clareia as zonas claras (o método "texture" criava artefactos pretos/coloridos)
        A.RandomSnow(snow_point_range=(0.2, 0.4), brightness_coeff=2.0, method="bleach", p=1),
        # "noite": imagem mais escura e com menos contraste (suave: o Cityscapes já é escuro)
        A.Sequential([
            A.RandomBrightnessContrast(brightness_limit=(-0.15, -0.05), contrast_limit=(-0.2, 0), p=1),
            A.RandomGamma(gamma_limit=(130, 180), p=1),     # gamma > 100 escurece de forma proporcional
        ], p=1),
    ], p=CFG["weather_aug"]["p"])


# --- FDA (S4, M4) --------------------------------------------------------------------------------

def fda(src, trg, beta):
    """Fourier Domain Adaptation (Yang & Soatto, CVPR 2020).

    Troca as baixas frequências da AMPLITUDE do espectro de Fourier da imagem sintética (src)
    pelas de uma imagem real (trg). A amplitude de baixa frequência codifica o "estilo" global
    (cor, iluminação, contraste); a FASE, que fica igual, codifica a estrutura (formas, contornos).
    Resultado: imagem com o conteúdo do GTA5 e a aparência do Cityscapes.
    """
    trg = cv2.resize(trg, (src.shape[1], src.shape[0]))
    f_src = np.fft.fftshift(np.fft.fft2(src.astype(np.float32), axes=(0, 1)), axes=(0, 1))
    f_trg = np.fft.fftshift(np.fft.fft2(trg.astype(np.float32), axes=(0, 1)), axes=(0, 1))
    amp, phase = np.abs(f_src), np.angle(f_src)

    h, w = src.shape[:2]
    b = int(np.floor(min(h, w) * beta))                    # meia-largura da janela central
    cy, cx = h // 2, w // 2
    amp[cy - b:cy + b + 1, cx - b:cx + b + 1] = np.abs(f_trg)[cy - b:cy + b + 1, cx - b:cx + b + 1]

    out = np.fft.ifft2(np.fft.ifftshift(amp * np.exp(1j * phase), axes=(0, 1)), axes=(0, 1))
    return np.clip(np.real(out), 0, 255).astype(np.uint8)


# --- Dataset ---------------------------------------------------------------------------------

class SegDataset(Dataset):
    """Pares (imagem, máscara) de um ou mais splits.

    train=True   -> augmentations de treino (recortes 512x512)
    weather=True -> M3: mau tempo artificial nas imagens do Cityscapes
    fda_on=split -> S4/M4: aplica FDA às imagens desse split, com estilo de imagens do Cityscapes train
    """

    def __init__(self, splits, train=False, weather=False, fda_on=None):
        self.rows = [r for s in splits for r in read_split(s)]
        self.train = train
        self.aug = train_transform() if train else None
        self.weather = weather_transform() if weather else None
        self.fda_on = fda_on
        self.fda_refs = [r["image"] for r in read_split("cityscapes_train")] if fda_on else None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = cv2.imread(str(PROC / r["image"]))
        mask = cv2.imread(str(PROC / r["mask"]), cv2.IMREAD_GRAYSCALE)

        if self.fda_on and r["split"] == self.fda_on:
            ref = cv2.imread(str(PROC / random.choice(self.fda_refs)))
            img = fda(img, ref, CFG["fda"]["beta"])
        if self.weather and r["split"].startswith("cityscapes"):
            img = self.weather(image=img)["image"]
        if self.aug:
            out = self.aug(image=img, mask=mask)
            img, mask = out["image"], out["mask"]

        x, y = to_tensor(img, mask)
        return x, y, r["condition"]
