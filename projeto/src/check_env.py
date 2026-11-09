"""Fase 0: verifica o ambiente (bibliotecas, GPU) e se o modelo cabe na memória com a config base.

Uso:  python src/check_env.py
"""
from pathlib import Path

import albumentations as A
import cv2
import segmentation_models_pytorch as smp
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
cfg = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text())

print(f"torch {torch.__version__} | smp {smp.__version__} | albumentations {A.__version__} | opencv {cv2.__version__}")

# 1. Escolher o dispositivo: GPU NVIDIA > GPU Apple (MPS) > CPU
if torch.cuda.is_available():
    device = "cuda"
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} ({props.total_memory / 1024**3:.1f} GB)")
elif torch.backends.mps.is_available():
    device = "mps"
    print("GPU: Apple Silicon (MPS) — serve para testes rápidos, não para os treinos completos")
else:
    device = "cpu"
    print("AVISO: sem GPU, o treino vai ser muito lento")

# 2. Criar o modelo da config e fazer um passo de treino com o batch e o recorte reais
m = cfg["model"]
Model = {"segformer": smp.Segformer, "deeplabv3plus": smp.DeepLabV3Plus}[m["arch"]]
n_classes = cfg["data"]["num_classes"]
model = Model(m["encoder"], encoder_weights=m["encoder_weights"], classes=n_classes).to(device)
print(f"modelo: {m['arch']} ({m['encoder']}), {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parâmetros")

bs, crop = cfg["train"]["batch_size"], cfg["data"]["crop"]
x = torch.randn(bs, 3, crop, crop, device=device)
y = torch.randint(0, n_classes, (bs, crop, crop), device=device)
opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"])
use_amp = cfg["train"]["amp"] and device == "cuda"

with torch.autocast(device_type=device, enabled=use_amp):
    loss = torch.nn.functional.cross_entropy(model(x), y, ignore_index=255)
loss.backward()
opt.step()
print(f"passo de treino OK (batch {bs}, {crop}x{crop}, AMP={use_amp})")

if device == "cuda":
    used = torch.cuda.max_memory_allocated() / 1024**3
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"memória GPU usada: {used:.1f} / {total:.1f} GB")
