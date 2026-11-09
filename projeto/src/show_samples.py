"""Fase 1: guarda exemplos (imagem | máscara sobreposta) de cada split para verificação visual.

Uso:  python src/show_samples.py
Saída: report/figures/fase1_exemplos_<split>.jpg
  cada classe com a cor habitual do Cityscapes (legenda no fundo); preto = ignore (255)
"""
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from prepare_data import CATEGORIES

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FIG = ROOT / "report" / "figures"
SEED = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text())["seed"]
N = 4   # exemplos por split (no ACDC: 1 por condição)

# cores (RGB) das classes, as mesmas que o Cityscapes usa
COLORS = np.array([
    (128, 64, 128),   # estrada
    (244, 35, 232),   # passeio
    (70, 70, 70),     # edifício
    (190, 153, 153),  # muro/vedação
    (220, 220, 0),    # sinalização
    (107, 142, 35),   # vegetação
    (152, 251, 152),  # terreno
    (70, 130, 180),   # céu
    (220, 20, 60),    # pessoa
    (0, 0, 142),      # carro
    (0, 60, 100),     # veículo pesado
    (119, 11, 32),    # duas rodas
], dtype=np.uint8)[:, ::-1]   # RGB -> BGR (OpenCV)


def colorize(mask):
    """Máscara de classes -> imagem a cores (ignore fica a preto)."""
    out = np.zeros((*mask.shape, 3), dtype=np.uint8)
    valid = mask < len(COLORS)
    out[valid] = COLORS[mask[valid]]
    return out


def overlay(img, mask):
    """Mistura a imagem com as cores das classes (60% cor)."""
    return cv2.addWeighted(img, 0.4, colorize(mask), 0.6, 0)


def legend(width, per_row=7):
    """Faixa (2 linhas) com a cor e o nome de cada classe."""
    names = CATEGORIES + ["ignore"]
    rows = (len(names) + per_row - 1) // per_row
    bar = np.full((36 * rows + 8, width, 3), 255, dtype=np.uint8)
    step = width // per_row
    for i, name in enumerate(names):
        x, y = 10 + (i % per_row) * step, 8 + (i // per_row) * 36
        color = COLORS[i].tolist() if i < len(COLORS) else (0, 0, 0)
        cv2.rectangle(bar, (x, y), (x + 20, y + 20), color, -1)
        # o OpenCV não desenha acentos: nomes sem acentos só na legenda
        label = name.replace("ç", "c").replace("ã", "a").replace("é", "e").replace("í", "i")
        cv2.putText(bar, label, (x + 26, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    return bar


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    for csv_file in sorted((PROC / "splits").glob("*.csv")):
        split = csv_file.stem
        df = pd.read_csv(csv_file)
        if split.startswith("acdc"):   # um exemplo de cada condição
            rows = [g.sample(1, random_state=SEED).iloc[0] for _, g in df.groupby("condition")]
        else:
            rows = [df.iloc[i] for i in random.Random(SEED).sample(range(len(df)), N)]

        lines = []
        for r in rows:
            img = cv2.imread(str(PROC / r["image"]))
            mask = cv2.imread(str(PROC / r["mask"]), cv2.IMREAD_GRAYSCALE)
            pair = np.hstack([img, overlay(img, mask)])
            cv2.putText(pair, f"{Path(r['image']).stem} [{r['condition']}]", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            lines.append(cv2.resize(pair, (1600, round(pair.shape[0] * 1600 / pair.shape[1]))))
        lines.append(legend(1600))
        out = FIG / f"fase1_exemplos_{split}.jpg"
        cv2.imwrite(str(out), np.vstack(lines), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"guardado {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
