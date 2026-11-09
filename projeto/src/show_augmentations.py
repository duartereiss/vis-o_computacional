"""Fase 2: figuras de verificação das augmentations da M3 e do FDA da S4/M4.

Uso:  python src/show_augmentations.py
Saída: report/figures/fase2_mau_tempo_M3.jpg   (original | chuva | neve | escuridão)
       report/figures/fase2_fda_S4_M4.jpg          (GTA5 original | referência Cityscapes | GTA5 com FDA)
"""
import random

import albumentations as A
import cv2
import numpy as np

from dataset import CFG, PROC, ROOT, fda, read_split, weather_transform

FIG = ROOT / "report" / "figures"


def label(img, text):
    img = img.copy()
    cv2.putText(img, text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
    return img


def small(img, width=800):
    return cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])))


def main():
    rng = random.Random(CFG["seed"])
    cs = read_split("cityscapes_train")
    gta = read_split("gta5_train")

    # M3: as 3 opções do OneOf aplicadas separadamente (p=1) para se verem todas
    effects = weather_transform().transforms
    lines = []
    for r in rng.sample(cs, 2):
        img = cv2.imread(str(PROC / r["image"]))
        outs = [label(img, "original")]
        for name, t in zip(["chuva", "neve", "escuridao"], effects):
            outs.append(label(A.Compose([t])(image=img)["image"], name))
        lines.append(np.hstack([small(o, 600) for o in outs]))
    cv2.imwrite(str(FIG / "fase2_mau_tempo_M3.jpg"), np.vstack(lines), [cv2.IMWRITE_JPEG_QUALITY, 85])

    # S4/M4: FDA
    lines = []
    for r in rng.sample(gta, 3):
        src = cv2.imread(str(PROC / r["image"]))
        ref = cv2.imread(str(PROC / rng.choice(cs)["image"]))
        out = fda(src, ref, CFG["fda"]["beta"])
        ref = cv2.resize(ref, (src.shape[1], src.shape[0]))
        lines.append(np.hstack([small(label(src, "GTA5")), small(label(ref, "referencia Cityscapes")),
                                small(label(out, "GTA5 + FDA"))]))
    cv2.imwrite(str(FIG / "fase2_fda_S4_M4.jpg"), np.vstack(lines), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("guardado report/figures/fase2_mau_tempo_M3.jpg e fase2_fda_S4_M4.jpg")


if __name__ == "__main__":
    main()
