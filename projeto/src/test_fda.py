"""Teste: o FDA na GPU (fda_torch) dá o mesmo resultado que o FDA numpy (fda) das experiências antigas.

Uso:  python src/test_fda.py

Usa uma imagem do GTA5 e uma do Cityscapes, recortadas para 512x512, e compara as duas versões para
vários valores de beta. A versão numpy arredonda para inteiro (uint8, por truncatura) e a da GPU não,
por isso a diferença máxima esperada é ~1 nível de cinzento (em 0–255).
"""
import cv2
import numpy as np
import torch

from dataset import PROC, fda, fda_torch, read_split

TOLERANCIA = 1.01                                           # níveis de cinzento (0–255)


def recorte(path, size=512):
    return cv2.imread(str(PROC / path))[:size, :size]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    src = recorte(read_split("gta5_train_full")[0]["image"])
    trg = recorte(read_split("cityscapes_train_tr")[0]["image"])
    to_t = lambda a: torch.from_numpy(a.transpose(2, 0, 1).copy()).float()[None].to(device)

    for beta in [0.01, 0.05, 0.09]:
        ref = fda(src, trg, beta).astype(np.float32)                         # numpy (H, W, 3)
        gpu = fda_torch(to_t(src), to_t(trg), beta)[0].cpu().numpy().transpose(1, 2, 0)
        dif = np.abs(gpu - ref)
        print(f"beta {beta}: diferença máxima {dif.max():.3f}, média {dif.mean():.3f} ({device})")
        assert dif.max() <= TOLERANCIA, f"FDA GPU difere do numpy (beta {beta}): {dif.max():.3f}"
        assert np.abs(gpu - src).max() > 1, "o FDA não alterou a imagem"
    print("ok: fda_torch == fda")


if __name__ == "__main__":
    main()
