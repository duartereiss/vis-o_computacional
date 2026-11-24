"""Figuras extra para a apresentação e o relatório (sem treinar nada; ~10 s).

Uso:  python report/figuras_apresentacao.py
Saídas em report/figures/apresentacao/:
  gta_vs_real.jpg      uma imagem do GTA5 e uma do Cityscapes com as respetivas máscaras
  fda_espectro.png     o FDA passo a passo: amplitude do espectro de Fourier e a janela trocada
  filtros.jpg          imagem do GTA5 original e com os filtros fortes (recorte de fase4_metodos)
  gradcam_estrada.png  1ª linha do Grad-CAM (estrada) de fase4_gradcam.png
As imagens são sorteadas com a seed (nenhuma é escolhida à mão).
"""
import random
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dataset import CFG, PROC, ROOT, fda, read_split  # noqa: E402
from show_samples import colorize  # noqa: E402

OUT = ROOT / "report" / "figures" / "apresentacao"
FIG = ROOT / "report" / "figures"
BETA = yaml.safe_load((ROOT / "configs" / "final.yaml").read_text(encoding="utf-8"))["fda_beta"]


def gta_vs_real(rng):
    g = rng.choice(read_split("gta5_train_full"))
    c = rng.choice(read_split("cityscapes_train_tr"))
    tam = (640, 352)
    filas = []
    for r in (g, c):
        img = cv2.resize(cv2.imread(str(PROC / r["image"])), tam)
        m = cv2.resize(colorize(cv2.imread(str(PROC / r["mask"]), 0)), tam, interpolation=cv2.INTER_NEAREST)
        filas.append(np.hstack([img, np.full((tam[1], 12, 3), 255, np.uint8), m]))
    grelha = np.vstack([filas[0], np.full((12, filas[0].shape[1], 3), 255, np.uint8), filas[1]])
    cv2.imwrite(str(OUT / "gta_vs_real.jpg"), grelha, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return g, c


def amplitude(img):
    """log(1 + |F|) do canal de luminância, com a frequência 0 ao centro."""
    cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(cinza))))


def fda_espectro(g, c):
    src = cv2.imread(str(PROC / g["image"]))
    trg = cv2.resize(cv2.imread(str(PROC / c["image"])), (src.shape[1], src.shape[0]))
    out = fda(src, trg, BETA)
    h, w = src.shape[:2]
    b = int(np.floor(min(h, w) * BETA))
    fig, axes = plt.subplots(2, 3, figsize=(13, 5.4))
    paineis = [(src, "GTA5 (conteúdo)"), (trg, "Cityscapes (estilo)"), (out, f"resultado (beta = {BETA})")]
    for ax, (im, t) in zip(axes[0], paineis):
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        ax.set_title(t, fontsize=12)
    for ax, (im, t) in zip(axes[1], paineis):
        a = amplitude(im)
        ax.imshow(a, cmap="magma", vmin=np.percentile(a, 1), vmax=np.percentile(a, 99.8))
        ax.add_patch(plt.Rectangle((w // 2 - b, h // 2 - b), 2 * b + 1, 2 * b + 1, fill=False, ec="cyan", lw=1.6))
        ax.set_title("amplitude |F| (log); quadrado = baixas frequências", fontsize=10)
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "fda_espectro.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def recortes():
    m = cv2.imread(str(FIG / "fase4_metodos.jpg"))            # 2 filas x 5 colunas de 400 x 225
    cv2.imwrite(str(OUT / "filtros.jpg"), m[:, :800], [cv2.IMWRITE_JPEG_QUALITY, 92])
    gc = plt.imread(str(FIG / "fase4_gradcam.png"))
    h = gc.shape[0]
    plt.imsave(OUT / "gradcam_estrada.png", gc[int(0.065 * h):int(0.286 * h)])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(CFG["seed"])
    g, c = gta_vs_real(rng)
    fda_espectro(g, c)
    recortes()
    print(f"figuras em {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
