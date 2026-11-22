"""Fase 4 completa com um só comando: sintético (GTA5) -> real (Cityscapes).

Uso:  python src/fase4.py        (~22 h na RTX 2060 SUPER: afinação ~7–8 h + 5 treinos de ~2h50)

Pergunta: quanto da diferença entre um modelo treinado só com o GTA5 (G1) e um treinado com dados
reais (R2) é recuperada pelo FDA e por filtros fotométricos, sem usar nenhum label real?

1. tuning.py: afina lr, beta do FDA e filtros na validação (cityscapes_valsplit) -> configs/final.yaml
2. treina R2, G1, G2, G3, G4 (40 000 iterações, com os valores de configs/final.yaml)
3. avalia no TESTE (cityscapes_val, nunca usado para escolher nada) -> results/metrics.csv
4. tabela results/analise/tabela_sint_real.csv e figura report/figures/fase4_sint_real.png
Experiências já treinadas são saltadas; treinos interrompidos continuam.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import fase3
from dataset import ROOT
from prepare_data import CATEGORIES

SRC = Path(__file__).resolve().parent
EXPS = ["R2", "G1", "G2", "G3", "G4"]
NOMES = {"R2": "Cityscapes (real)", "G1": "GTA5", "G2": "GTA5 + filtros",
         "G3": "GTA5 + FDA", "G4": "GTA5 + FDA + filtros"}


def tabela():
    """mIoU e IoU por classe no cityscapes_val; diferença para R2 e % da diferença G1->R2 recuperada:
    recuperado = (mIoU(Gk) - mIoU(G1)) / (mIoU(R2) - mIoU(G1)) x 100."""
    df = pd.read_csv(ROOT / "results" / "metrics.csv")
    df = df[(df.test_set == "cityscapes_val") & (df.condition == "all")].set_index("exp").loc[EXPS]
    t = df[["mIoU"] + [f"IoU {c}" for c in CATEGORIES]].copy()
    t.insert(0, "treino", [NOMES[e] for e in EXPS])
    t["diferenca para R2"] = (t["mIoU"] - t.loc["R2", "mIoU"]).round(2)
    gap = t.loc["R2", "mIoU"] - t.loc["G1", "mIoU"]
    t["% recuperada (G1->R2)"] = [round(100 * (t.loc[e, "mIoU"] - t.loc["G1", "mIoU"]) / gap, 1)
                                  if e in ("G2", "G3", "G4") else np.nan for e in EXPS]
    t.index.name = "exp"
    fase3.OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(fase3.OUT / "tabela_sint_real.csv", encoding="utf-8-sig")
    return t


def figura(t, path=None):
    """Barras horizontais de mIoU; a linha tracejada é o teto real (R2)."""
    exps = ["G1", "G2", "G3", "G4", "R2"]
    y = np.arange(len(exps))[::-1]
    cores = [fase3.LARANJA] * 4 + [fase3.AZUL]
    fig, ax = fase3.plt.subplots(figsize=(8, 3.6))
    ax.barh(y, t.loc[exps, "mIoU"], color=cores, height=0.6)
    ax.axvline(t.loc["R2", "mIoU"], color=fase3.TINTA2, lw=1, ls="--")
    for yi, e in zip(y, exps):
        txt = f"{t.loc[e, 'mIoU']:.1f}"
        if e in ("G2", "G3", "G4"):
            txt += f"   ({t.loc[e, '% recuperada (G1->R2)']:+.0f}% da diferença recuperada)"
        ax.text(t.loc[e, "mIoU"] + 0.8, yi, txt, va="center", fontsize=9, color=fase3.TINTA, zorder=3,
                bbox=dict(fc="white", ec="none", pad=0.6))          # fundo branco por cima da linha do R2
    ax.set_yticks(y, [f"{e} · {NOMES[e]}" for e in exps])
    ax.set_xlim(0, 100)
    ax.set_xlabel("mIoU (%) no Cityscapes val (teste)")
    ax.grid(axis="x", color="#e1e0d9", lw=0.7)
    ax.set_axisbelow(True)
    fase3.limpa(ax)
    ax.set_title("Sintético -> real: quanto o FDA e os filtros aproximam o GTA5 dos dados reais", pad=12)
    fig.savefig(path or fase3.FIG / "fase4_sint_real.png")
    fase3.plt.close(fig)


def main():
    run = lambda script, *a: subprocess.run([sys.executable, str(SRC / script), *a], check=True)
    run("tuning.py")
    for exp in EXPS:
        if (ROOT / "checkpoints" / f"{exp}.pt").exists():
            print(f"[ok] {exp} já treinada")
            continue
        run("train.py", "--exp", exp)
    run("evaluate.py", *EXPS, "--sets", "cityscapes_val")
    t = tabela()
    figura(t)
    print(t[["treino", "mIoU", "diferenca para R2", "% recuperada (G1->R2)"]].to_string())
    print(f"tabela em {fase3.OUT.relative_to(ROOT)}, figura em {fase3.FIG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
