"""Fase 2b: pré-treino no GTA5 + fine-tuning com imagens reais (quantas anotações reais o GTA poupa?).

Uso:  python src/fase2b.py        (precisa do modelo S1 da Fase 2)

1. cria os subconjuntos do Cityscapes train com 10% e 25% das imagens (sorteados com a seed;
   as 10% estão incluídas nas 25%), em data/processed/splits/cityscapes_train_<pct>.csv
2. treina F100, R10, F10, R25, F25 e o controlo R40k (ver train.py)
3. avalia estas experiências (results/metrics.csv)

Como na Fase 2: experiências já treinadas são saltadas e treinos interrompidos continuam.
Tempo estimado na RTX 2060 SUPER: ~70 min por experiência (R40k ~2h20), ~8h no total.
"""
import random
import subprocess
import sys
from pathlib import Path

import pandas as pd

from dataset import CFG, PROC

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(__file__).resolve().parent
EXPS = ["F100", "R10", "F10", "R25", "F25", "R40k"]
PCTS = [10, 25]


def make_subsets():
    """Ordem aleatória (fixa pela seed) das imagens do Cityscapes train; cada subconjunto são as
    primeiras N imagens dessa ordem. Assim o modelo com e sem GTA vê exatamente as mesmas imagens."""
    df = pd.read_csv(PROC / "splits" / "cityscapes_train.csv")
    order = list(range(len(df)))
    random.Random(CFG["seed"]).shuffle(order)
    for pct in PCTS:
        n = round(len(df) * pct / 100)
        sub = df.iloc[sorted(order[:n])]
        sub.to_csv(PROC / "splits" / f"cityscapes_train_{pct}.csv", index=False)
        print(f"cityscapes_train_{pct}: {len(sub)} imagens")


if __name__ == "__main__":
    make_subsets()
    for exp in EXPS:
        if (ROOT / "checkpoints" / f"{exp}.pt").exists():
            print(f"[ok] {exp} já treinada")
            continue
        subprocess.run([sys.executable, str(SRC / "train.py"), "--exp", exp], check=True)
    subprocess.run([sys.executable, str(SRC / "evaluate.py"), *EXPS], check=True)
