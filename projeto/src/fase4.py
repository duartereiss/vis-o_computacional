"""Fase 4: sintético (GTA5) -> real (Cityscapes), dividida em etapas (cada uma pára no fim).

Uso:  python src/fase4.py              mostra o estado de cada etapa e qual é a próxima (não treina)
      python src/fase4.py <etapa>      corre só essa etapa
      python src/fase4.py tudo         todas as etapas seguidas (~22 h)

Etapas, por ordem (tempos medidos/estimados na RTX 2060 SUPER):
  afinar1   lr do encoder em G1 (3 treinos de 10 000 iterações)          ~2 h
  afinar2   beta do FDA em G3 (3 treinos)                                ~2 h 15
  afinar3   filtros em G2 (4 treinos) -> escreve configs/final.yaml      ~3 h
  R2, G1, G2, G3, G4   treino final (40 000 iterações) + avaliação       ~2 h 40 – 2 h 55 cada
  analise   tabela e figura (precisa das 5 experiências avaliadas)       ~1 min

Pergunta: quanto da diferença entre um modelo treinado só com o GTA5 (G1) e um treinado com dados
reais (R2) é recuperada pelo FDA e por filtros fotométricos, sem usar nenhum label real?

1. tuning.py: afina lr, beta do FDA e filtros na validação (cityscapes_valsplit) -> configs/final.yaml
2. treina R2, G1, G2, G3, G4 (40 000 iterações, com os valores de configs/final.yaml)
3. avalia no TESTE (cityscapes_val, nunca usado para escolher nada) -> results/metrics.csv
4. tabela results/analise/tabela_sint_real.csv e figura report/figures/fase4_sint_real.png
Experiências já treinadas são saltadas; treinos interrompidos continuam (basta repetir o comando).
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import fase3
from dataset import ROOT, read_split
from prepare_data import CATEGORIES, RAW

SRC = Path(__file__).resolve().parent
EXPS = ["R2", "G1", "G2", "G3", "G4"]
NOMES = {"R2": "Cityscapes (real)", "G1": "GTA5", "G2": "GTA5 + filtros",
         "G3": "GTA5 + FDA", "G4": "GTA5 + FDA + filtros"}
ETAPAS = ["afinar1", "afinar2", "afinar3"] + EXPS + ["analise"]
GTA5_TOTAL = 24966                                          # imagens das 10 partes do GTA5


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


# --- Etapas -------------------------------------------------------------------------------------

def run(script, *args):
    subprocess.run([sys.executable, str(SRC / script), *args], check=True)


def avaliadas():
    """Experiências da Fase 4 já avaliadas no teste (linha em metrics.csv)."""
    df = pd.read_csv(ROOT / "results" / "metrics.csv")
    return set(df[df.test_set == "cityscapes_val"]["exp"]) & set(EXPS)


def estado(etapa):
    """'feita', 'a meio' (treino interrompido) ou 'por fazer'."""
    if etapa.startswith("afinar"):
        import tuning
        passo = int(etapa[-1])
        _, _, params, valores = tuning.PASSOS[passo - 1]
        nomes = [tuning.nome_treino(passo, params, v) for v in valores]
        feitos = set(pd.read_csv(tuning.OUT)["nome"]) if tuning.OUT.exists() else set()
        if all(n in feitos for n in nomes):
            return "feita"
        meio = any(n in feitos or (ROOT / "checkpoints" / f"{n}_last.pt").exists() for n in nomes)
        return "a meio" if meio else "por fazer"
    if etapa in EXPS:
        if etapa in avaliadas():
            return "feita"
        return "a meio" if (ROOT / "checkpoints" / f"{etapa}_last.pt").exists() else "por fazer"
    return "feita" if (fase3.OUT / "tabela_sint_real.csv").exists() else "por fazer"


def verifica_gta5():
    """A afinação e os treinos com o GTA5 precisam do GTA5 completo (as 10 partes)."""
    n_raw = len(list((RAW / "gta5" / "images").glob("*.png")))
    n_split = len(read_split("gta5_train_full"))
    if n_raw < GTA5_TOTAL or n_split < 0.99 * n_raw:
        raise SystemExit(f"o GTA5 ainda não está completo ({n_raw} de {GTA5_TOTAL} imagens descarregadas, "
                         f"{n_split} no split gta5_train_full). Corre primeiro:\n"
                         "  python src/download_data.py\n  python src/prepare_data.py gta5_train_full")


def corre(etapa):
    anteriores = ETAPAS[:ETAPAS.index(etapa)]
    if etapa.startswith("afinar") or etapa in EXPS:
        # as experiências finais precisam da afinação completa (configs/final.yaml)
        falta = [e for e in anteriores if e.startswith("afinar") and estado(e) != "feita"]
        if falta:
            raise SystemExit(f"falta fazer antes: {', '.join(falta)}")
        if etapa != "R2":
            verifica_gta5()
    if etapa.startswith("afinar"):
        run("tuning.py", "--passo", etapa[-1])
    elif etapa in EXPS:
        if not (ROOT / "checkpoints" / f"{etapa}.pt").exists():
            run("train.py", "--exp", etapa)
        run("evaluate.py", etapa, "--sets", "cityscapes_val")
    else:
        falta = [e for e in EXPS if e not in avaliadas()]
        if falta:
            raise SystemExit(f"a análise precisa das 5 experiências avaliadas; faltam: {', '.join(falta)}")
        t = tabela()
        figura(t)
        print(t[["treino", "mIoU", "diferenca para R2", "% recuperada (G1->R2)"]].to_string())
        print(f"tabela em {fase3.OUT.relative_to(ROOT)}, figura em {fase3.FIG.relative_to(ROOT)}")
    print(f"etapa {etapa} concluída")


def main():
    pedido = sys.argv[1] if len(sys.argv) > 1 else None
    if pedido is None:                                      # só mostra o estado
        estados = {e: estado(e) for e in ETAPAS}
        for e in ETAPAS:
            print(f"  {e:8s} {estados[e]}")
        prox = next((e for e in ETAPAS if estados[e] != "feita"), None)
        print(f"próxima etapa: python src/fase4.py {prox}" if prox else "Fase 4 concluída")
    elif pedido == "tudo":
        for e in ETAPAS:
            if estado(e) != "feita":
                corre(e)
    elif pedido in ETAPAS:
        corre(pedido)
    else:
        raise SystemExit(f"etapa desconhecida: {pedido}. Etapas: {', '.join(ETAPAS)} ou tudo")


if __name__ == "__main__":
    main()
