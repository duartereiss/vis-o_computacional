"""Intervalos de confiança (95%) por bootstrap para o mIoU e para as diferenças entre experiências.

Uso:  python src/bootstrap.py        (depois das Fases 2, 2b e 3; ~15 min, sem treinar nada)

Ideia (Efron, 1979): o conjunto de teste é só uma amostra das imagens possíveis. Para saber quanto o
mIoU mudaria com outras imagens, sorteiam-se "novos" conjuntos de teste COM REPOSIÇÃO a partir do que
existe (as mesmas N imagens, algumas repetidas e outras de fora), 1000 vezes, e calcula-se o mIoU em
cada um. O intervalo de 95% vai do percentil 2,5 ao 97,5 desses 1000 valores.

Diferenças entre dois modelos (bootstrap EMPARELHADO): em cada sorteio os dois modelos são avaliados
nas MESMAS imagens, por isso a dificuldade das imagens cancela-se. Se o intervalo da diferença não
inclui o 0, a diferença é consistente; se inclui, não se pode dizer qual dos dois é melhor.

Atenção: isto mede só a incerteza devida à escolha das imagens de teste, não a do treino (outra seed
daria outro modelo). E as imagens da mesma cidade/sequência não são independentes, por isso os
intervalos podem ser um pouco otimistas.

1. matrizes de confusão POR IMAGEM de cada modelo (results/confusion_por_imagem/, só na 1ª vez)
2. 1000 sorteios -> results/analise/bootstrap_miou.csv e bootstrap_comparacoes.csv
3. figura report/figures/bootstrap_comparacoes.png
"""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import fase3
from dataset import CFG, ROOT, SegDataset
from evaluate import N, TEST_SETS, confusion, info, predict
from train import build_model

B = 1000                                                    # nº de sorteios
POR_IMAGEM = ROOT / "results" / "confusion_por_imagem"
EXPS = list(dict.fromkeys(fase3.EXPS + fase3.EXPS_2B))       # as 15 experiências, sem repetidas
COMPARACOES = fase3.COMPARACOES + fase3.COMPARACOES_2B


# --- 1. Matrizes de confusão por imagem ----------------------------------------------------------

def confusoes_por_imagem(exp, device, tests=TEST_SETS):
    """Guarda, para cada conjunto de teste, uma matriz N x N por imagem e a condição de cada imagem.
    (a Fase 4 usa só tests=["cityscapes_val"]; o encoder do modelo vem de checkpoints/<exp>.json)"""
    model = None
    for test in tests:
        out = POR_IMAGEM / f"{exp}_{test}.npz"
        if out.exists():
            continue
        if model is None:
            model = build_model(info(exp).get("encoder")).to(device)
            model.load_state_dict(torch.load(ROOT / "checkpoints" / f"{exp}.pt", map_location=device))
            model.eval()
        cms, conds = [], []
        loader = DataLoader(SegDataset([test]), batch_size=1, num_workers=2)
        for x, y, cond in tqdm(loader, desc=f"{exp} / {test}", leave=False):
            cms.append(confusion(predict(model, x.to(device)), y.to(device)).cpu().numpy())
            conds.append(cond[0])
        cms = np.stack(cms).astype(np.int64)
        # verificação: a soma das matrizes por imagem tem de dar a matriz total da Fase 2
        total = np.load(ROOT / "results" / "confusion" / f"{exp}_{test}_all.npy")
        if not np.array_equal(cms.sum(0), total):
            print(f"[aviso] {exp}/{test}: soma por imagem difere da matriz da Fase 2 "
                  f"({np.abs(cms.sum(0) - total).sum()} pixéis)")
        np.savez_compressed(out, cms=cms, conds=np.array(conds))


def carrega(exp, test):
    d = np.load(POR_IMAGEM / f"{exp}_{test}.npz")
    return d["cms"], d["conds"]


# --- 2. Bootstrap --------------------------------------------------------------------------------

def miou(cms):
    """mIoU (%) de várias matrizes de uma vez: cms tem forma (B, N, N). Mesma regra da Fase 2:
    classes que não aparecem nem são previstas não entram na média."""
    tp = np.diagonal(cms, axis1=1, axis2=2).astype(float)
    fp, fn = cms.sum(1) - tp, cms.sum(2) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        return 100 * np.nanmean(tp / (tp + fp + fn), axis=1)


def sorteios(n, rng):
    """Matriz (B, n): quantas vezes cada imagem sai em cada sorteio com reposição."""
    idx = rng.integers(0, n, size=(B, n))
    return np.stack([np.bincount(linha, minlength=n) for linha in idx])


def bootstrap():
    rng = np.random.default_rng(CFG["seed"])
    valores = {}                                            # (exp, teste) -> B valores de mIoU
    linhas = []
    for test, cond, nome in fase3.TESTES:
        _, conds = carrega(EXPS[0], test)
        sel = np.ones(len(conds), bool) if cond == "all" else conds == cond
        pesos = sorteios(sel.sum(), rng)                    # os MESMOS sorteios para todos os modelos
        for exp in EXPS:
            cms = carrega(exp, test)[0][sel]
            # matriz de cada sorteio = soma das matrizes das imagens sorteadas (com repetições)
            boot = (pesos @ cms.reshape(len(cms), -1)).reshape(B, N, N)
            valores[exp, nome] = miou(boot)
            lo, hi = np.percentile(valores[exp, nome], [2.5, 97.5])
            linhas.append({"exp": exp, "teste": nome, "imagens": int(sel.sum()),
                           "mIoU": round(miou(cms.sum(0)[None])[0], 2),
                           "IC95 inf": round(lo, 2), "IC95 sup": round(hi, 2)})
    tab = pd.DataFrame(linhas)
    tab.to_csv(fase3.OUT / "bootstrap_miou.csv", index=False, encoding="utf-8-sig")

    linhas = []
    for a, b, pergunta in COMPARACOES:
        for *_, nome in fase3.TESTES:
            d = valores[a, nome] - valores[b, nome]
            lo, hi = np.percentile(d, [2.5, 97.5])
            real = (tab.set_index(["exp", "teste"]).loc[(a, nome), "mIoU"]
                    - tab.set_index(["exp", "teste"]).loc[(b, nome), "mIoU"])
            linhas.append({"comparacao": f"{a} - {b}", "pergunta": pergunta, "teste": nome,
                           "diferenca": round(real, 2), "IC95 inf": round(lo, 2), "IC95 sup": round(hi, 2),
                           "consistente": "sim" if lo > 0 or hi < 0 else "não (inclui 0)"})
    comp = pd.DataFrame(linhas)
    comp.to_csv(fase3.OUT / "bootstrap_comparacoes.csv", index=False, encoding="utf-8-sig")
    return comp


# --- 3. Figura -----------------------------------------------------------------------------------

def figura(comp):
    """Cada comparação: diferença de mIoU (ponto) e intervalo de 95% (barra). Cheio = não inclui 0."""
    testes = ["Cityscapes", "ACDC total"]
    nomes = [f"{a} - {b}" for a, b, _ in COMPARACOES]
    y = np.arange(len(nomes))[::-1]
    fig, axes = fase3.plt.subplots(1, 2, figsize=(10, 6.5), sharey=True)
    for ax, teste in zip(axes, testes):
        c = comp[comp.teste == teste].set_index("comparacao").loc[nomes]
        for yi, (_, r) in zip(y, c.iterrows()):
            cor = fase3.AZUL if r["diferenca"] > 0 else "#e34948"
            cheio = r["consistente"] == "sim"
            ax.hlines(yi, r["IC95 inf"], r["IC95 sup"], color=cor, lw=2)
            ax.plot(r["diferenca"], yi, "o", ms=6, color=cor if cheio else "white", mec=cor, mew=1.5)
        ax.axvline(0, color=fase3.TINTA2, lw=1)
        ax.grid(axis="x", color="#e1e0d9", lw=0.7)
        ax.set_axisbelow(True)
        fase3.limpa(ax)
        ax.set_xlabel("diferença de mIoU (pontos)")
        ax.set_title(f"Teste: {teste}")
    axes[0].set_yticks(y, nomes)
    fig.suptitle("Diferenças de mIoU com intervalo de confiança de 95% (bootstrap das imagens de teste)",
                 x=0.01, ha="left", fontweight="bold")
    fig.text(0.01, 0.005, "Ponto cheio: o intervalo não inclui 0 (diferença consistente). "
             "Ponto vazio: não se pode dizer qual é melhor.", color=fase3.TINTA2, fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(fase3.FIG / "bootstrap_comparacoes.png")
    fase3.plt.close(fig)


def main():
    POR_IMAGEM.mkdir(parents=True, exist_ok=True)
    fase3.OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for exp in EXPS:
        confusoes_por_imagem(exp, device)
    comp = bootstrap()
    figura(comp)
    pd.set_option("display.width", 200)
    print(comp[comp.teste.isin(["Cityscapes", "ACDC total"])]
          .drop(columns="pergunta").to_string(index=False))
    print(f"tabelas em {fase3.OUT.relative_to(ROOT)}, figura em {fase3.FIG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
