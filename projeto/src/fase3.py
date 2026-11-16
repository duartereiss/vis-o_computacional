"""Fase 3 completa com um só comando: tabelas, gráficos, exemplos qualitativos e análise de erros.

Uso:  python src/fase3.py        (precisa de results/metrics.csv e dos checkpoints da Fase 2; ~5 min)

Nenhum número é escrito à mão: tudo é calculado a partir de results/metrics.csv, das matrizes de
confusão (results/confusion/) e, para os exemplos e a verificação, dos modelos treinados.

Saídas em results/analise/:
  tabela_miou.csv, tabela_mf1.csv     experiência x conjunto de teste
  tabela_iou_classes.csv              IoU de cada classe, por experiência e conjunto de teste
  tabela_comparacoes.csv              diferenças de mIoU que respondem às perguntas do projeto
  tabela_erros.csv                    as 3 confusões mais frequentes de cada modelo
  tabela_pixeis.csv                   % de pixéis de cada classe nos conjuntos de teste
  verificacao_treino.csv              desempenho de cada modelo nas suas imagens de treino
  tabela_fase2b_miou.csv              Fase 2b: mIoU com 10/25/100% das imagens reais, com e sem GTA5
  tabela_fase2b_comparacoes.csv       Fase 2b: diferenças de mIoU (F - R, F100 - R40k, F100 - M1)
  tabela_fase2b_classes.csv           Fase 2b: diferença de IoU por classe com e sem pré-treino no GTA5
Saídas em report/figures/:
  fase3_miou.png, fase3_diferenca_dominio.png, fase3_iou_classes.png, fase3_ganho_vs_R.png,
  fase3_confusao.png, fase3_exemplos.jpg, fase3_fase2b_curva.png
(a análise da Fase 2b só é feita se a Fase 2b já tiver corrido: python src/fase2b.py)
"""
import random

import cv2
import matplotlib

matplotlib.use("Agg")                                   # só grava ficheiros, não abre janelas
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import LinearSegmentedColormap

from dataset import CFG, PROC, ROOT, SegDataset, read_split, to_tensor
from evaluate import confusion, metrics, predict
from prepare_data import CATEGORIES
from show_samples import colorize, legend
from train import build_model

OUT = ROOT / "results" / "analise"
FIG = ROOT / "report" / "figures"
CONF = ROOT / "results" / "confusion"
N = len(CATEGORIES)

# ordem fixa em todas as tabelas e figuras
EXPS = ["R", "S1", "S2", "S3", "S4", "M1", "M2", "M3", "M4"]
TREINO = {"R": "Cityscapes", "S1": "GTA5", "S2": "VIPER bom tempo", "S3": "VIPER mau tempo",
          "S4": "GTA5 + FDA", "M1": "CS + GTA5", "M2": "CS + VIPER mau tempo",
          "M3": "CS + mau tempo artificial", "M4": "CS + GTA5 + FDA"}
# (conjunto de teste, condição, nome nas figuras)
TESTES = [("cityscapes_val", "all", "Cityscapes"), ("acdc_val", "all", "ACDC total"),
          ("acdc_val", "fog", "nevoeiro"), ("acdc_val", "night", "noite"),
          ("acdc_val", "rain", "chuva"), ("acdc_val", "snow", "neve")]
# (A, B, o que a diferença A - B responde)
COMPARACOES = [
    ("S1", "R", "só GTA5 vs dados reais"),
    ("S4", "R", "melhor modelo só sintético vs dados reais"),
    ("S4", "S1", "o FDA ajuda sem dados reais?"),
    ("S3", "S2", "o mau tempo sintético ajuda?"),
    ("M1", "R", "juntar GTA5 aos dados reais ajuda?"),
    ("M2", "R", "juntar VIPER mau tempo aos dados reais ajuda?"),
    ("M3", "R", "o mau tempo artificial ajuda?"),
    ("M4", "R", "juntar GTA5 com FDA aos dados reais ajuda?"),
    ("M4", "M1", "o FDA ajuda com dados reais?"),
    ("M1", "M2", "mais variedade (GTA5) vs tempo certo (VIPER)"),
    ("M4", "M3", "dados sintéticos com FDA vs filtros de mau tempo"),
]

# Aparência: um só tom para magnitudes; azul/vermelho com centro neutro para ganhos/perdas
TINTA, TINTA2, GRELHA = "#0b0b0b", "#52514e", "#c3c2b7"
AZUL, LARANJA = "#2a78d6", "#eb6834"
SEQ = LinearSegmentedColormap.from_list("azul", ["#ffffff", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div", ["#a82a2a", "#e34948", "#f0efec", "#2a78d6", "#104281"])
plt.rcParams.update({"font.size": 10, "text.color": TINTA, "axes.labelcolor": TINTA2, "xtick.color": TINTA2,
                     "ytick.color": TINTA2, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "savefig.dpi": 200, "savefig.bbox": "tight"})


def carrega_metricas():
    df = pd.read_csv(ROOT / "results" / "metrics.csv")
    falta = set(EXPS) - set(df["exp"])
    if falta:
        raise SystemExit(f"faltam experiências em metrics.csv: {sorted(falta)}; corre primeiro a Fase 2")
    return df


def valor(df, exp, test, cond, coluna):
    return df[(df.exp == exp) & (df.test_set == test) & (df.condition == cond)][coluna].iloc[0]


def tabela(df, coluna):
    """Experiência x conjunto de teste, para uma coluna de metrics.csv."""
    t = pd.DataFrame({nome: [valor(df, e, ts, c, coluna) for e in EXPS] for ts, c, nome in TESTES}, index=EXPS)
    t.index.name = "exp"
    return t


# --- Tabelas ---------------------------------------------------------------------------------

def tabelas(df):
    miou = tabela(df, "mIoU")
    miou.insert(0, "treino", pd.Series(TREINO))
    miou.to_csv(OUT / "tabela_miou.csv", encoding="utf-8-sig")
    tabela(df, "mF1").to_csv(OUT / "tabela_mf1.csv", encoding="utf-8-sig")

    colunas = ["exp", "test_set", "condition", "images"] + [f"IoU {c}" for c in CATEGORIES]
    df[colunas].to_csv(OUT / "tabela_iou_classes.csv", index=False, encoding="utf-8-sig")

    linhas = []
    t = tabela(df, "mIoU")
    for a, b, pergunta in COMPARACOES:
        linhas.append({"comparacao": f"{a} - {b}", "pergunta": pergunta,
                       **{nome: round(t.loc[a, nome] - t.loc[b, nome], 2) for *_, nome in TESTES}})
    pd.DataFrame(linhas).to_csv(OUT / "tabela_comparacoes.csv", index=False, encoding="utf-8-sig")

    # erros: as 3 confusões (verdade -> previsão) que mais pixéis ocupam
    erros = []
    for exp in EXPS:
        for ts, cond, nome in TESTES:
            cm = np.load(CONF / f"{exp}_{ts}_{cond}.npy").astype(float)
            fora = cm.copy()
            np.fill_diagonal(fora, 0)
            for k in np.argsort(-fora, axis=None)[:3]:
                i, j = np.unravel_index(k, cm.shape)
                erros.append({"exp": exp, "teste": nome, "verdade": CATEGORIES[i], "previsto": CATEGORIES[j],
                              "% de todos os pixeis": round(100 * cm[i, j] / cm.sum(), 2),
                              "% da classe verdadeira": round(100 * cm[i, j] / cm[i].sum(), 1)})
    pd.DataFrame(erros).to_csv(OUT / "tabela_erros.csv", index=False, encoding="utf-8-sig")

    # quantos pixéis de cada classe existem em cada teste (a verdade é igual em todas as experiências)
    pix = {nome: 100 * np.load(CONF / f"R_{ts}_{c}.npy").sum(1) / np.load(CONF / f"R_{ts}_{c}.npy").sum()
           for ts, c, nome in TESTES}
    pd.DataFrame(pix, index=CATEGORIES).round(2).to_csv(OUT / "tabela_pixeis.csv", encoding="utf-8-sig")


# --- Gráficos --------------------------------------------------------------------------------

def celulas(ax, m, fmt, vmax_claro):
    """Escreve o valor em cada célula: branco sobre as cores escuras, preto nas claras."""
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if not np.isnan(m[i, j]) and fmt(m[i, j]):
                ax.text(j, i, fmt(m[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if abs(m[i, j]) > vmax_claro else TINTA)


def limpa(ax):
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def rotulos(exps):
    return [f"{e} · {TREINO[e]}" for e in exps]


def fig_miou(df):
    t = tabela(df, "mIoU")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    im = ax.imshow(t.values, cmap=SEQ, vmin=0, vmax=100, aspect="auto")
    celulas(ax, t.values, lambda v: f"{v:.1f}", 58)
    ax.set_xticks(range(t.shape[1]), t.columns)
    ax.set_yticks(range(len(EXPS)), rotulos(EXPS))
    ax.xaxis.tick_top()
    limpa(ax)
    ax.set_title("mIoU (%) por experiência e conjunto de teste", pad=28)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="mIoU (%)").outline.set_visible(False)
    fig.savefig(FIG / "fase3_miou.png")
    plt.close(fig)


def fig_diferenca(df):
    """Dois pontos por experiência: quanto se perde do bom tempo (Cityscapes) para o mau tempo (ACDC)."""
    t = tabela(df, "mIoU")
    y = np.arange(len(EXPS))[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hlines(y, t["ACDC total"], t["Cityscapes"], color=GRELHA, lw=1.5, zorder=1)
    ax.scatter(t["Cityscapes"], y, s=55, color=AZUL, edgecolor="white", lw=1.5, zorder=2, label="Cityscapes (bom tempo)")
    ax.scatter(t["ACDC total"], y, s=55, color=LARANJA, edgecolor="white", lw=1.5, zorder=2, label="ACDC (mau tempo)")
    for yi, e in zip(y, EXPS):                          # à direita: a queda em pontos
        ax.text(84, yi, f"{t.loc[e, 'ACDC total'] - t.loc[e, 'Cityscapes']:+.1f}", va="center", ha="right", color=TINTA)
    ax.text(84, len(EXPS) - 0.35, "diferença", ha="right", color=TINTA2, fontsize=9)
    ax.set_yticks(y, rotulos(EXPS))
    ax.set_xlim(20, 85)
    ax.set_ylim(-0.6, len(EXPS) - 0.1)
    ax.set_xlabel("mIoU (%)")
    ax.grid(axis="x", color="#e1e0d9", lw=0.7)
    ax.set_axisbelow(True)
    limpa(ax)
    ax.set_title("Os modelos com dados reais perdem mais no mau tempo, mas ainda assim ficam acima", pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, handletextpad=0.2)
    fig.savefig(FIG / "fase3_diferenca_dominio.png")
    plt.close(fig)


def matriz_classes(df, test):
    d = df[(df.test_set == test) & (df.condition == "all")].set_index("exp")
    return d.loc[EXPS, [f"IoU {c}" for c in CATEGORIES]].values


def fig_classes(df):
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 7.2))
    for ax, test, nome in zip(axes, ["cityscapes_val", "acdc_val"], ["Cityscapes", "ACDC (total)"]):
        m = matriz_classes(df, test)
        im = ax.imshow(m, cmap=SEQ, vmin=0, vmax=100, aspect="auto")
        celulas(ax, m, lambda v: f"{v:.0f}", 58)
        ax.set_xticks(range(N), CATEGORIES, rotation=30, ha="left")
        ax.set_yticks(range(len(EXPS)), rotulos(EXPS))
        ax.xaxis.tick_top()
        limpa(ax)
        ax.set_title(f"IoU (%) por classe: {nome}", pad=46)
        fig.colorbar(im, ax=ax, fraction=0.02, pad=0.015).outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fase3_iou_classes.png")
    plt.close(fig)


def fig_ganho(df):
    """Diferença de IoU por classe em relação à referência R, em imagens reais de mau tempo."""
    m = matriz_classes(df, "acdc_val")
    d = m[1:] - m[0]                                    # linha 0 = R
    fig, ax = plt.subplots(figsize=(9.5, 3.9))
    im = ax.imshow(d, cmap=DIV, vmin=-30, vmax=30, aspect="auto")
    celulas(ax, d, lambda v: f"{v:+.0f}", 17)
    ax.set_xticks(range(N), CATEGORIES, rotation=30, ha="left")
    ax.set_yticks(range(len(EXPS) - 1), rotulos(EXPS[1:]))
    ax.xaxis.tick_top()
    limpa(ax)
    ax.set_title("Diferença de IoU para a referência R, por classe, no ACDC (pontos; azul = melhor que R)", pad=46)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.015).outline.set_visible(False)
    fig.savefig(FIG / "fase3_ganho_vs_R.png")
    plt.close(fig)


# --- Fase 2b: pré-treino no GTA5 + fine-tuning -----------------------------------------------

# (% de imagens reais do Cityscapes, sem GTA, com pré-treino no GTA5)
CURVA = [(10, "R10", "F10"), (25, "R25", "F25"), (100, "R", "F100")]
# (A, B, o que a diferença A - B responde)
COMPARACOES_2B = [
    ("F10", "R10", "pré-treino GTA5 com 10% das imagens reais"),
    ("F25", "R25", "pré-treino GTA5 com 25% das imagens reais"),
    ("F100", "R", "pré-treino GTA5 com 100% das imagens reais"),
    ("F100", "R40k", "pré-treino GTA5 vs só treinar mais tempo (mesmo nº total de iterações)"),
    ("F100", "M1", "GTA5 como pré-treino vs misturado com os dados reais"),
    ("R25", "R", "quanto se perde com só 25% das imagens reais"),
]
FUNDO = dict(fc="white", ec="none", pad=0.6)             # fundo branco atrás dos números
EXPS_2B = ["R10", "F10", "R25", "F25", "R", "F100", "R40k", "M1"]
DESC_2B = {"R10": (10, "não"), "F10": (10, "sim"), "R25": (25, "não"), "F25": (25, "sim"),
           "R": (100, "não"), "F100": (100, "sim"), "R40k": (100, "não (40k iterações)"),
           "M1": (100, "misturado no treino")}


def tabelas_2b(df):
    t = pd.DataFrame({nome: [valor(df, e, ts, c, "mIoU") for e in EXPS_2B] for ts, c, nome in TESTES},
                     index=EXPS_2B)
    t.insert(0, "% imagens reais", [DESC_2B[e][0] for e in EXPS_2B])
    t.insert(1, "GTA5", [DESC_2B[e][1] for e in EXPS_2B])
    t.index.name = "exp"
    t.to_csv(OUT / "tabela_fase2b_miou.csv", encoding="utf-8-sig")

    linhas = []
    for a, b, pergunta in COMPARACOES_2B:
        linhas.append({"comparacao": f"{a} - {b}", "pergunta": pergunta,
                       **{nome: round(t.loc[a, nome] - t.loc[b, nome], 2) for *_, nome in TESTES}})
    pd.DataFrame(linhas).to_csv(OUT / "tabela_fase2b_comparacoes.csv", index=False, encoding="utf-8-sig")

    # diferença de IoU por classe (com GTA - sem GTA): em que classes o pré-treino ajuda?
    linhas = []
    for a, b, _ in COMPARACOES_2B[:4]:
        for ts, nome in [("cityscapes_val", "Cityscapes"), ("acdc_val", "ACDC total")]:
            linhas.append({"comparacao": f"{a} - {b}", "teste": nome,
                           **{c: round(valor(df, a, ts, "all", f"IoU {c}") - valor(df, b, ts, "all", f"IoU {c}"), 1)
                              for c in CATEGORIES}})
    pd.DataFrame(linhas).to_csv(OUT / "tabela_fase2b_classes.csv", index=False, encoding="utf-8-sig")
    return t


def fig_curva_2b(t):
    """mIoU em função da % de imagens reais, com e sem pré-treino no GTA5 (eixo x logarítmico)."""
    pct = [p for p, *_ in CURVA]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharex=True)
    for ax, nome in zip(axes, ["Cityscapes", "ACDC total"]):
        sem = [t.loc[r, nome] for _, r, _ in CURVA]
        com = [t.loc[f, nome] for *_, f in CURVA]
        ax.plot(pct, sem, "-o", color=AZUL, lw=2, ms=6, mec="white", label="ImageNet → Cityscapes")
        ax.plot(pct, com, "-o", color=LARANJA, lw=2, ms=6, mec="white", label="ImageNet → GTA5 → Cityscapes")
        ax.plot(100, t.loc["R40k", nome], "D", color=TINTA2, ms=6, mec="white",
                label="R40k: só Cityscapes, 40k iterações")
        ax.plot(100, t.loc["M1", nome], "s", color=TINTA, ms=6, mec="white", label="M1: Cityscapes + GTA5 misturados")
        # valores: sem GTA à esquerda do ponto, com GTA à direita (assim não se sobrepõem)
        for x, y in zip(pct, sem):
            ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(-7, 0), ha="right",
                        va="center", color=AZUL, fontsize=8, bbox=FUNDO)
        for x, y in zip(pct, com):
            ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(7, 0), ha="left",
                        va="center", color=LARANJA, fontsize=8, bbox=FUNDO)
        ax.set_xscale("log")
        ax.set_xticks(pct, [f"{p}%" for p in pct])
        ax.minorticks_off()
        ax.set_xlim(7, 160)
        ax.margins(y=0.12)
        ax.set_xlabel("imagens reais anotadas (% do Cityscapes train)")
        ax.set_ylabel("mIoU (%)")
        ax.grid(color="#e1e0d9", lw=0.7)
        ax.set_axisbelow(True)
        limpa(ax)
        ax.set_title(f"Teste: {nome}")
    fig.suptitle("Pré-treino no GTA5: ganho pequeno no Cityscapes, nenhum ganho claro no ACDC (mau tempo)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.savefig(FIG / "fase3_fase2b_curva.png")
    plt.close(fig)


def fase2b(df):
    falta = set(EXPS_2B) - set(df["exp"])
    if falta:
        print(f"[aviso] Fase 2b por fazer (faltam {sorted(falta)}): análise da Fase 2b saltada")
        return
    fig_curva_2b(tabelas_2b(df))


def fig_confusao():
    """Matrizes de confusão normalizadas por linha: para onde vão os pixéis de cada classe verdadeira."""
    exps = ["R", "S1", "S2", "M4"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.4), sharex=True, sharey=True)
    for linha, (ts, cond, nome) in zip(axes, [TESTES[0], TESTES[1]]):
        for ax, e in zip(linha, exps):
            cm = np.load(CONF / f"{e}_{ts}_{cond}.npy").astype(float)
            r = 100 * cm / cm.sum(1, keepdims=True)
            ax.imshow(r, cmap=SEQ, vmin=0, vmax=100)
            celulas(ax, r, lambda v: f"{v:.0f}" if v >= 10 else "", 58)
            ax.set_title(f"{e} · {TREINO[e]} — {nome}", fontsize=10)
            ax.set_xticks(range(N), CATEGORIES, rotation=90)
            ax.set_yticks(range(N), CATEGORIES)
            limpa(ax)
    for ax in axes[1]:
        ax.set_xlabel("previsto")
    for ax in axes[:, 0]:
        ax.set_ylabel("verdade")
    fig.suptitle("% dos pixéis de cada classe verdadeira, por classe prevista (só valores de 10% ou mais)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=2.5)
    fig.savefig(FIG / "fase3_confusao.png")
    plt.close(fig)


# --- Com os modelos: exemplos qualitativos e verificação -------------------------------------

def carrega_modelo(exp, device):
    model = build_model().to(device)
    model.load_state_dict(torch.load(ROOT / "checkpoints" / f"{exp}.pt", map_location=device))
    return model.eval()


def fig_exemplos(device):
    """Uma imagem de cada conjunto, escolhida ao acaso com a seed (não são escolhidas à mão)."""
    colunas = ["R", "S1", "S2", "S4", "M4"]
    rng = random.Random(CFG["seed"])
    cs, acdc = read_split("cityscapes_val"), read_split("acdc_val")
    linhas = [("Cityscapes", rng.choice(cs))]
    for cond, nome in [("fog", "nevoeiro"), ("night", "noite"), ("rain", "chuva"), ("snow", "neve")]:
        linhas.append((nome, rng.choice([r for r in acdc if r["condition"] == cond])))

    tam = (380, 200)
    previsoes = {e: [] for e in colunas}
    for e in colunas:
        model = carrega_modelo(e, device)
        for _, r in linhas:
            img = cv2.imread(str(PROC / r["image"]))
            mask = cv2.imread(str(PROC / r["mask"]), cv2.IMREAD_GRAYSCALE)
            x, _ = to_tensor(img, mask)
            pred = predict(model, x[None].to(device))[0].cpu().numpy().astype(np.uint8)
            previsoes[e].append(cv2.resize(colorize(pred), tam, interpolation=cv2.INTER_NEAREST))
        del model

    def titulo(im, texto):
        (w, h), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(im, (0, 0), (w + 12, h + 12), (0, 0, 0), -1)     # fundo escuro: legível em qualquer imagem
        cv2.putText(im, texto, (6, h + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        return im

    filas = []
    for i, (nome, r) in enumerate(linhas):
        img = cv2.resize(cv2.imread(str(PROC / r["image"])), tam)
        gt = cv2.imread(str(PROC / r["mask"]), cv2.IMREAD_GRAYSCALE)
        gt = cv2.resize(colorize(gt), tam, interpolation=cv2.INTER_NEAREST)
        cel = [titulo(img, nome.replace("ç", "c")), titulo(gt, "verdade")]
        cel += [titulo(previsoes[e][i].copy(), e) for e in colunas]
        filas.append(np.hstack(cel))
    grelha = np.vstack(filas)
    grelha = np.vstack([grelha, legend(grelha.shape[1], per_row=13)])
    cv2.imwrite(str(FIG / "fase3_exemplos.jpg"), grelha, [cv2.IMWRITE_JPEG_QUALITY, 90])


@torch.no_grad()
def verificacao_treino(device, n=200):
    """Cada modelo nas SUAS imagens de treino (sem augmentations). Não mede generalização: serve para
    confirmar que o treino e as etiquetas estão bem. Se um modelo acerta a estrada no seu próprio
    dataset e falha no Cityscapes, o problema está na diferença entre domínios."""
    linhas = []
    for exp, split in [("R", "cityscapes_train"), ("S1", "gta5_train"), ("S2", "viper_clear_train"),
                       ("S3", "viper_adverse_train")]:
        model = carrega_modelo(exp, device)
        ds = SegDataset([split])
        cm = torch.zeros(N, N, dtype=torch.long, device=device)
        for i in random.Random(CFG["seed"]).sample(range(len(ds)), n):
            x, y, _ = ds[i]
            cm += confusion(predict(model, x[None].to(device)), y[None].to(device))
        cm = cm.cpu().numpy()
        iou, _ = metrics(cm)
        linhas.append({"exp": exp, "split": split, "imagens": n, "mIoU": round(100 * np.nanmean(iou), 2),
                       "IoU estrada": round(100 * iou[0], 2), "IoU passeio": round(100 * iou[1], 2),
                       "% estrada prevista como passeio": round(100 * cm[0, 1] / cm[0].sum(), 1)})
        del model
    pd.DataFrame(linhas).to_csv(OUT / "verificacao_treino.csv", index=False, encoding="utf-8-sig")
    return pd.DataFrame(linhas)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    df = carrega_metricas()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tabelas(df)
    fig_miou(df)
    fig_diferenca(df)
    fig_classes(df)
    fig_ganho(df)
    fase2b(df)
    fig_confusao()
    fig_exemplos(device)
    print(verificacao_treino(device).to_string(index=False))
    print(f"tabelas em {OUT.relative_to(ROOT)}, figuras em {FIG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
