"""Fase 4 – análise extra (sem treinar nada): IoU por classe, bootstrap, Grad-CAM e exemplos de imagens.

Uso:  python src/fase4_extra.py      (depois de python src/fase4.py analise; ~5 min na GPU)

1. Por classe: IoU de cada classe no cityscapes_val (teste) e ganho de G2/G3/G4 sobre o G1;
   as confusões mais frequentes e as matrizes de confusão (para onde vão os pixéis de cada classe).
2. Bootstrap (igual a src/bootstrap.py, explicado lá): intervalos de 95% para o mIoU, para as
   diferenças entre experiências e para a "% da diferença G1->R2 recuperada".
3. Grad-CAM (Selvaraju et al., 2017; aula TP13) adaptado à segmentação: em vez do score de UMA
   classe para a imagem inteira, usa-se a soma do score (logit) da classe nos pixéis onde ela
   realmente está. O gradiente desse valor em relação aos mapas de características do último
   bloco do encoder diz quanto cada mapa contribui; a soma pesada dos mapas (só a parte positiva)
   mostra que zonas da imagem o modelo usou como evidência para essa classe. As classes mostradas
   são as 2 que mais ganham com o FDA (G3 - G1), calculadas a partir de metrics.csv.
4. Exemplos: imagens do teste com as previsões dos 5 modelos, e o que os filtros e o FDA fazem a
   uma imagem do GTA5. Todas as imagens são sorteadas com a seed (nenhuma é escolhida à mão).

Saídas em results/analise/:
  tabela_sint_real_classes.csv        IoU por classe (%), % de pixéis no teste, ganho sobre o G1
  tabela_sint_real_erros.csv          as 3 confusões (verdade -> previsto) mais frequentes de cada modelo
  bootstrap_sint_real_miou.csv        mIoU com intervalo de 95%
  bootstrap_sint_real_comparacoes.csv diferenças de mIoU e % recuperada, com intervalo de 95%
Saídas em report/figures/:
  fase4_classes.png, fase4_confusao.png, fase4_bootstrap.png, fase4_gradcam.png,
  fase4_exemplos.jpg, fase4_metodos.jpg
"""
import random

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

import bootstrap
import fase3
from dataset import CFG, PROC, ROOT, fda, photo_transform, read_split, to_tensor
from evaluate import info, predict
from fase4 import EXPS, NOMES
from prepare_data import CATEGORIES
from show_samples import colorize, legend
from train import build_model

plt = fase3.plt
N = len(CATEGORIES)
TESTE = "cityscapes_val"
FINAL = yaml.safe_load((ROOT / "configs" / "final.yaml").read_text(encoding="utf-8"))
ORDEM = ["G1", "G2", "G3", "G4", "R2"]                      # ordem das colunas nas figuras
# (A, B, o que a diferença A - B responde)
COMPARACOES = [
    ("G1", "R2", "quanto falta ao GTA5 para chegar ao modelo real?"),
    ("G2", "G1", "os filtros ajudam?"),
    ("G3", "G1", "o FDA ajuda?"),
    ("G4", "G1", "FDA + filtros ajudam?"),
    ("G4", "G3", "juntar os filtros ao FDA acrescenta alguma coisa?"),
    ("G3", "G2", "FDA vs filtros"),
]


def carrega_modelo(exp, device):
    model = build_model(info(exp).get("encoder")).to(device)
    model.load_state_dict(torch.load(ROOT / "checkpoints" / f"{exp}.pt", map_location=device))
    return model.eval()


def matriz(exp):
    return np.load(fase3.CONF / f"{exp}_{TESTE}_all.npy").astype(float)


# --- 1. Por classe ---------------------------------------------------------------------------------

def classes():
    df = pd.read_csv(ROOT / "results" / "metrics.csv")
    df = df[(df.test_set == TESTE) & (df.condition == "all")].set_index("exp")
    t = pd.DataFrame({e: df.loc[e, [f"IoU {c}" for c in CATEGORIES]].values for e in ORDEM}, index=CATEGORIES)
    pix = matriz("R2").sum(1)                                # a verdade é a mesma para todos os modelos
    t.insert(0, "% pixeis no teste", (100 * pix / pix.sum()).round(2))
    for e in ("G2", "G3", "G4"):
        t[f"ganho {e} - G1"] = (t[e] - t["G1"]).round(2)
    t.index.name = "classe"
    t.to_csv(fase3.OUT / "tabela_sint_real_classes.csv", encoding="utf-8-sig")

    # erros: as 3 confusões que mais pixéis ocupam, em cada modelo
    erros = []
    for e in ORDEM:
        cm = matriz(e)
        fora = cm.copy()
        np.fill_diagonal(fora, 0)
        for k in np.argsort(-fora, axis=None)[:3]:
            i, j = np.unravel_index(k, cm.shape)
            erros.append({"exp": e, "verdade": CATEGORIES[i], "previsto": CATEGORIES[j],
                          "% de todos os pixeis": round(100 * cm[i, j] / cm.sum(), 2),
                          "% da classe verdadeira": round(100 * cm[i, j] / cm[i].sum(), 1)})
    pd.DataFrame(erros).to_csv(fase3.OUT / "tabela_sint_real_erros.csv", index=False, encoding="utf-8-sig")
    return t


def fig_classes(t):
    """Esquerda: IoU por classe de cada modelo. Direita: ganho de cada método sobre o G1."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.6), gridspec_kw={"width_ratios": [5, 3]})
    m = t[ORDEM].values.astype(float)
    a1.imshow(m, cmap=fase3.SEQ, vmin=0, vmax=100, aspect="auto")
    fase3.celulas(a1, m, lambda v: f"{v:.0f}", 58)
    a1.set_xticks(range(len(ORDEM)), [f"{e}\n{NOMES[e]}" for e in ORDEM], fontsize=8)
    a1.set_title("IoU (%) por classe no Cityscapes val")

    g = t[[f"ganho {e} - G1" for e in ("G2", "G3", "G4")]].values.astype(float)
    lim = np.nanmax(np.abs(g))
    a2.imshow(g, cmap=fase3.DIV, vmin=-lim, vmax=lim, aspect="auto")
    fase3.celulas(a2, g, lambda v: f"{v:+.0f}", 0.6 * lim)
    a2.set_xticks(range(3), ["G2 - G1\nfiltros", "G3 - G1\nFDA", "G4 - G1\nFDA + filtros"], fontsize=8)
    a2.set_title("Ganho sobre o G1 (pontos)")
    for ax in (a1, a2):
        ax.set_yticks(range(N), [f"{c} ({p:.1f}%)" for c, p in zip(CATEGORIES, t["% pixeis no teste"])])
        fase3.limpa(ax)
    a2.set_yticklabels([])
    fig.text(0.01, 0.0, "Entre parênteses: % dos pixéis do teste que pertencem à classe.",
             color=fase3.TINTA2, fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(fase3.FIG / "fase4_classes.png")
    plt.close(fig)


def fig_confusao():
    """Matrizes de confusão normalizadas por linha: para onde vão os pixéis de cada classe verdadeira."""
    exps = ["G1", "G2", "G3", "R2"]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.9), sharey=True)
    for ax, e in zip(axes, exps):
        cm = matriz(e)
        r = 100 * cm / cm.sum(1, keepdims=True)
        ax.imshow(r, cmap=fase3.SEQ, vmin=0, vmax=100)
        fase3.celulas(ax, r, lambda v: f"{v:.0f}" if v >= 10 else "", 58)
        ax.set_title(f"{e} · {NOMES[e]}", fontsize=10)
        ax.set_xticks(range(N), CATEGORIES, rotation=90)
        ax.set_yticks(range(N), CATEGORIES)
        ax.set_xlabel("previsto")
        fase3.limpa(ax)
    axes[0].set_ylabel("verdade")
    fig.suptitle("Cityscapes val: % dos pixéis de cada classe verdadeira, por classe prevista "
                 "(só valores de 10% ou mais)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(fase3.FIG / "fase4_confusao.png")
    plt.close(fig)


# --- 2. Bootstrap ----------------------------------------------------------------------------------

def intervalo(v):
    lo, hi = np.percentile(v, [2.5, 97.5])
    return round(lo, 2), round(hi, 2)


def fase4_bootstrap(device):
    bootstrap.POR_IMAGEM.mkdir(parents=True, exist_ok=True)
    for e in ORDEM:                                          # matrizes por imagem (só na 1ª vez)
        bootstrap.confusoes_por_imagem(e, device, tests=[TESTE])
    cms = {e: bootstrap.carrega(e, TESTE)[0] for e in ORDEM}
    n = len(cms["R2"])
    pesos = bootstrap.sorteios(n, np.random.default_rng(CFG["seed"]))   # os MESMOS sorteios para todos
    valores = {e: bootstrap.miou((pesos @ c.reshape(n, -1)).reshape(-1, N, N)) for e, c in cms.items()}
    real = {e: bootstrap.miou(c.sum(0)[None])[0] for e, c in cms.items()}

    tab = pd.DataFrame([{"exp": e, "treino": NOMES[e], "imagens": n, "mIoU": round(real[e], 2),
                         **dict(zip(["IC95 inf", "IC95 sup"], intervalo(valores[e])))} for e in ORDEM])
    tab.to_csv(fase3.OUT / "bootstrap_sint_real_miou.csv", index=False, encoding="utf-8-sig")

    linhas = []
    for a, b, pergunta in COMPARACOES:
        lo, hi = intervalo(valores[a] - valores[b])
        linhas.append({"medida": "diferenca de mIoU (pontos)", "comparacao": f"{a} - {b}", "pergunta": pergunta,
                       "valor": round(real[a] - real[b], 2), "IC95 inf": lo, "IC95 sup": hi,
                       "consistente": "sim" if lo > 0 or hi < 0 else "não (inclui 0)"})
    # % recuperada = (Gk - G1) / (R2 - G1) x 100, calculada em cada sorteio
    for e in ("G2", "G3", "G4"):
        v = 100 * (valores[e] - valores["G1"]) / (valores["R2"] - valores["G1"])
        lo, hi = intervalo(v)
        linhas.append({"medida": "% recuperada (G1->R2)", "comparacao": e, "pergunta": f"{NOMES[e]}",
                       "valor": round(100 * (real[e] - real["G1"]) / (real["R2"] - real["G1"]), 1),
                       "IC95 inf": lo, "IC95 sup": hi, "consistente": "sim" if lo > 0 else "não (inclui 0)"})
    comp = pd.DataFrame(linhas)
    comp.to_csv(fase3.OUT / "bootstrap_sint_real_comparacoes.csv", index=False, encoding="utf-8-sig")
    return comp


def fig_bootstrap(comp):
    """Cada diferença: valor (ponto) e intervalo de 95% (barra). Cheio = o intervalo não inclui 0."""
    c = comp[comp.medida.str.startswith("diferenca")]
    y = np.arange(len(c))[::-1]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for yi, (_, r) in zip(y, c.iterrows()):
        cor = fase3.AZUL if r["valor"] > 0 else "#e34948"
        ax.hlines(yi, r["IC95 inf"], r["IC95 sup"], color=cor, lw=2)
        ax.plot(r["valor"], yi, "o", ms=6, color=cor if r["consistente"] == "sim" else "white", mec=cor, mew=1.5)
    ax.axvline(0, color=fase3.TINTA2, lw=1)
    ax.set_yticks(y, [f"{r.comparacao}  ({r.pergunta})" for r in c.itertuples()])
    ax.grid(axis="x", color="#e1e0d9", lw=0.7)
    ax.set_axisbelow(True)
    fase3.limpa(ax)
    ax.set_xlabel("diferença de mIoU no Cityscapes val (pontos), intervalo de 95% por bootstrap")
    ax.set_title("Sintético -> real: diferenças entre experiências e a sua incerteza")
    fig.savefig(fase3.FIG / "fase4_bootstrap.png")
    plt.close(fig)


# --- 3. Grad-CAM -----------------------------------------------------------------------------------

def grad_cam(model, x, classe, regiao):
    """Grad-CAM para segmentação. x: (1, 3, H, W) normalizado; regiao: (H, W) 0/1, os pixéis da classe.
    Devolve (mapa H x W entre 0 e 1, previsão H x W)."""
    guardado = {}

    def gancho(_modulo, _entrada, saida):                    # guarda o último mapa de características
        saida[-1].retain_grad()                              # do encoder (1/32 da resolução, 256 canais)
        guardado["A"] = saida[-1]

    h = model.encoder.register_forward_hook(gancho)
    model.zero_grad()
    logits = model(x)                                        # float32, com gradientes (sem no_grad)
    h.remove()
    alvo = (logits[0, classe] * regiao).sum()                # score da classe na zona onde ela está
    alvo.backward()
    A, G = guardado["A"][0], guardado["A"].grad[0]           # (256, h, w)
    pesos = G.mean(dim=(1, 2))                               # importância de cada mapa = gradiente médio
    cam = F.relu((pesos[:, None, None] * A).sum(0))          # só a evidência A FAVOR da classe
    cam = F.interpolate(cam[None, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam / (cam.max() + 1e-8)
    return cam.detach().cpu().numpy(), logits[0].argmax(0).cpu().numpy()


def fig_gradcam(t, device, por_classe=2):
    """Para as 2 classes que mais ganham com o FDA: imagens sorteadas onde a classe ocupa pelo menos
    5% dos pixéis; Grad-CAM do G1, G3 e R2 para essa classe."""
    top = t["ganho G3 - G1"].sort_values(ascending=False).index[:2]
    rng = random.Random(CFG["seed"])
    rows = read_split(TESTE)
    mascaras = [cv2.imread(str(PROC / r["mask"]), cv2.IMREAD_GRAYSCALE) for r in rows]
    casos = []
    for nome in top:
        c = CATEGORIES.index(nome)
        cand = [i for i, m in enumerate(mascaras) if (m == c).sum() >= 0.05 * (m != 255).sum()]
        casos += [(c, i) for i in rng.sample(cand, por_classe)]

    exps = ["G1", "G3", "R2"]
    res = {}
    for e in exps:
        model = carrega_modelo(e, device)
        for c, i in casos:
            img = cv2.imread(str(PROC / rows[i]["image"]))
            x, _ = to_tensor(img, mascaras[i])
            regiao = torch.from_numpy((mascaras[i] == c).astype(np.float32)).to(device)
            cam, pred = grad_cam(model, x[None].to(device), c, regiao)
            m = mascaras[i]
            inter = ((pred == c) & (m == c)).sum()
            uniao = (((pred == c) | (m == c)) & (m != 255)).sum()
            res[e, c, i] = (cam, 100 * inter / max(uniao, 1))
        del model
        torch.cuda.empty_cache()

    fig, axes = plt.subplots(len(casos), 1 + len(exps), figsize=(16, 2.35 * len(casos)))
    for linha, (c, i) in zip(axes, casos):
        img = cv2.cvtColor(cv2.imread(str(PROC / rows[i]["image"])), cv2.COLOR_BGR2RGB)
        regiao = mascaras[i] == c
        linha[0].imshow(img)
        linha[0].contour(regiao, levels=[0.5], colors="white", linewidths=1.0)
        linha[0].set_title(f"{CATEGORIES[c]}: zona verdadeira (contorno)", fontsize=9)
        for ax, e in zip(linha[1:], exps):
            cam, iou = res[e, c, i]
            ax.imshow(img)
            ax.imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
            ax.contour(regiao, levels=[0.5], colors="white", linewidths=0.8)
            ax.set_title(f"{e} · {NOMES[e]} — IoU {CATEGORIES[c]} nesta imagem: {iou:.0f}%", fontsize=9)
        for ax in linha:
            ax.axis("off")
    fig.suptitle("Grad-CAM: zonas que cada modelo usa como evidência para a classe (vermelho = mais)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(fase3.FIG / "fase4_gradcam.png")
    plt.close(fig)
    return list(top)


# --- 4. Exemplos -----------------------------------------------------------------------------------

def titulo(im, texto):
    (w, h), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(im, (0, 0), (w + 12, h + 12), (0, 0, 0), -1)         # fundo escuro: legível em qualquer imagem
    cv2.putText(im, texto, (6, h + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def fig_exemplos(device, n=4):
    """n imagens do teste sorteadas com a seed: imagem, verdade e previsão de cada modelo."""
    rows = random.Random(CFG["seed"]).sample(read_split(TESTE), n)
    tam = (380, 190)
    prev = {}
    for e in ORDEM:
        model = carrega_modelo(e, device)
        for k, r in enumerate(rows):
            x, _ = to_tensor(cv2.imread(str(PROC / r["image"])), cv2.imread(str(PROC / r["mask"]), 0))
            p = predict(model, x[None].to(device))[0].cpu().numpy().astype(np.uint8)
            prev[e, k] = cv2.resize(colorize(p), tam, interpolation=cv2.INTER_NEAREST)
        del model
    filas = []
    for k, r in enumerate(rows):
        img = cv2.resize(cv2.imread(str(PROC / r["image"])), tam)
        gt = cv2.resize(colorize(cv2.imread(str(PROC / r["mask"]), 0)), tam, interpolation=cv2.INTER_NEAREST)
        cel = [titulo(img, "imagem"), titulo(gt, "verdade")]          # colorize já devolve BGR
        cel += [titulo(prev[e, k].copy(), f"{e} {NOMES[e]}") for e in ORDEM]
        filas.append(np.hstack(cel))
    grelha = np.vstack(filas)
    grelha = np.vstack([grelha, legend(grelha.shape[1], per_row=13)])
    cv2.imwrite(str(fase3.FIG / "fase4_exemplos.jpg"), grelha, [cv2.IMWRITE_JPEG_QUALITY, 90])


def fig_metodos(n=2):
    """O que cada método faz a uma imagem do GTA5 (valores de configs/final.yaml). Mesma ordem do
    treino do G4: primeiro os filtros, depois o FDA. Aqui os filtros são aplicados sempre (p=1),
    para se verem; no treino só são aplicados a uma fração p das imagens. No treino o FDA é feito em
    recortes 512x512 (na GPU); aqui na imagem inteira, com a versão numpy (dão o mesmo, ver test_fda.py)."""
    rng = random.Random(CFG["seed"])
    gta = rng.sample(read_split("gta5_train_full"), n)
    refs = rng.sample(read_split("cityscapes_train_tr"), n)  # referências de estilo (nunca do teste)
    beta, forca = FINAL["fda_beta"], FINAL["photo_strength"]
    filtro = A.Compose([photo_transform(1.0, forca)], seed=CFG["seed"])
    tam = (400, 225)
    filas = []
    for g, r in zip(gta, refs):
        img = cv2.imread(str(PROC / g["image"]))
        ref = cv2.imread(str(PROC / r["image"]))
        filt = filtro(image=img)["image"]
        cel = [(img, "GTA5 original (G1)"), (filt, f"+ filtros {forca} (G2)"),
               (ref, "referencia Cityscapes"), (fda(img, ref, beta), f"+ FDA beta={beta} (G3)"),
               (fda(filt, ref, beta), "+ filtros + FDA (G4)")]
        filas.append(np.hstack([titulo(cv2.resize(im, tam), t) for im, t in cel]))
    cv2.imwrite(str(fase3.FIG / "fase4_metodos.jpg"), np.vstack(filas), [cv2.IMWRITE_JPEG_QUALITY, 92])


def main():
    fase3.OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t = classes()
    fig_classes(t)
    fig_confusao()
    print(t.to_string())
    comp = fase4_bootstrap(device)
    fig_bootstrap(comp)
    pd.set_option("display.width", 200)
    print(comp.drop(columns="pergunta").to_string(index=False))
    print("Grad-CAM para:", fig_gradcam(t, device))
    fig_exemplos(device)
    fig_metodos()
    print(f"tabelas em {fase3.OUT.relative_to(ROOT)}, figuras em {fase3.FIG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
