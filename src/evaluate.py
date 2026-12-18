"""Fase 2: avalia os modelos treinados nos conjuntos de teste.

Uso:  python src/evaluate.py              (todas as experiências com checkpoint)
      python src/evaluate.py R S3         (só algumas)
      python src/evaluate.py G1 --sets cityscapes_valsplit cityscapes_val   (escolher os conjuntos)

Conjuntos por omissão: cityscapes_val e acdc_val; nas experiências da Fase 4 só cityscapes_val
(o ACDC é opcional: --sets ... acdc_val). O encoder de cada modelo é lido de checkpoints/<nome>.json.

Teste:  cityscapes_val (bom tempo) e acdc_val (mau tempo: no geral e por condição fog/night/rain/snow).
Métricas por classe (a partir da matriz de confusão, somada em todas as imagens do conjunto):
  IoU = TP / (TP + FP + FN)        F1 = 2 TP / (2 TP + FP + FN)
  mIoU / mF1 = média das 12 classes (classes ausentes do conjunto e nunca previstas não entram na média)
Saídas:
  results/metrics.csv               uma linha por (experiência, conjunto, condição)
  results/confusion/<exp>_<conj>_<cond>.npy   matrizes de confusão (para a análise de erros da Fase 3)
"""
import argparse
import json
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import CFG, IGNORE, ROOT, SegDataset
from prepare_data import CATEGORIES
from train import EXPERIMENTS, build_model

N = len(CATEGORIES)
TEST_SETS = ["cityscapes_val", "acdc_val"]


@torch.no_grad()
def predict(model, x):
    """Previsão para uma imagem inteira. O SegFormer precisa de dimensões múltiplas de 32:
    acrescenta-se uma margem (padding) e depois corta-se a previsão para o tamanho original."""
    h, w = x.shape[-2:]
    ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
    x = F.pad(x, (0, pw, 0, ph))
    with torch.autocast(device_type="cuda", enabled=x.is_cuda):
        logits = model(x)
    return logits[..., :h, :w].argmax(1)


def confusion(pred, gt):
    """Matriz de confusão N x N (linhas = verdade, colunas = previsão), sem os pixéis ignore."""
    valid = gt != IGNORE
    idx = gt[valid] * N + pred[valid]
    return torch.bincount(idx, minlength=N * N).reshape(N, N)


def metrics(cm):
    """IoU e F1 por classe a partir da matriz de confusão."""
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = tp / (tp + fp + fn)                            # NaN se a classe nunca aparece nem é prevista
        f1 = 2 * tp / (2 * tp + fp + fn)
    return iou, f1


def info(exp):
    """Hiperparâmetros gravados por train.py (checkpoints/<nome>.json), se existirem."""
    path = ROOT / "checkpoints" / f"{exp}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def default_sets(exp):
    """Fase 4 (sintético -> real): só o Cityscapes; experiências antigas: Cityscapes e ACDC."""
    base = info(exp).get("exp", exp)                         # ex.: um treino de afinação do G1 -> G1
    return ["cityscapes_val"] if EXPERIMENTS.get(base, {}).get("fase4") else TEST_SETS


def evaluate(exp, device, sets=None, save_confusion=True):
    """Avalia o checkpoint <exp>.pt nos conjuntos pedidos; devolve uma linha por (conjunto, condição)."""
    model = build_model(info(exp).get("encoder")).to(device)
    model.load_state_dict(torch.load(ROOT / "checkpoints" / f"{exp}.pt", map_location=device))
    model.eval()

    rows = []
    out_dir = ROOT / "results" / "confusion"
    out_dir.mkdir(parents=True, exist_ok=True)
    for test in sets or default_sets(exp):
        cms, counts = defaultdict(lambda: torch.zeros(N, N, dtype=torch.long, device=device)), defaultdict(int)
        loader = DataLoader(SegDataset([test]), batch_size=1, num_workers=2)
        for x, y, cond in tqdm(loader, desc=f"{exp} / {test}", leave=False):
            cm = confusion(predict(model, x.to(device)), y.to(device))
            for c in ("all", cond[0]):                       # soma no total e na condição da imagem
                cms[c] += cm
                counts[c] += 1
        for cond, cm in cms.items():
            if test.startswith("cityscapes") and cond != "all":   # no Cityscapes só há "clear" (= all)
                continue
            cm = cm.cpu().numpy()
            if save_confusion:
                np.save(out_dir / f"{exp}_{test}_{cond}.npy", cm)
            iou, f1 = metrics(cm)
            rows.append({"exp": exp, "test_set": test, "condition": cond, "images": counts[cond],
                         "mIoU": round(100 * np.nanmean(iou), 2), "mF1": round(100 * np.nanmean(f1), 2),
                         **{f"IoU {c}": round(100 * v, 2) for c, v in zip(CATEGORIES, iou)}})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exps", nargs="*", help="por omissão: todas as experiências com checkpoint")
    ap.add_argument("--sets", nargs="+", default=None, help="conjuntos de teste (por omissão: ver acima)")
    args = ap.parse_args()
    exps = args.exps or [e for e in EXPERIMENTS if (ROOT / "checkpoints" / f"{e}.pt").exists()]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = ROOT / "results" / "metrics.csv"
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    new = pd.DataFrame([r for e in exps for r in evaluate(e, device, args.sets)])
    if len(old):                                             # substitui as linhas reavaliadas (mesma exp e conjunto)
        old = old[~(old["exp"].isin(exps) & old["test_set"].isin(new["test_set"].unique()))]
    df = pd.concat([old, new]).sort_values(["exp", "test_set", "condition"])
    df.to_csv(out, index=False)

    # resumo no terminal: mIoU por experiência x conjunto/condição
    df["teste"] = df["test_set"].str.replace("_val", "") + "/" + df["condition"]
    print(df.pivot(index="exp", columns="teste", values="mIoU").to_string())
    print(f"resultados em {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
