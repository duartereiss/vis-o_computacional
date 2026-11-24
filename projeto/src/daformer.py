"""Trabalho extra da Fase 4: D1 = DAFormer simplificado (Hoyer et al., CVPR 2022).

Uso:  python src/daformer.py                  treina D1 (40 000 iterações) e avalia no cityscapes_val
      python src/daformer.py --iters 200 --name teste_daformer   (teste curto, sem avaliação)

Pergunta: um método de adaptação de domínio "a sério" (self-training) recupera quanto da diferença
G1 -> R2? Como no G1–G4, NÃO se usa nenhum label real: das imagens reais (cityscapes_train_tr) só se
usam os píxeis. A diferença é que o FDA só usa o "estilo" delas, e aqui o modelo aprende com elas.

Ideia (em cada iteração):
1. Professor/aluno: o "aluno" é o modelo que treina; o "professor" é uma média móvel (EMA) dos pesos
   do aluno: professor = 0.999 * professor + 0.001 * aluno. Muda devagar, por isso as previsões dele
   são mais estáveis do que as do aluno (é um ensemble do aluno ao longo do tempo).
2. Imagens GTA5 (com labels): loss normal (cross-entropy) no aluno.
3. Imagens reais (sem labels): o professor prevê -> pseudo-labels (a classe mais provável de cada
   pixel). Cada imagem pesa q = fração dos pixéis em que o professor tem confiança > 0.968: no
   início o professor é mau e quase não conta; à medida que melhora, conta mais.
4. ClassMix (DACS): cola na imagem real os pixéis de metade das classes presentes na imagem GTA5
   (com os labels verdadeiros nessa zona e os pseudo-labels no resto). O aluno aprende com esta
   mistura: vê objetos sintéticos em contexto real, o que obriga o modelo a juntar os dois domínios.
5. Rare Class Sampling: as imagens do GTA5 com classes raras (ex.: duas rodas) são sorteadas mais
   vezes: P(classe c) proporcional a exp((1 - f_c) / T), f_c = fração de pixéis da classe, T = 0.01.

Simplificações em relação ao artigo (para caber no tempo e no código do projeto): SegFormer-B0 (o
artigo usa o B5) com o descodificador do resto do projeto; sem "feature distance" ao ImageNet; sem
augmentations de cor nas imagens misturadas. Hiperparâmetros do artigo, sem afinação; lr e
iterações iguais às do G1 (configs/final.yaml). Como no artigo, a loss não usa pesos por classe
(o Rare Class Sampling faz esse papel).

Saídas: checkpoints/<nome>.pt e .json, results/logs/<nome>.csv e, no treino completo, a linha de
D1 em results/metrics.csv (via evaluate.py).
"""
import argparse
import copy
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from dataset import CFG, IGNORE, PROC, ROOT, SegDataset, normalize_gpu, read_split
from prepare_data import CATEGORIES
from train import build_model, lr_factor, set_seed, worker_init

SRC = Path(__file__).resolve().parent
FONTE, ALVO = "gta5_train_full", "cityscapes_train_tr"
N = len(CATEGORIES)
EMA = 0.999                 # professor = EMA * professor + (1 - EMA) * aluno
CONFIANCA = 0.968           # limiar de confiança dos pseudo-labels (DACS/DAFormer)
RCS_T = 0.01                # temperatura do Rare Class Sampling (menor = mais peso às classes raras)
RCS_MIN_PIXEIS = 1500       # uma classe só "está" numa imagem se tiver pelo menos estes pixéis


# --- Rare Class Sampling ---------------------------------------------------------------------------

def classes_por_imagem(split):
    """Matriz (imagens x classes) com True se a classe ocupa >= RCS_MIN_PIXEIS na imagem.
    Calculada uma vez (lê todas as máscaras, ~2 min) e guardada em data/processed/."""
    cache = PROC / f"rcs_{split}.npy"
    if cache.exists():
        return np.load(cache)
    rows = read_split(split)
    pres = np.zeros((len(rows), N), dtype=bool)
    for i, r in enumerate(tqdm(rows, desc=f"classes em {split}")):
        cont = np.bincount(cv2.imread(str(PROC / r["mask"]), cv2.IMREAD_GRAYSCALE).ravel(), minlength=256)[:N]
        pres[i] = cont >= RCS_MIN_PIXEIS
    np.save(cache, pres)
    return pres


def pesos_rcs(split):
    """Peso de amostragem de cada imagem. O DAFormer sorteia primeiro uma classe c com
    P(c) ~ exp((1 - f_c) / T) e depois uma imagem que a contenha; a probabilidade final de cada
    imagem é a soma, nas classes que ela tem, de P(c) / (nº de imagens com a classe c)."""
    stats = pd.read_csv(ROOT / "results" / "dataset_stats.csv").set_index("split")
    f = stats.loc[split, CATEGORIES].to_numpy(dtype=float)
    f = f / f.sum()
    p = np.exp((1 - f) / RCS_T)
    p = p / p.sum()
    pres = classes_por_imagem(split)
    n_c = np.maximum(pres.sum(0), 1)
    return (pres * (p / n_c)).sum(1), p


# --- Uma iteração ----------------------------------------------------------------------------------

def classmix(xs, ys, xt, pl, q, margem):
    """Mistura cada imagem real com a GTA5 do mesmo índice: os pixéis de metade das classes da
    imagem GTA5 (sorteadas) passam para cima da imagem real.
    Devolve imagem misturada, labels (verdadeiros na zona colada, pseudo-labels no resto) e o peso
    de cada pixel (1 na zona colada, q da imagem real no resto, 0 na margem preta da imagem real)."""
    q = q[:, None, None] * ~margem                           # peso dos pseudo-labels, pixel a pixel
    m = torch.zeros_like(ys, dtype=torch.bool)
    for i in range(len(ys)):
        cls = ys[i].unique()
        cls = cls[cls != IGNORE]
        escolhidas = cls[torch.randperm(len(cls), device=cls.device)[:(len(cls) + 1) // 2]]
        m[i] = torch.isin(ys[i], escolhidas)
    xm = torch.where(m[:, None], xs, xt)
    ym = torch.where(m, ys, pl)
    wm = torch.where(m, torch.ones_like(q), q)
    return xm, ym, wm


@torch.no_grad()
def atualiza_professor(professor, aluno, it):
    """EMA dos pesos. No início (it pequeno) alfa é menor, para o professor apanhar o aluno depressa."""
    alfa = min(1 - 1 / (it + 1), EMA)
    for pp, pa in zip(professor.parameters(), aluno.parameters()):
        pp.mul_(alfa).add_(pa.detach(), alpha=1 - alfa)
    for bp, ba in zip(professor.buffers(), aluno.buffers()):   # ex.: estatísticas da BatchNorm
        bp.copy_(ba)


# --- Treino ----------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=40000)
    ap.add_argument("--name", default="D1")
    args = ap.parse_args()
    name, tc = args.name, CFG["train"]
    final = yaml.safe_load((ROOT / "configs" / "final.yaml").read_text(encoding="utf-8"))
    lr = final["lr"]

    set_seed(CFG["seed"])
    torch.backends.cudnn.benchmark = True
    device = "cuda"
    ckpt_dir, log_dir = ROOT / "checkpoints", ROOT / "results" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    info = {"exp": "D1", "name": name, "iters": args.iters, "batch_size": tc["batch_size"], "lr": lr,
            "lr_head_mult": tc["lr_head_mult"], "fonte": FONTE, "alvo_sem_labels": ALVO, "ema": EMA,
            "confianca": CONFIANCA, "rcs_t": RCS_T, "encoder": final["encoder"], "seed": CFG["seed"]}
    (ckpt_dir / f"{name}.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    # dados: GTA5 com Rare Class Sampling; imagens reais com as mesmas augmentations geométricas
    w, p = pesos_rcs(FONTE)
    print("Rare Class Sampling, P(classe): " + ", ".join(f"{c} {v:.2f}" for c, v in zip(CATEGORIES, p)))
    g = torch.Generator().manual_seed(CFG["seed"])
    comum = dict(batch_size=tc["batch_size"], drop_last=True, num_workers=tc["num_workers"] // 2,   # 2 leitores x 4 (16 esgota a memória virtual no Windows)
                 pin_memory=True, persistent_workers=True, worker_init_fn=worker_init, generator=g)
    fonte = DataLoader(SegDataset([FONTE], train=True, raw=True),
                       sampler=WeightedRandomSampler(w, len(w), replacement=True, generator=g), **comum)
    alvo = DataLoader(SegDataset([ALVO], train=True, raw=True), shuffle=True, **comum)

    aluno = build_model(final["encoder"]).to(device)
    professor = copy.deepcopy(aluno).eval()
    for q_ in professor.parameters():
        q_.requires_grad_(False)
    ce = torch.nn.CrossEntropyLoss(ignore_index=IGNORE)
    ce_px = torch.nn.CrossEntropyLoss(ignore_index=IGNORE, reduction="none")
    enc = list(aluno.encoder.parameters())
    ids = {id(p_) for p_ in enc}
    opt = torch.optim.AdamW([{"params": enc, "lr": lr},
                             {"params": [p_ for p_ in aluno.parameters() if id(p_) not in ids],
                              "lr": lr * tc["lr_head_mult"]}], weight_decay=tc["weight_decay"])
    base_lrs = [grp["lr"] for grp in opt.param_groups]
    scaler = torch.amp.GradScaler()

    last = ckpt_dir / f"{name}_last.pt"
    start = 0
    if last.exists():                                        # retomar um treino interrompido
        ck = torch.load(last, map_location=device)
        aluno.load_state_dict(ck["aluno"]); professor.load_state_dict(ck["professor"])
        opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        start = ck["iter"]
        print(f"a retomar a partir da iteração {start}")
        old = pd.read_csv(log_dir / f"{name}.csv")
        old[old["iter"] <= start].to_csv(log_dir / f"{name}.csv", index=False)
    log_f = open(log_dir / f"{name}.csv", "a" if start else "w", newline="")
    log = csv.writer(log_f)
    if not start:
        log.writerow(["iter", "loss_gta5", "loss_mistura", "q_medio", "lr_encoder", "seconds"])
    print(f"{name}: {len(w)} imagens GTA5 (com labels) + {len(alvo.dataset)} imagens reais (SEM labels), "
          f"{args.iters} iterações de batch {tc['batch_size']} + {tc['batch_size']}")

    aluno.train()
    it_f, it_a = iter(fonte), iter(alvo)
    t0, soma, t_rate = time.time(), np.zeros(3), None
    for it in range(start, args.iters):
        try:
            bf = next(it_f)
        except StopIteration:
            it_f = iter(fonte); bf = next(it_f)
        try:
            ba = next(it_a)
        except StopIteration:
            it_a = iter(alvo); ba = next(it_a)
        xs, ys = normalize_gpu(bf[0].to(device)), bf[1].to(device)
        xt = normalize_gpu(ba[0].to(device))                 # ba[1] (o label real) NUNCA é usado
        # margem preta acrescentada no recorte (pixéis exatamente 0): sem pseudo-labels aí
        margem = (ba[0] == 0).all(dim=1).to(device)

        f = lr_factor(it, args.iters, tc["warmup"])
        for grp, lr0 in zip(opt.param_groups, base_lrs):
            grp["lr"] = lr0 * f
        atualiza_professor(professor, aluno, it)
        opt.zero_grad(set_to_none=True)

        # 1. GTA5 com labels verdadeiros
        with torch.autocast(device_type="cuda"):
            loss_s = ce(aluno(xs), ys)
        scaler.scale(loss_s).backward()                      # backward já: liberta memória antes do passo 2

        # 2. pseudo-labels do professor nas imagens reais
        with torch.no_grad(), torch.autocast(device_type="cuda"):
            prob = torch.softmax(professor(xt).float(), dim=1)
        conf, pl = prob.max(dim=1)
        q = (conf > CONFIANCA).float().mean(dim=(1, 2))      # peso de cada imagem real

        # 3. ClassMix e loss na mistura (pesada pixel a pixel)
        xm, ym, wm = classmix(xs, ys, xt, pl, q, margem)
        with torch.autocast(device_type="cuda"):
            loss_t = (ce_px(aluno(xm), ym) * wm).mean()
        scaler.scale(loss_t).backward()
        scaler.step(opt)
        scaler.update()

        soma += [loss_s.item(), loss_t.item(), q.mean().item()]
        if it + 1 - start == tc["log_every"]:
            t_rate = (time.time(), it + 1)
        if (it + 1) % tc["log_every"] == 0:
            m = soma / tc["log_every"]
            el = time.time() - t0
            log.writerow([it + 1, round(m[0], 4), round(m[1], 4), round(m[2], 3), opt.param_groups[0]["lr"],
                          round(el, 1)])
            log_f.flush()
            eta = el / (it + 1 - start) * (args.iters - it - 1)
            print(f"it {it + 1}/{args.iters}  loss GTA5 {m[0]:.4f}  loss mistura {m[1]:.4f}  "
                  f"q {m[2]:.2f}  {el / 60:.1f} min  (faltam ~{eta / 60:.0f} min)")
            soma[:] = 0
            if math.isnan(m[0]) or math.isnan(m[1]):
                raise RuntimeError("loss = NaN: treino divergiu")
        if (it + 1) % tc["save_every"] == 0:
            torch.save({"aluno": aluno.state_dict(), "professor": professor.state_dict(), "opt": opt.state_dict(),
                        "scaler": scaler.state_dict(), "iter": it + 1}, last)

    # o modelo final é o PROFESSOR (como no DAFormer): mais estável do que o aluno
    torch.save(professor.state_dict(), ckpt_dir / f"{name}.pt")
    last.unlink(missing_ok=True)
    log_f.close()
    if t_rate and args.iters > t_rate[1]:
        info["s_por_iteracao"] = round((time.time() - t_rate[0]) / (args.iters - t_rate[1]), 3)
    info["gpu_mem_max_GB"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
    (ckpt_dir / f"{name}.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"treino concluído em {(time.time() - t0) / 60:.1f} min -> checkpoints/{name}.pt "
          f"({info.get('s_por_iteracao', '?')} s/iteração, {info['gpu_mem_max_GB']} GB de GPU)")

    if name == "D1":                                         # avaliação no teste (como G1–G4)
        subprocess.run([sys.executable, str(SRC / "evaluate.py"), name, "--sets", "cityscapes_val"], check=True)


if __name__ == "__main__":
    main()
