"""Fase 2: treina uma experiência (mesmo modelo e hiperparâmetros em todas; só mudam os dados).

Uso:  python src/train.py --exp S1
      python src/train.py --exp R --iters 200 --name teste_velocidade   (treino curto de teste)

  Referência (dados reais):
  R   Cityscapes                          quanto se consegue com dados reais
  Só sintético (o GTA é viável como SUBSTITUTO dos dados reais?):
  S1  GTA5                                GTA, bom tempo
  S2  VIPER bom tempo (day/sunset)        outra fonte do GTA, bom tempo
  S3  VIPER mau tempo (rain/snow/night)   S2 vs S3: mesmo jogo, só muda o tempo
  S4  GTA5 com FDA                        GTA5 com o "estilo" do Cityscapes (sem labels reais)
  Real + sintético (o GTA é útil como COMPLEMENTO dos dados reais?):
  M1  Cityscapes + GTA5
  M2  Cityscapes + VIPER mau tempo
  M3  Cityscapes + mau tempo artificial   chuva/neve/escuridão do albumentations
  M4  Cityscapes + GTA5 com FDA
Pré-treino no GTA5 + fine-tuning (quantas imagens reais anotadas o GTA poupa?):
  F100  modelo S1 (ImageNet -> GTA5) afinado no Cityscapes completo   comparar com R e M1
  R10 / R25   ImageNet -> 10% / 25% do Cityscapes                 (sem GTA)
  F10 / F25   modelo S1 -> as MESMAS 10% / 25% imagens do Cityscapes (com GTA)
  R40k  como R, mas com 40000 iterações: controlo para F100 (que treinou 20000 no GTA + 20000 no Cityscapes)
Fase 4, sintético -> real (40000 iterações; normalização e FDA na GPU; usam configs/final.yaml se existir):
  R2  cityscapes_train_tr (sem as cidades da validação)   teto: dados reais
  G1  GTA5 completo                                       só sintético
  G2  GTA5 completo + filtros fotométricos
  G3  GTA5 completo + FDA (GPU)
  G4  GTA5 completo + FDA (GPU) + filtros

Opções para a afinação (sobrepõem-se ao base.yaml e ao final.yaml):
  --lr 1.2e-4  --fda-beta 0.05  --photo-p 0.8  --photo-strength forte  --encoder mit_b1
  (--fda-beta só afeta o FDA na GPU da Fase 4; S4/M4 usam sempre o fda.beta do base.yaml)

Saídas:
  checkpoints/<nome>.pt        pesos finais do modelo (+ <nome>_last.pt para retomar se for interrompido)
  checkpoints/<nome>.json      hiperparâmetros usados (e memória da GPU / tempo por iteração no fim)
  results/logs/<nome>.csv      loss e learning rate ao longo do treino
"""
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import yaml
from torch.utils.data import DataLoader

from dataset import CFG, IGNORE, PROC, ROOT, SegDataset, fda_torch, normalize_gpu, read_split
from prepare_data import CATEGORIES

EXPERIMENTS = {
    "R": dict(splits=["cityscapes_train"]),
    "S1": dict(splits=["gta5_train"]),
    "S2": dict(splits=["viper_clear_train"]),
    "S3": dict(splits=["viper_adverse_train"]),
    "S4": dict(splits=["gta5_train"], fda_on="gta5_train"),
    "M1": dict(splits=["cityscapes_train", "gta5_train"]),
    "M2": dict(splits=["cityscapes_train", "viper_adverse_train"]),
    "M3": dict(splits=["cityscapes_train"], weather=True),
    "M4": dict(splits=["cityscapes_train", "gta5_train"], fda_on="gta5_train"),
    # init = começa dos pesos de outra experiência (fine-tuning) em vez de só do ImageNet
    "F100": dict(splits=["cityscapes_train"], init="S1"),
    "R10": dict(splits=["cityscapes_train_10"]),
    "F10": dict(splits=["cityscapes_train_10"], init="S1"),
    "R25": dict(splits=["cityscapes_train_25"]),
    "F25": dict(splits=["cityscapes_train_25"], init="S1"),
    "R40k": dict(splits=["cityscapes_train"], iters=40000),
    # Fase 4: sintético -> real (fase4=True: pipeline na GPU, configs/final.yaml, teste só no Cityscapes)
    "R2": dict(splits=["cityscapes_train_tr"], iters=40000, fase4=True),
    "G1": dict(splits=["gta5_train_full"], iters=40000, fase4=True),
    "G2": dict(splits=["gta5_train_full"], iters=40000, fase4=True, photo=True),
    "G3": dict(splits=["gta5_train_full"], iters=40000, fase4=True, fda_gpu="gta5_train_full"),
    "G4": dict(splits=["gta5_train_full"], iters=40000, fase4=True, fda_gpu="gta5_train_full", photo=True),
}
DATA_KEYS = ("splits", "weather", "fda_on")                 # as opções que vão para o SegDataset (antigas)
FINAL = ROOT / "configs" / "final.yaml"                     # valores escolhidos na afinação (tuning.py)


def hyperparams(exp, args):
    """Hiperparâmetros afináveis: base.yaml -> configs/final.yaml (só Fase 4) -> linha de comando."""
    hp = {"lr": CFG["train"]["lr"], "fda_beta": CFG["fda"]["beta"], "photo_p": CFG["photo_aug"]["p"],
          "photo_strength": CFG["photo_aug"]["strength"], "encoder": CFG["model"]["encoder"]}
    if exp.get("fase4") and FINAL.exists():
        hp.update(yaml.safe_load(FINAL.read_text()))
    for k in hp:
        if getattr(args, k) is not None:
            hp[k] = getattr(args, k)
    return hp


def set_seed(seed):
    """Fixa as seeds (Python, NumPy, PyTorch) para o treino ser reprodutível.
    Nota: algumas operações na GPU não são 100% determinísticas, por isso podem existir
    pequenas diferenças (décimas de mIoU) entre execuções iguais."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def worker_init(worker_id):
    """Cada processo de leitura de dados recebe uma seed diferente, mas fixa."""
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def build_model(encoder=None):
    """encoder=None: o do base.yaml (mit_b0). A Fase 4 pode pedir outro (ex.: mit_b1)."""
    m = CFG["model"]
    Model = {"segformer": smp.Segformer, "deeplabv3plus": smp.DeepLabV3Plus}[m["arch"]]
    return Model(encoder or m["encoder"], encoder_weights=m["encoder_weights"], classes=CFG["data"]["num_classes"])


def class_weights(splits):
    """Pesos da loss por classe, a partir da frequência de cada classe nos DADOS DE TREINO da
    experiência (results/dataset_stats.csv, Fase 1). Assim as experiências só sintéticas não
    usam nenhuma informação dos labels reais. Fórmula do ENet (igual em todas as experiências):
    w = 1 / ln(1.02 + p), com p a fração de pixéis da classe -> classes raras pesam mais,
    sem pesos absurdos."""
    stats = pd.read_csv(ROOT / "results" / "dataset_stats.csv").set_index("split")
    fracs, images = [], []
    for s in splits:
        if s in stats.index:
            fracs.append(stats.loc[s, CATEGORIES].to_numpy(dtype=float))
            images.append(stats.loc[s, "images"])
        else:                                                # subconjuntos (ex.: cityscapes_train_10)
            fracs.append(split_fractions(s))
            images.append(len(read_split(s)))
    # média das frações de cada split, pesada pelo nº de imagens (as imagens têm tamanhos parecidos)
    p = np.average(fracs, axis=0, weights=images)
    p = p / p.sum()                                          # fração entre os pixéis não-ignore
    w = 1 / np.log(1.02 + p)
    return torch.tensor(w / w.mean(), dtype=torch.float32)  # normalizados para média 1


def split_fractions(split):
    """Fração de pixéis de cada classe num split que não está em dataset_stats.csv (os subconjuntos):
    conta os pixéis de cada classe em todas as máscaras do split."""
    counts = np.zeros(len(CATEGORIES))
    for r in read_split(split):
        mask = cv2.imread(str(PROC / r["mask"]), cv2.IMREAD_GRAYSCALE)
        counts += np.bincount(mask.ravel(), minlength=256)[:len(CATEGORIES)]
    return counts / counts.sum()


def lr_factor(it, total, warmup):
    """Learning rate: sobe linearmente durante o warmup, depois desce linearmente até 0 (poly 1.0)."""
    if it < warmup:
        return (it + 1) / warmup
    return 1 - (it - warmup) / (total - warmup)


def ckpt_path(name):
    path = ROOT / "checkpoints" / f"{name}.pt"
    if not path.exists():
        raise SystemExit(f"falta {path.relative_to(ROOT)}: treina primeiro a experiência {name}")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=EXPERIMENTS)
    ap.add_argument("--iters", type=int, default=None, help="por omissão: o da experiência ou do config")
    ap.add_argument("--name", default=None, help="nome dos ficheiros de saída (por omissão = exp)")
    ap.add_argument("--lr", type=float, default=None, help="lr do encoder (o descodificador usa 10x)")
    ap.add_argument("--fda-beta", dest="fda_beta", type=float, default=None)
    ap.add_argument("--photo-p", dest="photo_p", type=float, default=None)
    ap.add_argument("--photo-strength", dest="photo_strength", choices=["suave", "forte"], default=None)
    ap.add_argument("--encoder", choices=["mit_b0", "mit_b1"], default=None)
    args = ap.parse_args()
    name = args.name or args.exp
    tc = CFG["train"]
    exp = EXPERIMENTS[args.exp]
    args.iters = args.iters or exp.get("iters", tc["iterations"])
    hp = hyperparams(exp, args)
    fase4 = exp.get("fase4", False)

    set_seed(CFG["seed"])
    torch.backends.cudnn.benchmark = True                    # escolhe os algoritmos mais rápidos para a GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # hiperparâmetros usados, gravados ao lado do checkpoint (evaluate.py lê daqui o encoder)
    ckpt_dir = ROOT / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    info = {"exp": args.exp, "name": name, "iters": args.iters, "batch_size": tc["batch_size"],
            "lr_head_mult": tc["lr_head_mult"], "splits": exp["splits"], "seed": CFG["seed"],
            "final_yaml": fase4 and FINAL.exists(), **hp}
    (ckpt_dir / f"{name}.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    # dados
    if fase4:
        ds = SegDataset(exp["splits"], train=True, raw=True, fda_gpu=exp.get("fda_gpu"),
                        photo=(hp["photo_p"], hp["photo_strength"]) if exp.get("photo") else None)
    else:
        ds = SegDataset(train=True, **{k: v for k, v in exp.items() if k in DATA_KEYS})
    g = torch.Generator().manual_seed(CFG["seed"])
    loader = DataLoader(ds, batch_size=tc["batch_size"], shuffle=True, drop_last=True,
                        num_workers=tc["num_workers"], pin_memory=True, persistent_workers=True,
                        worker_init_fn=worker_init, generator=g)
    print(f"{name}: {len(ds)} imagens de treino ({', '.join(exp['splits'])}), "
          f"{args.iters} iterações de batch {tc['batch_size']}")
    if fase4:
        print("hiperparâmetros: " + ", ".join(f"{k}={v}" for k, v in hp.items()))

    # modelo, loss, otimizador
    model = build_model(hp["encoder"]).to(device)
    if "init" in exp:
        # fine-tuning: em vez de começar só do ImageNet, começa do modelo já treinado noutra
        # experiência (todos os pesos, incluindo o decoder); depois treina tudo como nas outras
        model.load_state_dict(torch.load(ckpt_path(exp["init"]), map_location=device))
        print(f"pesos iniciais: checkpoints/{exp['init']}.pt")
    weights = class_weights(exp["splits"]).to(device) if tc["class_weights"] else None
    criterion = torch.nn.CrossEntropyLoss(weight=weights, ignore_index=IGNORE)
    encoder = list(model.encoder.parameters())
    enc_ids = {id(p) for p in encoder}
    rest = [p for p in model.parameters() if id(p) not in enc_ids]
    opt = torch.optim.AdamW([{"params": encoder, "lr": hp["lr"]},
                             {"params": rest, "lr": hp["lr"] * tc["lr_head_mult"]}],
                            weight_decay=tc["weight_decay"])
    base_lrs = [grp["lr"] for grp in opt.param_groups]
    use_amp = tc["amp"] and device == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    # retomar um treino interrompido, se existir checkpoint intermédio
    last = ckpt_dir / f"{name}_last.pt"
    start = 0
    if last.exists():
        ck = torch.load(last, map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        start = ck["iter"]
        print(f"a retomar a partir da iteração {start}")

    log_dir = ROOT / "results" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    if start and (log_dir / f"{name}.csv").exists():
        # apaga do log as linhas posteriores ao checkpoint (essas iterações vão ser repetidas)
        old = pd.read_csv(log_dir / f"{name}.csv")
        old[old["iter"] <= start].to_csv(log_dir / f"{name}.csv", index=False)
    log_f = open(log_dir / f"{name}.csv", "a" if start else "w", newline="")
    log = csv.writer(log_f)
    if not start:
        log.writerow(["iter", "loss", "lr_encoder", "seconds"])

    # ciclo de treino
    model.train()
    batches = iter(loader)
    t0, running = time.time(), 0.0
    t_rate = None                                            # início da medição do tempo por iteração
    for it in range(start, args.iters):
        try:
            batch = next(batches)
        except StopIteration:                                # fim de uma passagem pelos dados: recomeça
            batches = iter(loader)
            batch = next(batches)
        x, y = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
        if fase4:
            # Fase 4: x chega em píxeis 0–255. O FDA tem de ser feito ANTES da normalização.
            x = x.float()
            if exp.get("fda_gpu"):
                ref, apply = batch[3].to(device, non_blocking=True), batch[4].to(device)
                if apply.any():                              # só as imagens do GTA5 recebem o estilo real
                    x[apply] = fda_torch(x[apply], ref[apply].float(), hp["fda_beta"])
            x = normalize_gpu(x)

        f = lr_factor(it, args.iters, tc["warmup"])
        for grp, lr in zip(opt.param_groups, base_lrs):
            grp["lr"] = lr * f

        with torch.autocast(device_type="cuda", enabled=use_amp):
            loss = criterion(model(x), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

        running += loss.item()
        if it + 1 - start == tc["log_every"]:                # o arranque (leitores, cudnn) não conta
            t_rate = (time.time(), it + 1)
        if (it + 1) % tc["log_every"] == 0:
            avg = running / tc["log_every"]
            elapsed = time.time() - t0
            log.writerow([it + 1, round(avg, 4), opt.param_groups[0]["lr"], round(elapsed, 1)])
            log_f.flush()
            eta = elapsed / (it + 1 - start) * (args.iters - it - 1)
            print(f"it {it + 1}/{args.iters}  loss {avg:.4f}  {elapsed / 60:.1f} min  (faltam ~{eta / 60:.0f} min)")
            running = 0.0
            if math.isnan(avg):
                raise RuntimeError("loss = NaN: treino divergiu")
        if (it + 1) % tc["save_every"] == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "scaler": scaler.state_dict(), "iter": it + 1}, last)

    torch.save(model.state_dict(), ckpt_dir / f"{name}.pt")
    last.unlink(missing_ok=True)
    log_f.close()

    # custo do treino: tempo por iteração (sem as primeiras log_every) e memória máxima da GPU
    if t_rate and args.iters > t_rate[1]:
        info["s_por_iteracao"] = round((time.time() - t_rate[0]) / (args.iters - t_rate[1]), 3)
    if device == "cuda":
        info["gpu_mem_max_GB"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
    (ckpt_dir / f"{name}.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"treino concluído em {(time.time() - t0) / 60:.1f} min -> checkpoints/{name}.pt "
          f"({info.get('s_por_iteracao', '?')} s/iteração, {info.get('gpu_mem_max_GB', '?')} GB de GPU)")


if __name__ == "__main__":
    main()
