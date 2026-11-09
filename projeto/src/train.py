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

Saídas:
  checkpoints/<nome>.pt        pesos finais do modelo (+ <nome>_last.pt para retomar se for interrompido)
  results/logs/<nome>.csv      loss e learning rate ao longo do treino
"""
import argparse
import csv
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader

from dataset import CFG, IGNORE, ROOT, SegDataset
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
}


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


def build_model():
    m = CFG["model"]
    Model = {"segformer": smp.Segformer, "deeplabv3plus": smp.DeepLabV3Plus}[m["arch"]]
    return Model(m["encoder"], encoder_weights=m["encoder_weights"], classes=CFG["data"]["num_classes"])


def class_weights(splits):
    """Pesos da loss por classe, a partir da frequência de cada classe nos DADOS DE TREINO da
    experiência (results/dataset_stats.csv, Fase 1). Assim as experiências só sintéticas não
    usam nenhuma informação dos labels reais. Fórmula do ENet (igual em todas as experiências):
    w = 1 / ln(1.02 + p), com p a fração de pixéis da classe -> classes raras pesam mais,
    sem pesos absurdos."""
    stats = pd.read_csv(ROOT / "results" / "dataset_stats.csv").set_index("split").loc[splits]
    # média das frações de cada split, pesada pelo nº de imagens (as imagens têm tamanhos parecidos)
    p = (stats[CATEGORIES].mul(stats["images"], axis=0).sum() / stats["images"].sum()).to_numpy(dtype=float)
    p = p / p.sum()                                          # fração entre os pixéis não-ignore
    w = 1 / np.log(1.02 + p)
    return torch.tensor(w / w.mean(), dtype=torch.float32)  # normalizados para média 1


def lr_factor(it, total, warmup):
    """Learning rate: sobe linearmente durante o warmup, depois desce linearmente até 0 (poly 1.0)."""
    if it < warmup:
        return (it + 1) / warmup
    return 1 - (it - warmup) / (total - warmup)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=EXPERIMENTS)
    ap.add_argument("--iters", type=int, default=CFG["train"]["iterations"])
    ap.add_argument("--name", default=None, help="nome dos ficheiros de saída (por omissão = exp)")
    args = ap.parse_args()
    name = args.name or args.exp
    tc = CFG["train"]

    set_seed(CFG["seed"])
    torch.backends.cudnn.benchmark = True                    # escolhe os algoritmos mais rápidos para a GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # dados
    ds = SegDataset(train=True, **EXPERIMENTS[args.exp])
    g = torch.Generator().manual_seed(CFG["seed"])
    loader = DataLoader(ds, batch_size=tc["batch_size"], shuffle=True, drop_last=True,
                        num_workers=tc["num_workers"], pin_memory=True, persistent_workers=True,
                        worker_init_fn=worker_init, generator=g)
    print(f"{name}: {len(ds)} imagens de treino ({', '.join(EXPERIMENTS[args.exp]['splits'])}), "
          f"{args.iters} iterações de batch {tc['batch_size']}")

    # modelo, loss, otimizador
    model = build_model().to(device)
    weights = class_weights(EXPERIMENTS[args.exp]["splits"]).to(device) if tc["class_weights"] else None
    criterion = torch.nn.CrossEntropyLoss(weight=weights, ignore_index=IGNORE)
    encoder = list(model.encoder.parameters())
    enc_ids = {id(p) for p in encoder}
    rest = [p for p in model.parameters() if id(p) not in enc_ids]
    opt = torch.optim.AdamW([{"params": encoder, "lr": tc["lr"]},
                             {"params": rest, "lr": tc["lr"] * tc["lr_head_mult"]}],
                            weight_decay=tc["weight_decay"])
    base_lrs = [grp["lr"] for grp in opt.param_groups]
    use_amp = tc["amp"] and device == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    # retomar um treino interrompido, se existir checkpoint intermédio
    ckpt_dir = ROOT / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    last = ckpt_dir / f"{name}_last.pt"
    start = 0
    if last.exists():
        ck = torch.load(last, map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        start = ck["iter"]
        print(f"a retomar a partir da iteração {start}")

    log_dir = ROOT / "results" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_f = open(log_dir / f"{name}.csv", "a" if start else "w", newline="")
    log = csv.writer(log_f)
    if not start:
        log.writerow(["iter", "loss", "lr_encoder", "seconds"])

    # ciclo de treino
    model.train()
    batches = iter(loader)
    t0, running = time.time(), 0.0
    for it in range(start, args.iters):
        try:
            x, y, _ = next(batches)
        except StopIteration:                                # fim de uma passagem pelos dados: recomeça
            batches = iter(loader)
            x, y, _ = next(batches)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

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
    print(f"treino concluído em {(time.time() - t0) / 60:.1f} min -> checkpoints/{name}.pt")


if __name__ == "__main__":
    main()
