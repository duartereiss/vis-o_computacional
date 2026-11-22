"""Fase 1: converte todos os datasets para o mesmo formato e cria os splits.

Uso:  python src/prepare_data.py              (todos os datasets disponíveis)
      python src/prepare_data.py cityscapes   (só alguns)

Para cada imagem:
  - redimensiona para altura 512 (largura proporcional) -> data/processed/<split>/images/*.jpg
  - converte o label para 12 classes (agrupando as classes raras do Cityscapes com as parecidas)
    -> data/processed/<split>/masks/*.png
        0 estrada        4 sinalização (poste, semáforo, sinal)    8 pessoa (peão, ciclista)
        1 passeio        5 vegetação                               9 carro
        2 edifício       6 terreno                                10 veículo pesado (camião, autocarro, comboio)
        3 muro/vedação   7 céu                                    11 duas rodas (mota, bicicleta)
        255 ignore
    "ignore" = pixéis fora das 19 classes de avaliação do Cityscapes (não etiquetado, capô do
    carro, bordas, classes ambíguas como "parking"). A mesma regra em todos os datasets.
Cria data/processed/splits/<split>.csv (imagem, máscara, condição) e results/dataset_stats.csv.

Splits:
  cityscapes_train     2975 imagens reais, bom tempo (R e experiências M)
  cityscapes_val        500 imagens (TESTE: os labels do test do Cityscapes são privados)
  acdc_val              406 imagens reais com mau tempo, coluna "condition" (TESTE)
  gta5_train           6400 imagens sintéticas (partes 01–03 do GTA5), sobretudo bom tempo
  gta5_train_full      TODAS as imagens válidas do GTA5 descarregadas, sem amostragem (Fase 4)
  cityscapes_valsplit  ~500 imagens do cityscapes_train, cidades inteiras: VALIDAÇÃO da Fase 4
  cityscapes_train_tr  o resto do cityscapes_train: treino da Fase 4
                       (estes dois só têm um CSV: usam as imagens já processadas do cityscapes_train)
  viper_clear_train    6400 imagens sintéticas do VIPER com bom tempo (day/sunset)
  viper_adverse_train  6400 imagens sintéticas do VIPER com mau tempo (rain/snow/night)
Os três conjuntos sintéticos têm o mesmo tamanho (comparação justa entre fontes).
"""
import csv
import random
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
CFG = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text())
HEIGHT = CFG["data"]["height"]
SEED = CFG["seed"]

IGNORE = 255

CATEGORIES = ["estrada", "passeio", "edifício", "muro/vedação", "sinalização", "vegetação",
              "terreno", "céu", "pessoa", "carro", "veículo pesado", "duas rodas"]

# --- Tabelas de conversão label -> classe (lookup table de 256 posições) --------------------


def make_lut(mapping):
    """Tabela de 256 posições: id original -> nova classe; ids não listados -> 255 (ignore)."""
    lut = np.full(256, IGNORE, dtype=np.uint8)
    for cat, ids in enumerate(mapping):
        lut[ids] = cat
    return lut


# Cityscapes labelIds (também usados no ACDC e no GTA5): as 19 classes de avaliação agrupadas
# em 12 (as raras juntam-se às parecidas, para os resultados por classe serem estáveis).
# Ver https://github.com/mcordts/cityscapesScripts/blob/master/cityscapesscripts/helpers/labels.py
CS_LUT = make_lut([
    [7],             # estrada: road
    [8],             # passeio: sidewalk
    [11],            # edifício: building
    [12, 13],        # muro/vedação: wall, fence
    [17, 19, 20],    # sinalização: pole, traffic light, traffic sign
    [21],            # vegetação: vegetation
    [22],            # terreno: terrain
    [23],            # céu: sky
    [24, 25],        # pessoa: person, rider
    [26],            # carro: car
    [27, 28, 31],    # veículo pesado: truck, bus, train
    [32, 33],        # duas rodas: motorcycle, bicycle
])

# VIPER: ids próprios (classes.csv do toolkit oficial, https://github.com/srrichter/viper).
# O VIPER não tem muro, poste nem ciclista (ficam incluídos nas classes agrupadas acima).
# Classes sem equivalente claro no Cityscapes ficam ignore: railtrack (5), infrastructure (10),
# billboard (12), mobilebarrier (15), firehydrant/chair/trash/trashcan (16-19), animal (21),
# trailer (28), plane (30), boat (31).
VIPER_LUT = make_lut([
    [3],             # estrada: road
    [4],             # passeio: sidewalk
    [9],             # edifício: building
    [11],            # muro/vedação: fence
    [13, 14],        # sinalização: trafficlight, trafficsign
    [7, 8],          # vegetação: tree, vegetation
    [6],             # terreno: terrain
    [2],             # céu: sky
    [20],            # pessoa: person
    [24, 25],        # carro: car, van (no Cityscapes as carrinhas são "car")
    [26, 27, 29],    # veículo pesado: bus, truck, train
    [22, 23],        # duas rodas: bicycle, motorcycle
])

VIPER_CLEAR = {"day", "sunset"}              # bom tempo
VIPER_ADVERSE = {"rain", "snow", "night"}    # mau tempo
SYNTH_N = 6400                               # tamanho de cada conjunto sintético (VIPER mau tempo tem 6413)


def sample(pairs, n=SYNTH_N):
    """Amostra aleatória (com seed fixa) de n pares, devolvida por ordem de nome."""
    random.Random(SEED).shuffle(pairs)
    return sorted(pairs[:n], key=lambda p: str(p[0]))


# --- Listar os pares (imagem, label, condição) de cada split --------------------------------

def list_cityscapes(split):
    pairs = []
    for img in sorted((RAW / "cityscapes" / "leftImg8bit" / split).glob("*/*_leftImg8bit.png")):
        lbl = Path(str(img).replace("leftImg8bit", "gtFine", 1).replace("_leftImg8bit.png", "_gtFine_labelIds.png"))
        pairs.append((img, lbl, "clear"))
    return pairs


def list_acdc(split):
    pairs = []
    for cond in ["fog", "night", "rain", "snow"]:
        for img in sorted((RAW / "acdc" / "rgb_anon" / cond / split).glob("*/*_rgb_anon.png")):
            lbl = Path(str(img).replace("rgb_anon", "gt", 1).replace("_rgb_anon.png", "_gt_labelIds.png"))
            pairs.append((img, lbl, cond))
    return pairs


GTA5_PARTS_1_3 = 7500                        # as partes 01–03 são as imagens 00001.png a 07500.png


def list_gta5(full=False):
    """full=False: amostra de 6400 das partes 01–03 (gta5_train, igual à das experiências antigas,
    mesmo depois de descarregar as outras partes). full=True: todas as imagens descarregadas."""
    # O GTA5 não tem metadados de tempo; é quase todo de dia com bom tempo.
    pairs = [(img, RAW / "gta5" / "labels" / img.name, "synthetic")
             for img in sorted((RAW / "gta5" / "images").glob("*.png"))]
    if full:
        return pairs
    return sample([p for p in pairs if int(p[0].stem) <= GTA5_PARTS_1_3])


def viper_conditions():
    """Lê a condição de cada sequência do VIPER (ficheiro de condições do download oficial).
    Devolve {sequência: condição}, ex.: {"001": "day", "002": "rain", ...}."""
    names = {"0": "day", "1": "sunset", "2": "rain", "3": "snow", "4": "night"}  # se vierem como números
    cond = {}
    for f in (RAW / "viper").rglob("*.txt"):
        for line in f.read_text().splitlines():
            parts = line.replace(",", " ").split()
            if len(parts) >= 2 and parts[0].isdigit():
                cond[parts[0].zfill(3)] = names.get(parts[1], parts[1].lower())
    return cond


def list_viper(conditions):
    """Pares do VIPER (train, 1 frame em 10) das sequências com as condições pedidas."""
    cond = viper_conditions()
    if not cond:
        raise RuntimeError("não encontrei o ficheiro de condições do VIPER em data/raw/viper/")
    pairs = []
    for img in sorted((RAW / "viper").glob("train/img/*/*.jpg")):
        seq = img.parent.name
        if cond.get(seq) in conditions:
            lbl = RAW / "viper" / "train" / "cls" / seq / (img.stem + ".png")
            if lbl.exists():
                pairs.append((img, lbl, cond[seq]))
    return sample(pairs)


# split -> (função que lista os pares, tabela de conversão)
SPLITS = {
    "cityscapes_train": (lambda: list_cityscapes("train"), CS_LUT),
    "cityscapes_val": (lambda: list_cityscapes("val"), CS_LUT),
    "acdc_val": (lambda: list_acdc("val"), CS_LUT),
    "gta5_train": (list_gta5, CS_LUT),
    "gta5_train_full": (lambda: list_gta5(full=True), CS_LUT),
    "viper_clear_train": (lambda: list_viper(VIPER_CLEAR), VIPER_LUT),
    "viper_adverse_train": (lambda: list_viper(VIPER_ADVERSE), VIPER_LUT),
}
DATASET_OF = {"cityscapes": ["cityscapes_train", "cityscapes_val"], "acdc": ["acdc_val"],
              "gta5": ["gta5_train", "gta5_train_full"], "viper": ["viper_clear_train", "viper_adverse_train"]}


# --- Processar uma imagem ---------------------------------------------------------------------

CAR = CATEGORIES.index("carro")


def remove_ego_vehicle(mask):
    """VIPER: o capô do próprio carro vem etiquetado como "carro" (no Cityscapes e no GTA5 é
    ignore). Regiões de "carro" que tocam a última linha da imagem passam a ignore: o capô
    toca sempre o fundo da imagem, os outros carros quase nunca."""
    n, comp = cv2.connectedComponents((mask == CAR).astype(np.uint8))
    for c in set(np.unique(comp[-1])) - {0}:      # componentes presentes na última linha
        mask[comp == c] = IGNORE
    return mask


def process(args):
    """Redimensiona a imagem e converte o label. Devolve estatísticas, ou None se falhar."""
    img_path, lbl_path, cond, lut, out_dir = args
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    # Labels com PIL (não OpenCV): o GTA5 guarda os ids como PNG com paleta, e o OpenCV
    # converteria para cores; o PIL devolve o índice (= id da classe) de cada pixel.
    lbl = np.array(Image.open(lbl_path)) if Path(lbl_path).exists() else None
    if img is None or lbl is None or lbl.ndim != 2:
        return None
    if lbl.shape != img.shape[:2]:                           # alguns pares do GTA5 têm tamanhos diferentes
        return None

    mask = lut[lbl]
    if np.array_equal(lut, VIPER_LUT):                     # (a lut chega copiada a cada processo)
        mask = remove_ego_vehicle(mask)
    w = round(img.shape[1] * HEIGHT / img.shape[0])
    img = cv2.resize(img, (w, HEIGHT), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, (w, HEIGHT), interpolation=cv2.INTER_NEAREST)   # NEAREST: não inventa classes

    name = img_path.stem
    cv2.imwrite(str(out_dir / "images" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(out_dir / "masks" / f"{name}.png"), mask)
    counts = np.bincount(mask.ravel(), minlength=256)        # nº de pixéis de cada valor
    return name, cond, counts[list(range(len(CATEGORIES))) + [IGNORE]]


def prepare_split(split):
    lister, lut = SPLITS[split]
    pairs = lister()
    if not pairs:
        print(f"[!] {split}: nenhuma imagem encontrada em data/raw/ (falta descarregar?)")
        return None
    out_dir = OUT / split
    shutil.rmtree(out_dir, ignore_errors=True)               # começa limpo (sem restos de versões antigas)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)

    jobs = [(img, lbl, cond, lut, out_dir) for img, lbl, cond in pairs]
    with ProcessPoolExecutor() as ex:
        results = list(tqdm(ex.map(process, jobs, chunksize=8), total=len(jobs), desc=split))
    ok = [r for r in results if r is not None]

    # CSV do split: caminhos relativos a data/processed/
    (OUT / "splits").mkdir(exist_ok=True)
    with open(OUT / "splits" / f"{split}.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["image", "mask", "condition"])
        for name, cond, *_ in ok:
            wr.writerow([f"{split}/images/{name}.jpg", f"{split}/masks/{name}.png", cond])

    # fração de pixéis de cada categoria (e de ignore) no split inteiro
    frac = sum(r[2] for r in ok) / sum(r[2] for r in ok).sum()
    names = CATEGORIES + ["ignore"]
    print(f"{split}: {len(ok)} imagens ({len(pairs) - len(ok)} ignoradas por erro/tamanho) | "
          + ", ".join(f"{n} {f:.1%}" for n, f in zip(names, frac)))
    return {"split": split, "images": len(ok), "skipped": len(pairs) - len(ok),
            "conditions": " ".join(sorted({r[1] for r in ok})),
            **{n: round(float(f), 4) for n, f in zip(names, frac)}}


# --- Validação da Fase 4: cidades inteiras do cityscapes_train ---------------------------------

VAL_TARGET = 500                             # nº aproximado de imagens de validação


def city(path):
    """Nome da cidade a partir do nome do ficheiro (ex.: 'aachen_000000_000019_leftImg8bit.jpg')."""
    return Path(path).name.split("_")[0]


def split_stats(split):
    """Estatísticas de um split só com CSV (frações de pixéis contadas nas máscaras)."""
    with open(OUT / "splits" / f"{split}.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    counts = np.zeros(256)
    for r in rows:
        counts += np.bincount(cv2.imread(str(OUT / r["mask"]), cv2.IMREAD_GRAYSCALE).ravel(), minlength=256)
    frac = counts[list(range(len(CATEGORIES))) + [IGNORE]] / counts.sum()
    return {"split": split, "images": len(rows), "skipped": 0,
            "conditions": " ".join(sorted({r["condition"] for r in rows})),
            **{n: round(float(f), 4) for n, f in zip(CATEGORIES + ["ignore"], frac)}}


def make_valsplit():
    """Separa do cityscapes_train cidades INTEIRAS (~500 imagens) para validação.

    Cidades inteiras: as imagens da mesma cidade são frames de sequências parecidas; se umas
    ficassem no treino e outras na validação, a validação seria demasiado fácil (otimista).
    Ordem das cidades sorteada com a seed; uma cidade entra se o total não passar de 550;
    pára quando chega a 450. O cityscapes_val continua a ser só o TESTE final.
    """
    with open(OUT / "splits" / "cityscapes_train.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    n_city = {}
    for r in rows:
        n_city[city(r["image"])] = n_city.get(city(r["image"]), 0) + 1
    cities = sorted(n_city)
    random.Random(SEED).shuffle(cities)
    val, total = set(), 0
    for c in cities:
        if total + n_city[c] <= VAL_TARGET * 1.1:
            val.add(c)
            total += n_city[c]
        if total >= VAL_TARGET * 0.9:
            break
    for split, keep in [("cityscapes_valsplit", True), ("cityscapes_train_tr", False)]:
        with open(OUT / "splits" / f"{split}.csv", "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=["image", "mask", "condition"])
            wr.writeheader()
            wr.writerows(r for r in rows if (city(r["image"]) in val) == keep)
    print(f"cityscapes_valsplit: {total} imagens ({', '.join(sorted(val))}); "
          f"cityscapes_train_tr: {len(rows) - total} imagens")
    return [split_stats("cityscapes_valsplit"), split_stats("cityscapes_train_tr")]


def main():
    # argumentos: nomes de datasets (ex.: gta5) ou de splits (ex.: gta5_train_full, cityscapes_valsplit)
    wanted = sys.argv[1:] or list(DATASET_OF)
    stats_file = ROOT / "results" / "dataset_stats.csv"
    fields = ["split", "images", "skipped", "conditions"] + CATEGORIES + ["ignore"]
    stats = {}
    if stats_file.exists():                                  # mantém as linhas dos outros datasets
        with open(stats_file, encoding="utf-8") as f:
            stats = {r["split"]: r for r in csv.DictReader(f) if set(r) == set(fields)}
    if "cityscapes" in wanted or "cityscapes_valsplit" in wanted:
        wanted = [w for w in wanted if w != "cityscapes_valsplit"]
        valsplit = True
    else:
        valsplit = False
    for ds in wanted:
        for split in DATASET_OF.get(ds, [ds]):
            try:
                s = prepare_split(split)
            except RuntimeError as e:
                print(f"[!] {split}: {e}")
                s = None
            if s:
                stats[split] = s
    if valsplit:                                             # depois do cityscapes_train estar processado
        for s in make_valsplit():
            stats[s["split"]] = s
    order = list(SPLITS) + ["cityscapes_valsplit", "cityscapes_train_tr"]
    with open(stats_file, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(stats[k] for k in order if k in stats)
    print(f"estatísticas em {stats_file.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
