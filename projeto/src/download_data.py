"""Fase 1: descarrega os datasets de download direto (GTA5 e VIPER) para data/raw/.

Cityscapes e ACDC exigem registo e são descarregados à mão (ver README).

Uso:  python src/download_data.py

- GTA5 "Playing for Data": as 10 partes (24 966 imagens, ~60 GB descomprimidas; cada zip tem ~6 GB e
  é apagado depois de descomprimido). As experiências antigas usam só as partes 01–03 (gta5_train);
  as da Fase 4 usam todas (gta5_train_full).
- VIPER "Playing for Benchmarks": treino com 1 frame em cada 10, todas as 77 sequências
  (imagens jpg 2,7 GB + labels 0,5 GB + condição de cada sequência). A escolha das
  sequências de mau tempo é feita depois, em prepare_data.py.

Se um ficheiro já existir, não é descarregado outra vez (pode correr-se de novo sem problema).
"""
import shutil
import urllib.request
import zipfile
from pathlib import Path

import gdown
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

# GTA5: download direto do servidor da TU Darmstadt, partes 01–10 (as partes já descarregadas são saltadas)
GTA5_URL = "https://download.visinf.tu-darmstadt.de/data/from_games/data/{}.zip"
GTA5_FILES = [f"{p:02d}_{k}" for p in range(1, 11) for k in ("images", "labels")]

# VIPER: IDs do Google Drive tirados da página de download (data/raw/viper/download_page.html,
# depois de aceitar os termos em https://playing-for-benchmarks.org/download/)
VIPER_FILES = {
    "train_img_00-77_0_jpg.zip": "1-O7vWiMa3mDNFXUoYxE3vkKZQpiDXUCf",   # imagens, frames *0
    "train_cls_00-77_0.zip": "1lAbmIVuQTLZu4-hNKD20wmGn1SThvFtv",       # labels de classe, frames *0
    "train_weather.zip": "1fJTx6-bfKYQs1CQD1yh7RsTIjhR3n0y0",           # condição de cada sequência
}


def download_http(url, dest):
    """Descarrega um URL para dest com barra de progresso (via ficheiro .part, para não deixar
    um zip incompleto com o nome final se o download for interrompido)."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        with tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.rename(dest)


def unzip(zip_path, out_dir):
    """Descomprime e apaga o zip (para poupar disco)."""
    if not zipfile.is_zipfile(zip_path):          # ex.: o ficheiro de condições pode vir em .txt simples
        zip_path.rename(zip_path.with_suffix(".txt"))
        return
    print(f"  a descomprimir {zip_path.name} ...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out_dir)
    zip_path.unlink()


def get(name, out_dir, fetch):
    """Descarrega e descomprime um ficheiro, exceto se já tiver sido feito antes."""
    done = out_dir / f".{name}.done"            # marca que o ficheiro já foi descarregado e descomprimido
    if done.exists():
        print(f"[ok] {name} já existe")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / name
    if not zip_path.exists():
        fetch(zip_path)
    unzip(zip_path, out_dir)
    done.touch()


def main():
    print(f"espaço livre: {shutil.disk_usage(RAW.parent).free / 1e9:.0f} GB")

    for f in GTA5_FILES:
        get(f"{f}.zip", RAW / "gta5", lambda p, f=f: download_http(GTA5_URL.format(f), p))

    for name, file_id in VIPER_FILES.items():
        def fetch(p, file_id=file_id):
            if gdown.download(id=file_id, output=str(p)) is None:
                raise RuntimeError(f"falhou o download de {p.name} (Google Drive: quota excedida? "
                                   "tenta mais tarde ou descarrega no browser para data/raw/viper/)")
        get(name, RAW / "viper", fetch)

    print("downloads concluídos")


if __name__ == "__main__":
    main()
