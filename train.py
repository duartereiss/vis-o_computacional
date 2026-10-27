"""Treina um detetor YOLO com um dataset em formato YOLO (dataset.yaml + images/ + labels/)."""
import argparse
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def pick_device() -> str:
    if torch.cuda.is_available():
        return "0"    # GPU NVIDIA (usa mixed precision automaticamente)
    if torch.backends.mps.is_available():
        return "mps"  # GPU Apple Silicon
    return "cpu"


def local_dataset_yaml(data_yaml: Path) -> Path:
    """Reescreve o dataset.yaml com o caminho desta máquina (pode ter um caminho absoluto de outro PC)."""
    dataset_dir = data_yaml.resolve().parent
    cfg = yaml.safe_load(data_yaml.read_text())
    cfg["path"] = str(dataset_dir)
    out = dataset_dir / "dataset_local.yaml"
    out.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="caminho para o dataset.yaml (formato YOLO)")
    parser.add_argument("--model", default="yolo26s.pt", help="pesos pré-treinados no COCO (yolo26n.pt é mais rápido)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--fraction", type=float, default=1.0, help="fração do treino a usar (ex.: 0.05 para um teste rápido)")
    parser.add_argument("--name", default=None, help="nome da experiência em runs/")
    args = parser.parse_args()

    device = pick_device()
    print("device:", device, torch.cuda.get_device_name(0) if device == "0" else "")

    model = YOLO(args.model)
    # No fim, o train() valida com os melhores pesos (best.pt) e guarda métricas por classe,
    # curvas e matriz de confusão em runs/<name>/.
    metrics = model.train(
        data=str(local_dataset_yaml(args.data)),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        fraction=args.fraction,
        device=device,
        patience=15,          # para se o mAP de validação não melhorar em 15 épocas
        project=str(ROOT / "runs"),
        name=args.name or f"{Path(args.model).stem}-e{args.epochs}",
        plots=True,           # curvas, matriz de confusão e exemplos de previsões (útil para o relatório)
    )
    print(f"mAP50-95: {metrics.box.map:.3f}  mAP50: {metrics.box.map50:.3f}  ->  {metrics.save_dir}")


if __name__ == "__main__":  # necessário no Windows (os workers do dataloader usam multiprocessing)
    main()
