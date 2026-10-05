"""Descarrega um subconjunto do Open Images V7 com ingredientes e exporta em formato YOLO."""
import shutil
from pathlib import Path

import fiftyone as fo
import fiftyone.zoo as foz

ROOT = Path(__file__).resolve().parent
OI_DIR = ROOT / "data" / "open-images"      # imagens + anotações originais (cache do fiftyone)
YOLO_DIR = ROOT / "data" / "ingredientes-yolo"  # dataset final para treinar o YOLO
SPLITS_DIR = ROOT / "splits"                    # listas de IDs escolhidos (no Git, para o dataset ser reprodutível)

# Ingredientes do Open Images presentes em >= 1% das receitas do RecipeNLG
CLASSES = [
    "Egg (Food)", "Milk", "Cheese", "Tomato", "Bell pepper", "Carrot", "Potato",
    "Pineapple", "Mushroom", "Lemon", "Apple", "Banana", "Pasta", "Bread",
    "Zucchini", "Coconut", "Shrimp", "Cucumber", "Orange", "Broccoli",
    "Strawberry", "Cabbage",
]
MAX_PER_CLASS = {"train": 500, "validation": 100}
CONFLICT_IOU = 0.7  # caixas de classes diferentes com IoU acima disto = mesmo objeto com 2 rótulos

fo.config.dataset_zoo_dir = str(OI_DIR)


def select_image_ids(split: str) -> list[str]:
    """Escolhe até MAX_PER_CLASS imagens por classe. Guarda a lista para não repetir a amostragem."""
    ids_file = SPLITS_DIR / f"openimages_{split}.txt"
    if ids_file.exists():
        return ids_file.read_text().split()

    ids: list[str] = []
    for cls in CLASSES:
        ds = foz.load_zoo_dataset(
            "open-images-v7",
            split=split,
            label_types=["detections"],
            classes=[cls],
            max_samples=MAX_PER_CLASS[split],
            dataset_name=f"oi-{split}-{cls}",
            drop_existing_dataset=True,  # não usar overwrite=True: apagaria as imagens já descarregadas
        )
        seen = set(ids)
        new = [i for i in ds.values("open_images_id") if i not in seen]
        ids += new
        print(f"[{split}] {cls}: +{len(new)} imagens (total {len(ids)})")
        ds.delete()

    SPLITS_DIR.mkdir(exist_ok=True)
    ids_file.write_text("\n".join(ids))
    return ids


def iou(a: list[float], b: list[float]) -> float:
    """IoU entre duas caixas no formato [x, y, largura, altura] relativo."""
    iw = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def has_conflict(detections: list) -> bool:
    """True se o mesmo objeto estiver rotulado com duas classes (ex.: Lemon + Orange)."""
    return any(
        d1.label != d2.label and iou(d1.bounding_box, d2.bounding_box) > CONFLICT_IOU
        for i, d1 in enumerate(detections)
        for d2 in detections[i + 1:]
    )


def load_clean_split(split: str) -> fo.DatasetView:
    ds = foz.load_zoo_dataset(
        "open-images-v7",
        split=split,
        label_types=["detections"],
        classes=CLASSES,
        image_ids=select_image_ids(split),
        dataset_name=f"ingredientes-{split}",
        drop_existing_dataset=True,
    )
    # Só as nossas classes (as outras 578 classes do Open Images são ignoradas)
    ds = ds.filter_labels("ground_truth", fo.ViewField("label").is_in(CLASSES))

    # Retira imagens com desenhos/ilustrações (IsDepiction) e com rótulos contraditórios
    F = fo.ViewField
    depiction_ids = set(ds.match(F("ground_truth.detections").filter(F("IsDepiction") == True).length() > 0).values("id"))
    conflict_ids = {s.id for s in ds.select_fields("ground_truth") if has_conflict(s.ground_truth.detections)}
    print(f"[{split}] {len(ds)} imagens: {len(depiction_ids)} com desenhos, "
          f"{len(conflict_ids)} com rótulos contraditórios ({len(depiction_ids & conflict_ids)} em comum)")
    clean = ds.exclude(list(depiction_ids | conflict_ids))
    print(f"[{split}] ficam {len(clean)} imagens")
    return clean


shutil.rmtree(YOLO_DIR, ignore_errors=True)  # exportação limpa: não deixar imagens de versões anteriores
for split in ("train", "validation"):
    load_clean_split(split).export(
        export_dir=str(YOLO_DIR),
        dataset_type=fo.types.YOLOv5Dataset,
        label_field="ground_truth",
        split="val" if split == "validation" else "train",
        classes=CLASSES,
    )

print("Dataset YOLO em:", YOLO_DIR / "dataset.yaml")
