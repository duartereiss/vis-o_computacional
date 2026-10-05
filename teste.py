from pathlib import Path

import kagglehub

DATA_DIR = Path(__file__).resolve().parent / "data"

# Download latest version (para a pasta data/ do projeto)
recipenlg_path = kagglehub.dataset_download("paultimothymooney/recipenlg", output_dir=str(DATA_DIR / "recipenlg"))
print("Path to RecipeNLG files:", recipenlg_path)


