# Visão Computacional — ingredientes → receitas

Deteta ingredientes numa imagem (YOLO) e sugere receitas do RecipeNLG que se podem fazer com eles.

## Estrutura

| Ficheiro / pasta | O quê |
|---|---|
| `download_openimages.py` | Descarrega o subconjunto do Open Images (22 ingredientes), limpa e exporta em formato YOLO para `data/ingredientes-yolo/` |
| `splits/` | IDs das imagens escolhidas do Open Images (torna o dataset reprodutível) |
| `train.py` | Treina o detetor YOLO (escolhe sozinho GPU NVIDIA, Apple MPS ou CPU) |
| `teste.py` | Descarrega o RecipeNLG para `data/recipenlg/` |
| `data/`, `runs/`, `*.pt` | Fora do Git (pesados) |

## Instalar noutro PC

```bash
git clone <url-do-repositorio> Visao_Computacional
cd Visao_Computacional
conda create -n visao_computacional python=3.11 -y
conda activate visao_computacional

# 1. PyTorch primeiro (GPU NVIDIA; num Mac/CPU basta: pip install torch torchvision)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# 2. Restantes dependências
pip install -r requirements.txt

python -c "import torch; print(torch.cuda.is_available())"   # deve dar True com GPU NVIDIA
```

### Dados

Copiar `ingredientes-yolo.zip` (disco USB / Drive) e descompactar em `data/`, ficando
`data/ingredientes-yolo/dataset.yaml`.

Em alternativa, regenerar do zero (demora horas e descarrega ~6 GB de metadados):
`python download_openimages.py`.

## Treinar

```bash
python train.py --fraction 0.1 --epochs 1 --name teste-velocidade   # medir a velocidade
python train.py                                                      # yolo26s, 50 épocas
python train.py --model yolo26n.pt --batch 8                         # mais leve / pouca VRAM
```

Resultados em `runs/<nome>/` (pesos `weights/best.pt`, métricas, matriz de confusão).
