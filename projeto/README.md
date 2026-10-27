# Segmentação da estrada em condições adversas usando dados sintéticos do GTA V

Projeto da UC de Visão Computacional.

**Pergunta de investigação:** dados sintéticos do GTA V com mau tempo melhoram a segmentação
da estrada (binária: estrada vs. resto) em imagens reais com mau tempo (chuva, neve, nevoeiro, noite)?

## Experiências

Todas usam o mesmo modelo e os mesmos hiperparâmetros (`configs/base.yaml`). Só mudam os dados de treino.

| | Treino | Pergunta |
|---|---|---|
| E1 | Cityscapes | Baseline real com bom tempo |
| E2 | Cityscapes + GTA5 (bom tempo) | Ajuda ter *mais* dados sintéticos? |
| E3 | Cityscapes + VIPER (mau tempo) | Ajuda ter dados sintéticos com *o tempo certo*? |
| E4 | Cityscapes + mau tempo artificial (albumentations) | Basta simular o mau tempo? |
| E5 | Cityscapes + GTA5 com FDA | A adaptação de domínio (Fourier) reduz o *gap* sintético → real? |

**Teste:** ACDC val, por condição (fog / night / rain / snow), e Cityscapes val.
**Métricas:** IoU e F1 da classe estrada.

## Estrutura

```
projeto/
├── configs/        # configuração comum das experiências
├── src/            # código (um script por fase)
├── data/
│   ├── raw/        # datasets originais (descarregados) — fora do Git
│   └── processed/  # imagens redimensionadas + máscaras binárias — fora do Git
├── notebooks/      # exploração e visualização
├── results/        # métricas (CSV), logs; checkpoints fora do Git
└── report/         # relatório e figuras
```

Máscaras: `estrada = 1`, `resto = 0`, `ignore = 255`.

## Instalação (PC com RTX 2060 Super, Windows)

No **Anaconda Prompt**, na pasta `projeto/`:

```bash
conda create -n visao_computacional python=3.11 -y
conda activate visao_computacional
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Comandos por fase

| Fase | Comando | Estado |
|---|---|---|
| 0 – Ambiente | `python src/check_env.py` | ✅ |
| 1 – Datasets | *a definir* | ⏳ |
| 2 – Experiências | *a definir* | ⏳ |
| 3 – Análise | *a definir* | ⏳ |
| 4 – Relatório | *a definir* | ⏳ |
