# Segmentação semântica de cenas de estrada em condições adversas usando dados sintéticos do GTA V

Projeto da UC de Visão Computacional.

**Pergunta de investigação:** dados sintéticos do GTA V com mau tempo melhoram a segmentação
semântica de cenas de estrada em imagens reais com mau tempo (chuva, neve, nevoeiro, noite)?

**Tarefa:** segmentação semântica em 12 classes. São as 19 classes de avaliação do Cityscapes, com as
classes raras agrupadas com as parecidas (assim todas aparecem em pelo menos ~100 imagens de teste do
ACDC, e todas existem no VIPER):

| Classe | Classes Cityscapes | Classe | Classes Cityscapes |
|---|---|---|---|
| 0 estrada | road | 6 terreno | terrain |
| 1 passeio | sidewalk | 7 céu | sky |
| 2 edifício | building | 8 pessoa | person, rider |
| 3 muro/vedação | wall, fence | 9 carro | car |
| 4 sinalização | pole, traffic light, traffic sign | 10 veículo pesado | truck, bus, train |
| 5 vegetação | vegetation | 11 duas rodas | motorcycle, bicycle |

## Experiências

Todas usam o mesmo modelo e os mesmos hiperparâmetros (`configs/base.yaml`), com o mesmo número de
iterações de treino. Só mudam os dados de treino. Os conjuntos sintéticos têm todos 6400 imagens.

| | Treino | Pergunta |
|---|---|---|
| **R** | Cityscapes (real) | Referência: quanto se consegue com dados reais |
| **S1** | GTA5 | **Só sintético:** um modelo treinado só com o GTA funciona em imagens reais? |
| **S2** | VIPER bom tempo (day/sunset) | Igual, com outra fonte do GTA V |
| **S3** | VIPER mau tempo (rain/snow/night) | S2 vs S3: mesmo jogo, só muda o tempo — o mau tempo sintético ajuda no mau tempo real? |
| **S4** | GTA5 com FDA | Dar às imagens do jogo o "estilo" das reais (sem labels reais) reduz a diferença? |
| **M1** | Cityscapes + GTA5 | **Real + sintético:** o GTA é útil como complemento dos dados reais? |
| **M2** | Cityscapes + VIPER mau tempo | M1 vs M2: mais dados vs dados com o tempo certo |
| **M3** | Cityscapes + mau tempo artificial (albumentations) | Basta simular o mau tempo com filtros? |
| **M4** | Cityscapes + GTA5 com FDA | O FDA também ajuda quando há dados reais? |

**Fase 2b – pré-treino no GTA5 + fine-tuning** (quantas imagens reais anotadas o GTA poupa?).
O modelo S1 (ImageNet → GTA5) é afinado com imagens do Cityscapes. Os subconjuntos de 10% (298 imagens)
e de 25% (744 imagens) são sorteados com a seed, e as imagens dos 10% estão incluídas nos 25%. Os
modelos com e sem GTA veem exatamente as mesmas imagens reais.

| | Treino | Comparar com |
|---|---|---|
| **R10 / R25** | ImageNet → 10% / 25% do Cityscapes | — |
| **F10 / F25** | S1 → as mesmas 10% / 25% | R10 / R25 |
| **F100** | S1 → Cityscapes completo | R, M1 |
| **R40k** | como R, mas com 40000 iterações | F100 (que treinou 20000 iterações no GTA5 + 20000 no Cityscapes) |

**Teste:** ACDC val, por condição (fog / night / rain / snow), e Cityscapes val.
**Métricas:** mIoU (média das 12 classes) e IoU por classe, no geral e por condição.

## Estrutura

```
projeto/
├── configs/        # configuração comum das experiências
├── src/            # código (um script por fase)
├── data/
│   ├── raw/        # datasets originais (descarregados) — fora do Git
│   └── processed/  # imagens redimensionadas + máscaras com 12 classes — fora do Git
├── notebooks/      # exploração e visualização
├── results/        # métricas (CSV), logs; checkpoints fora do Git
└── report/         # relatório e figuras
```

Máscaras: valores 0–11 (classes da tabela acima) e `255` = ignore.

## Instalação (PC com RTX 2060 Super, Windows)

No **Anaconda Prompt**, na pasta `projeto/`:

```bash
conda create -n visao_computacional python=3.11 -y
conda activate visao_computacional
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Verificado (04/11/2026): torch 2.11.0+cu128, RTX 2060 SUPER 8 GB; um passo de treino do
SegFormer-B0 com batch 8 e 512×512 (AMP) usa 3,0 GB de memória da GPU.

## Datasets (Fase 1)

| Dataset | Uso | Subconjunto | Como obter |
|---|---|---|---|
| Cityscapes | treino (train) e teste (val) | completo: 2975 + 500 | registo em [cityscapes-dataset.com](https://www.cityscapes-dataset.com/register/); `leftImg8bit_trainvaltest.zip` (11 GB) + `gtFine_trainvaltest.zip` (241 MB) → descomprimir em `data/raw/cityscapes/` |
| ACDC | teste (val), por condição | val: 406 (fog 100, night 106, rain 100, snow 100) | registo em [acdc.vision.ee.ethz.ch](https://acdc.vision.ee.ethz.ch/register); `rgb_anon_trainvaltest.zip` (16,7 GB) + `gt_trainval.zip` → descomprimir em `data/raw/acdc/` |
| GTA5 | treino S1, S4, M1, M4 | partes 01–03 (18 GB), amostra de 6400 | automático (`download_data.py`) |
| VIPER | treino S2, S3, M2 | train, 1 frame em 10; amostras de 6400 com bom tempo (day/sunset) e 6400 com mau tempo (rain/snow/night) | aceitar os termos em [playing-for-benchmarks.org](https://playing-for-benchmarks.org/download/); `download_data.py` (3,2 GB). Se o Google Drive der "quota exceeded", descarregar no browser os 3 ficheiros (`train_img_00-77_0_jpg.zip`, `train_cls_00-77_0.zip`, `train_weather.zip`) para `data/raw/viper/` e voltar a correr o script |

Os labels de teste do Cityscapes e do ACDC são privados, por isso o **val** é usado como teste.
"Ignore" (255) = pixéis fora das 19 classes de avaliação do Cityscapes (não etiquetado, capô,
bordas, classes ambíguas como *parking*); a mesma regra em todos os datasets.

## Comandos por fase

| Fase | Comando | Estado |
|---|---|---|
| 0 – Ambiente | `python src/check_env.py` | ✅ |
| 1 – Datasets | `python src/fase1.py` (= `download_data.py` → `prepare_data.py` → `show_samples.py`) | ✅ |
| 2 – Experiências | `python src/fase2.py` (= `train.py --exp R, S1–S4, M1–M4` → `evaluate.py`; ~14 h na RTX 2060 SUPER) | ✅ |
| 2b – Fine-tuning | `python src/fase2b.py` (= subconjuntos 10%/25% → `train.py --exp F100, R10, F10, R25, F25, R40k` → `evaluate.py`; ~8 h) | ✅ |
| 3 – Análise | `python src/fase3.py` (tabelas em `results/analise/`, figuras em `report/figures/`) | ⏳ a validar |
| 4 – Relatório | *a definir* | ⏳ |
