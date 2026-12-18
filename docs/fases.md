# Detalhes das fases e experiências

Documentação completa do projeto (a página inicial é o [README](../README.md)). Todos os comandos
correm a partir da raiz do repositório.

> **Foco atual: [Fase 4 – sintético → real](#fase-4--sintético--real).** As secções seguintes (mau tempo,
> ACDC, VIPER, experiências R, S1–S4, M1–M4 e Fase 2b) são **trabalho exploratório anterior**: mantêm-se
> (código e resultados reproduzíveis), mas a pergunta principal passou a ser a da Fase 4.

**Pergunta de investigação (trabalho exploratório):** dados sintéticos do GTA V com mau tempo melhoram a segmentação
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
.
├── configs/        # configuração comum das experiências (base.yaml, final.yaml)
├── src/            # código (um script por fase)
├── data/
│   ├── raw/        # datasets originais (descarregados) — fora do Git
│   └── processed/  # imagens redimensionadas + máscaras com 12 classes — fora do Git
├── checkpoints/    # pesos dos modelos — fora do Git
├── results/        # métricas (CSV) e logs
├── report/         # apresentação, relatório e figuras (+ scripts que os geram)
└── docs/           # esta documentação
```

Máscaras: valores 0–11 (classes da tabela acima) e `255` = ignore.

## Instalação (PC com RTX 2060 Super, Windows)

No **Anaconda Prompt**, na raiz do repositório:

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
| 3 – Intervalos de confiança | `python src/bootstrap.py` (bootstrap das imagens de teste das Fases 2/2b; ~15 min, sem treinar) | ✅ |
| 4 – Sintético → real | `python src/fase4.py <etapa>` (por etapas: `afinar1–3` → `R2`, `G1–G4` → `analise`; `python src/fase4.py` mostra o estado; `tudo` corre todas; ver abaixo) | ✅ |
| 4 – Análise extra | `python src/fase4_extra.py` (IoU por classe, bootstrap, Grad-CAM, exemplos; ~5 min, sem treinar) | ✅ |
| Extra – DAFormer | `python src/daformer.py` (self-training simplificado, experiência D1; trabalho futuro) | 🧪 implementado, só testado (1000 iterações) |

## Fase 4 – sintético → real

**Pergunta:** um modelo treinado **só com o GTA5** (sem nenhum label real) quanto fica atrás de um
modelo treinado com dados reais, no Cityscapes? E quanto dessa diferença recuperam o **FDA** e
**filtros fotométricos** aplicados às imagens do jogo?

| | Treino | Papel |
|---|---|---|
| **R2** | `cityscapes_train_tr` (Cityscapes train sem as cidades da validação, 2433 imagens) | teto: dados reais |
| **G1** | `gta5_train_full` (GTA5 completo) | só sintético, sem adaptação |
| **G2** | GTA5 completo + filtros (ColorJitter, GaussianBlur, GaussNoise) | os filtros ajudam? |
| **G3** | GTA5 completo + FDA (na GPU) | o FDA ajuda? |
| **G4** | GTA5 completo + FDA + filtros | somam-se? |

Medida principal: mIoU no `cityscapes_val` e **% da diferença G1 → R2 recuperada** =
(mIoU(Gk) − mIoU(G1)) / (mIoU(R2) − mIoU(G1)).

**Protocolo (sem afinar no teste):**
- **Validação** = `cityscapes_valsplit`: cidades inteiras do Cityscapes train (darmstadt, jena,
  stuttgart, weimar; 542 imagens), escolhidas com a seed. Cidades inteiras evitam frames quase iguais
  no treino e na validação. As referências de estilo do FDA vêm só de `cityscapes_train_tr`.
- **Teste** = `cityscapes_val` (500 imagens), usado uma única vez, no fim.
- **Afinação** (`src/tuning.py`), um hiperparâmetro de cada vez, treinos de 10 000 iterações:
  lr do encoder em G1 (3e-5, 6e-5, 1.2e-4) → beta do FDA em G3 (0.01, 0.05, 0.09) → filtros em G2
  (p ∈ {0.5, 0.8} × intensidade ∈ {suave, forte}). Um valor novo só substitui o atual se ganhar ≥ 0,5
  pontos na validação. Resultado em `results/tuning.csv` e `configs/final.yaml`.
- **Treino final**: R2, G1–G4 com 40 000 iterações e os valores de `configs/final.yaml`.

**Implementação:** nestas experiências a normalização do ImageNet e o FDA passam para a GPU
(`torch.fft`, aplicado ao batch, só às imagens do GTA5, em píxeis 0–255 antes da normalização). É a
mesma fórmula do FDA numpy das experiências S4/M4 (`python src/test_fda.py` compara as duas: diferença
máxima de 1 nível de cinzento, da truncatura para inteiro). S4 e M4 continuam a usar a versão numpy.

**Dados:** `python src/download_data.py` descarrega as 10 partes do GTA5 (~60 GB descomprimidas; as
partes já descarregadas são saltadas) e `python src/prepare_data.py gta5_train_full` cria o split.

**Tempo estimado (RTX 2060 SUPER)**, a partir de treinos de teste de 200 iterações (22/11/2026):

| | s/iteração | memória máx. GPU (PyTorch) | 40 000 iterações |
|---|---|---|---|
| R2 | 0,24 | 3,9 GB | ~2h40 |
| G1 | 0,24 | 3,9 GB | ~2h40 |
| G2 (filtros) | 0,25 | 3,9 GB | ~2h50 |
| G3 (FDA na GPU) | 0,26 | 3,9 GB | ~2h50 |
| G4 (FDA + filtros) | 0,26 | 3,9 GB | ~2h55 |
| G1 com `--encoder mit_b1` | 0,26 | 4,8 GB | ~2h55 |

Afinação: 10 treinos de 10 000 iterações (~45 min cada) ≈ 7–8 h. Treino final: 5 × ~2h50 ≈ 14 h.
**Total: ~22 h**, por isso a Fase 4 corre **por etapas** (cada uma pára no fim):

| Etapa | Comando | Tempo |
|---|---|---|
| Estado / próxima etapa | `python src/fase4.py` | — |
| Afinação: lr (G1) | `python src/fase4.py afinar1` | ~2 h |
| Afinação: beta do FDA (G3) | `python src/fase4.py afinar2` | ~2h15 |
| Afinação: filtros (G2) → `configs/final.yaml` | `python src/fase4.py afinar3` | ~3 h |
| Treino final + avaliação | `python src/fase4.py R2` (e `G1`, `G2`, `G3`, `G4`) | ~2h40–2h55 cada |
| Tabela e figura | `python src/fase4.py analise` | ~1 min |

Cada etapa verifica se as anteriores estão feitas e se o GTA5 está completo. Um treino interrompido
continua do último checkpoint ao repetir o mesmo comando. `python src/fase4.py tudo` corre tudo seguido.

**Espaço em disco:** as partes 04–10 do GTA5 são 42,6 GB de zips (~42,6 GB descomprimidas; cada zip é
apagado depois de descomprimido) e o `gta5_train_full` processado ocupa ~4,6 GB. O FDA na GPU custa ~6% de tempo (na versão numpy das S4/M4 era ~2×).
Os treinos só leem `data/processed/`; os originais em `data/raw/` só são precisos para voltar a correr
`prepare_data.py` (e o `fase4.py` só treina G1–G4 com o GTA5 original completo em `data/raw/gta5/`).

### Resultados (23/11/2026)

Tempos reais: 0,21–0,23 s/iteração (~2h20–2h35 por treino final); afinação ~35 min por treino.

**Afinação** (`results/tuning.csv`, mIoU na validação, 10 000 iterações) → `configs/final.yaml`:

| Passo | Valores testados (mIoU) | Escolha |
|---|---|---|
| lr (G1) | 3e-5: 41,55 · **6e-5: 44,36** · 1,2e-4: 43,44 | 6e-5 (igual ao base.yaml) |
| beta do FDA (G3) | 0,01: 53,11 · **0,05: 54,60** · 0,09: 52,84 | 0,05 |
| filtros (G2) | 0,5 suave: 45,42 · **0,5 forte: 51,66** · 0,8 suave: 48,37 · 0,8 forte: 50,89 | p = 0,5, forte |

**Teste** (`cityscapes_val`, 500 imagens; intervalos de 95% por bootstrap emparelhado das imagens):

| | Treino | mIoU | diferença para G1 [IC 95%] | % da diferença G1→R2 recuperada [IC 95%] |
|---|---|---|---|---|
| G1 | GTA5 | 41,3 | — | — |
| G2 | GTA5 + filtros | 45,3 | +4,0 [3,2; 4,8] | 12 [10; 14] |
| G3 | GTA5 + FDA | 52,7 | +11,4 [10,5; 12,3] | 35 [32; 37] |
| G4 | GTA5 + FDA + filtros | **54,9** | +13,6 [12,6; 14,5] | **41** [39; 44] |
| R2 | Cityscapes (real) | 74,2 | +32,9 | — |

Todas as diferenças são consistentes (nenhum intervalo inclui 0), incluindo G4 − G3 = +2,2 [1,7; 2,7].
Por classe (`tabela_sint_real_classes.csv`): o G1 prevê 72% da **estrada** como passeio (IoU 11%); o FDA
leva-a a 75% (G4: 78%), os filtros só a 24%. O carro também ganha muito com o FDA (49 → 74–79).
Vegetação, terreno e pessoa quase não mudam. O Grad-CAM (`fase4_gradcam.png`) mostra que, para a
estrada, o G1 usa sobretudo os bordos (passeios, carros), e o G3/R2 o próprio asfalto.

Ficheiros: `results/analise/tabela_sint_real*.csv`, `bootstrap_sint_real_*.csv`; figuras
`report/figures/fase4_*.png|jpg` (`fase4_metodos.jpg` mostra o que os filtros e o FDA fazem a uma
imagem do GTA5).

### Extra (trabalho futuro): DAFormer simplificado

`src/daformer.py` (experiência D1) implementa as ideias principais do DAFormer (Hoyer et al., 2022)
sobre o mesmo SegFormer-B0: professor = média móvel (EMA) do aluno, pseudo-labels nas imagens reais
**sem labels** (pesados pela confiança), ClassMix e Rare Class Sampling. Sem "feature distance" nem
augmentations de cor; hiperparâmetros do artigo, sem afinação. Só foi testado com 1000 iterações
(~0,51 s/iteração, 4,1 GB de GPU; 40 000 iterações ≈ 5h40): não há ainda resultados.
