# Do GTA V para a estrada real: segmentação semântica com dados sintéticos

Projeto de Visão Computacional (CC4016, FCUP). Treinámos um modelo de segmentação semântica **só com
imagens do jogo GTA V** e medimos quanto ele fica atrás de um modelo treinado com imagens reais
(Cityscapes). Depois medimos quanto dessa diferença se recupera com **FDA** (Fourier Domain
Adaptation) e com **filtros fotométricos**, sem usar nenhum label real.

📊 [Apresentação (pptx)](report/apresentacao.pptx) · 📄 [Relatório (pdf, 2 páginas)](report/relatorio.pdf) ·
📚 [Documentação completa das fases](docs/fases.md)

![Exemplos no Cityscapes val: imagem, verdade e as previsões de G1–G4 e R2](report/figures/fase4_exemplos.jpg)

*Imagens reais do Cityscapes (teste). O modelo treinado só com o GTA5 (G1) confunde quase toda a
estrada com passeio (rosa). Com o FDA (G3, G4) a estrada volta a ser reconhecida.*

## Pergunta

Um modelo treinado **só com dados sintéticos** quanto perde em imagens reais? E quanto dessa
diferença recuperam técnicas simples de adaptação de domínio aplicadas às imagens do jogo?

## Resultados

Teste no `cityscapes_val` (500 imagens), usado uma única vez, no fim. Os intervalos de 95% vêm de um
bootstrap emparelhado das imagens de teste (1000 reamostragens).

| | Treino | mIoU (%) | % da diferença G1 → R2 recuperada [IC 95%] |
|---|---|---|---|
| G1 | GTA5 | 41,3 | — |
| G2 | GTA5 + filtros | 45,3 | 12 [10; 14] |
| G3 | GTA5 + FDA | 52,7 | 35 [32; 37] |
| G4 | GTA5 + FDA + filtros | **54,9** | **41** [39; 44] |
| R2 | Cityscapes (real) | 74,2 | — |

<p align="center"><img src="report/figures/fase4_sint_real.png" width="720" alt="mIoU de G1–G4 e R2"></p>

- **O FDA é o que mais ajuda** (35% da diferença recuperada, cerca de 3× os filtros). Os dois somam-se:
  G4 − G3 = +2,2 pontos [1,7; 2,7].
- **O problema principal é a estrada.** O G1 prevê 72% da estrada como passeio (IoU da estrada: 11%).
  Com o FDA passa a 75% (G4: 78%). Estrada e carro explicam 59% do ganho do G4.
- **Grad-CAM:** para a classe estrada, o G1 olha sobretudo para os bordos (passeios, carros), e o
  G3/R2 olham para o próprio asfalto.

<p align="center"><img src="report/figures/apresentacao/gradcam_estrada.png" width="720" alt="Grad-CAM da classe estrada"></p>

## Métodos

- **Modelo:** SegFormer-B0 (`segmentation-models-pytorch`, encoder MiT-B0 pré-treinado no ImageNet),
  12 classes (as 19 do Cityscapes com as raras agrupadas), imagens 512 px, 40 000 iterações, AdamW
  com warmup e decaimento polinomial, pesos de classe do ENet.
- **FDA:** troca a amplitude de baixa frequência (espectro de Fourier) de cada imagem do GTA5 pela de
  uma imagem real, mantendo a fase (o conteúdo). β = 0,05. Implementado na GPU com `torch.fft`.
- **Filtros fotométricos:** ColorJitter, GaussianBlur e GaussNoise (albumentations), p = 0,5.
- **Protocolo:** os hiperparâmetros (lr, β, filtros) foram afinados numa validação separada (4
  cidades inteiras do Cityscapes train, 542 imagens), nunca no teste.
- **Análise:** IoU e confusões por classe, bootstrap emparelhado, Grad-CAM adaptado à segmentação.

![O que os filtros e o FDA fazem a uma imagem do GTA5](report/figures/fase4_metodos.jpg)

## Estrutura

```
.
├── configs/   # hiperparâmetros (base.yaml) e valores afinados (final.yaml)
├── src/       # código: um script por fase
├── results/   # métricas (CSV), tabelas de análise, logs
├── report/    # apresentação, relatório, figuras e os scripts que os geram
└── docs/      # documentação completa das fases
```

`data/` e `checkpoints/` são criados pelos scripts e ficam fora do Git.

## Como reproduzir

Testado em Windows com uma RTX 2060 SUPER (8 GB).

```bash
conda create -n visao_computacional python=3.11 -y
conda activate visao_computacional
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

O Cityscapes exige registo em [cityscapes-dataset.com](https://www.cityscapes-dataset.com/register/):
descarregar `leftImg8bit_trainvaltest.zip` e `gtFine_trainvaltest.zip` para `data/raw/cityscapes/`.
O GTA5 é descarregado automaticamente.

| Passo | Comando | Tempo |
|---|---|---|
| Verificar o ambiente | `python src/check_env.py` | — |
| Dados (GTA5 completo + splits) | `python src/download_data.py` e `python src/prepare_data.py gta5_train_full` | depende da ligação |
| Estado da Fase 4 / próxima etapa | `python src/fase4.py` | — |
| Afinação na validação | `python src/fase4.py afinar1` (e `afinar2`, `afinar3`) | ~6 h no total |
| Treinos finais + avaliação | `python src/fase4.py R2` (e `G1`, `G2`, `G3`, `G4`) | ~2h30 cada |
| Tabela e gráfico | `python src/fase4.py analise` | ~1 min |
| Por classe, bootstrap, Grad-CAM | `python src/fase4_extra.py` | ~5 min |
| Apresentação e relatório | `python report/figuras_apresentacao.py`, `python report/gera_apresentacao.py`, `python report/gera_relatorio.py` | segundos |

`python src/fase4.py tudo` corre todas as etapas seguidas. Um treino interrompido continua do último
checkpoint ao repetir o mesmo comando. Mais detalhes em [docs/fases.md](docs/fases.md).

## Trabalho exploratório e trabalho futuro

- **Mau tempo (Fases 1–3):** a pergunta inicial era se dados sintéticos com mau tempo (VIPER) ajudam em
  imagens reais com chuva, neve, nevoeiro e noite (ACDC). O código e os resultados continuam no
  repositório e estão descritos em [docs/fases.md](docs/fases.md).
- **DAFormer simplificado** (`src/daformer.py`): self-training com professor EMA, pseudo-labels,
  ClassMix e Rare Class Sampling. Está implementado e foi testado com 1000 iterações, mas não foi
  treinado, por isso não há resultados.

## Autores

Duarte Reis (up202306620) e João Castro (up202304939)
