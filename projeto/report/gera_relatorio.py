"""Gera o relatório (≤ 2 páginas, informal, sobre os algoritmos) em report/relatorio.pdf.

Uso:  python report/figuras_apresentacao.py   (primeiro: figuras extra)
      python report/gera_relatorio.py
Precisa de reportlab (pip install reportlab). Os números vêm dos CSV em results/.
"""
from pathlib import Path

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
AP = ROOT / "report" / "figures" / "apresentacao"
OUT = ROOT / "report" / "relatorio.pdf"

# fontes do Windows (têm os acentos e as letras gregas)
F = "C:/Windows/Fonts/"
pdfmetrics.registerFont(TTFont("Calibri", F + "calibri.ttf"))
pdfmetrics.registerFont(TTFont("Calibri-B", F + "calibrib.ttf"))
pdfmetrics.registerFont(TTFont("Calibri-I", F + "calibrii.ttf"))
pdfmetrics.registerFont(TTFont("Cambria", F + "cambria.ttc", subfontIndex=0))
pdfmetrics.registerFont(TTFont("Cambria-B", F + "cambriab.ttf"))
pdfmetrics.registerFontFamily("Calibri", normal="Calibri", bold="Calibri-B", italic="Calibri-I")

LARANJA = colors.HexColor("#E8622C")
CORPO = ParagraphStyle("corpo", fontName="Calibri", fontSize=9.6, leading=11.8, alignment=TA_JUSTIFY, spaceAfter=3)
SEC = ParagraphStyle("sec", fontName="Cambria-B", fontSize=11.2, leading=13.5, spaceBefore=5, spaceAfter=2,
                     textColor=colors.HexColor("#1E2329"))
TIT = ParagraphStyle("tit", fontName="Cambria-B", fontSize=15.5, leading=18.5, spaceAfter=2)
AUT = ParagraphStyle("aut", fontName="Calibri", fontSize=9.6, leading=12, textColor=colors.HexColor("#5B616B"),
                     spaceAfter=4)
LEG = ParagraphStyle("leg", parent=CORPO, fontSize=8.4, leading=10, textColor=colors.HexColor("#5B616B"))
TAB = ParagraphStyle("tab", fontName="Calibri", fontSize=8.8, leading=10.5)
REF = ParagraphStyle("ref", parent=CORPO, fontSize=8.2, leading=9.8, spaceAfter=0)


def f(v, c=1):
    return f"{v:.{c}f}".replace(".", ",")


def P(t, s=CORPO):
    return Paragraph(t, s)


def figura(path, largura):
    """Imagem com a largura dada e a altura proporcional."""
    w, h = PILImage.open(path).size
    return Image(str(path), width=largura, height=largura * h / w)


def main():
    m = pd.read_csv(RES / "metrics.csv")
    cs = m[(m.test_set == "cityscapes_val") & (m.condition == "all")].set_index("exp")
    b = pd.read_csv(RES / "analise" / "bootstrap_sint_real_comparacoes.csv")
    dif = b[b.medida.str.startswith("diferenca")].set_index("comparacao")
    rec = b[b.medida.str.startswith("%")].set_index("comparacao")
    tun = pd.read_csv(RES / "tuning.csv")
    t_old = pd.read_csv(RES / "analise" / "tabela_miou.csv").set_index("exp")
    cls = pd.read_csv(RES / "analise" / "tabela_sint_real_classes.csv").set_index("classe")
    err = pd.read_csv(RES / "analise" / "tabela_sint_real_erros.csv")
    stats = pd.read_csv(RES / "dataset_stats.csv").set_index("split")
    mi = {e: cs.loc[e, "mIoU"] for e in ["R2", "G1", "G2", "G3", "G4"]}
    estr = {e: err[(err.exp == e) & (err.verdade == "estrada") & (err.previsto == "passeio")]["% da classe verdadeira"]
            .iloc[0] for e in ["G1", "G3"]}
    quota = 100 * (cls.loc["estrada", "ganho G4 - G1"] + cls.loc["carro", "ganho G4 - G1"]) / cls["ganho G4 - G1"].sum()
    melhor = {p: tun[tun.passo == p].sort_values("mIoU").iloc[-1] for p in (1, 2, 3)}
    n_gta = f"{int(stats.loc['gta5_train_full', 'images']):,}".replace(",", " ")
    n_tr = f"{int(stats.loc['cityscapes_train_tr', 'images']):,}".replace(",", " ")
    n_vs = int(stats.loc["cityscapes_valsplit", "images"])

    h = []
    h += [P("Do jogo para a rua: segmentação semântica treinada no GTA V e testada em imagens reais", TIT),
          P("Duarte Reis (up202306620) · João Castro (up202304939) · Visão Computacional (CC4016), FCUP 2026/27", AUT)]

    h += [P("1. Pergunta", SEC), P(
        "Anotar à mão uma imagem do Cityscapes para segmentação semântica (uma classe por pixel) demora mais de hora e "
        f"meia; no GTA V os labels saem do motor do jogo ({n_gta} imagens úteis). Um modelo treinado só no jogo cai "
        "muito em imagens reais (<i>domain shift</i>). A teoria da adaptação de domínio (Ben-David et al.) limita o "
        "erro no domínio real por: erro no jogo + distância entre as distribuições dos dois domínios + uma constante. "
        "O treino baixa o primeiro termo; aqui tenta-se baixar o segundo <b>só nos píxeis</b>, sem nenhum label real. "
        "<b>Pergunta:</b> quanto da diferença entre um modelo treinado no GTA5 (G1) e um treinado com dados reais (R2) "
        "recuperam o FDA (G3), filtros fotométricos (G2) e os dois juntos (G4)? Um primeiro estudo sobre mau tempo "
        f"(ACDC, VIPER) mostrou que a maior perda era esta: só com GTA5, {f(t_old.loc['R', 'Cityscapes'] - t_old.loc['S1', 'Cityscapes'])} "
        "pontos de mIoU a menos já com bom tempo; daí o foco atual.")]

    h += [P("2. Dados e protocolo", SEC), P(
        "12 classes (as 19 do Cityscapes com as raras agrupadas). Todas as imagens foram reduzidas para 512 px de "
        "altura: as imagens com interpolação de área (média dos píxeis, evita <i>aliasing</i>) e as máscaras com o "
        "vizinho mais próximo (não inventa classes); o fator é quase igual no jogo e no real (0,49 e 0,50), por isso "
        f"os objetos ficam à mesma escala. Treino: GTA5 completo ({n_gta} imagens) ou, para o teto R2, o Cityscapes "
        f"train sem 4 cidades ({n_tr}). Validação: essas 4 cidades inteiras ({n_vs} imagens; cidades inteiras para "
        "não haver frames quase iguais no treino). Teste: Cityscapes val (500), usado uma só vez. Afinação um "
        "hiperparâmetro de cada vez (treinos de 10 000 iterações; um valor novo só fica se ganhar ≥ 0,5 pontos): lr "
        f"{melhor[1].valor}, β = {str(melhor[2].valor).replace('.', ',')}, filtros p = 0,5 fortes. Treino final: 40 000 iterações. Medida: "
        "mIoU, média por classe de IoU = TP/(TP + FP + FN), com intervalos de 95% por <b>bootstrap emparelhado</b>: "
        "re-amostram-se as 500 imagens de teste com reposição 1000 vezes, avaliando os dois modelos nas mesmas "
        "imagens; se o intervalo da diferença não contém 0, a diferença é consistente.")]

    h += [P("3. Algoritmos", SEC), P(
        "<b>SegFormer-B0 (modelo).</b> O encoder é um Transformer hierárquico. Em cada bloco, <i>self-attention</i>: "
        "cada pedaço da imagem gera uma query q, uma key k e um value v, e a saída é softmax(QKᵀ/√d)·V, uma média dos "
        "values pesada pela semelhança query–key; assim cada pixel recebe contexto da imagem inteira logo nas "
        "primeiras camadas, ao contrário de uma convolução. Para caber em imagens grandes, K e V são reduzidos por "
        "um fator R (custo N²/R). Não há <i>positional encoding</i>: uma convolução 3×3 dentro do MLP (Mix-FFN) dá "
        "a posição. Quatro estágios (1/4 a 1/32 da resolução) e um descodificador só com MLPs que os junta. "
        "<b>Transfer learning:</b> encoder pré-treinado no ImageNet (lr 6e-5) e descodificador do zero (lr 10×); "
        "AdamW, warmup e decaimento linear; cross-entropy com pesos por classe w = 1/ln(1,02 + p), p = fração de "
        "píxeis da classe nos dados de treino (classes raras pesam mais).")]
    h += [P(
        "<b>FDA – Fourier Domain Adaptation (Yang e Soatto, 2020).</b> A transformada de Fourier de cada canal "
        "separa amplitude |F| e fase φ. A fase guarda a estrutura (onde estão os contornos); a amplitude nas baixas "
        "frequências guarda o aspeto global (cor, iluminação, contraste). O FDA troca o quadrado central da "
        "amplitude da imagem do jogo, de meia-largura b = int(min(H, W)·β), pelo de uma imagem real sorteada, e "
        "reconstrói com F⁻¹ usando a fase original: conteúdo do jogo, estilo do real, e nenhum label real. "
        f"Na validação, β = 0,01 / 0,05 / 0,09 deu {' / '.join(f(v) for v in tun[tun.passo == 2].mIoU)} mIoU: β "
        "pequeno muda pouco, β grande passa também textura e cria artefactos (riscas). Implementado na GPU "
        "(torch.fft) sobre o batch, antes da normalização.")]
    h += [figura(AP / "fda_espectro.png", 13.5 * cm),
          P("FDA com β = 0,05. Em cima: imagem do GTA5, referência real e resultado. Em baixo: log da amplitude do "
            "espectro de Fourier; o quadrado é a janela de baixas frequências trocada.", LEG)]
    h += [P(
        "<b>Filtros fotométricos.</b> ColorJitter (brilho, contraste e saturação multiplicados por um fator em "
        "[0,6; 1,4], matiz ±0,1), desfoque gaussiano (convolução com um kernel gaussiano, filtro passa-baixo, σ em "
        "[0,5; 2]) e ruído gaussiano. Não mudam a geometria, por isso os labels continuam válidos. Ao contrário do "
        "FDA, não sabem nada sobre o domínio real: tornam o modelo indiferente a variações de aspeto, em vez de "
        "levar as imagens na direção das reais.")]
    h += [P(
        "<b>Grad-CAM (explicabilidade).</b> Em classificação, pega-se no score de uma classe, calcula-se o gradiente "
        "em relação aos mapas A<sub>k</sub> de uma camada, e o mapa é ReLU(Σ<sub>k</sub> α<sub>k</sub> A<sub>k</sub>), "
        "com α<sub>k</sub> a média do gradiente. Para segmentação, o score é a soma do logit da classe nos píxeis "
        "onde ela está; usámos o último estágio do encoder.")]

    # tabela de resultados
    h += [P("4. Resultados (teste, Cityscapes val)", SEC)]
    linhas = [["", "Treino", "mIoU", "vs G1 [IC 95%]", "% recuperada [IC 95%]"]]
    nomes = {"G1": "GTA5", "G2": "GTA5 + filtros", "G3": "GTA5 + FDA", "G4": "GTA5 + FDA + filtros",
             "R2": "Cityscapes (real)"}
    for e in ["G1", "G2", "G3", "G4", "R2"]:
        if e in ("G2", "G3", "G4"):
            d, r = dif.loc[f"{e} - G1"], rec.loc[e]
            v = f"+{f(d.valor)} [{f(d['IC95 inf'])}; {f(d['IC95 sup'])}]"
            rr = f"{f(r.valor, 0)}% [{f(r['IC95 inf'], 0)}; {f(r['IC95 sup'], 0)}]"
        elif e == "R2":
            v, rr = f"+{f(mi['R2'] - mi['G1'])}", "—"
        else:
            v, rr = "—", "—"
        linhas.append([e, nomes[e], f(mi[e]), v, rr])
    tb = Table(linhas, colWidths=[1.0 * cm, 3.6 * cm, 1.4 * cm, 3.6 * cm, 3.6 * cm])
    tb.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), "Calibri", 8.8), ("FONT", (0, 0), (-1, 0), "Calibri-B", 8.8),
        ("FONT", (0, 4), (-1, 4), "Calibri-B", 8.8), ("TEXTCOLOR", (4, 4), (4, 4), LARANJA),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor("#1E2329")),
        ("LINEBELOW", (0, -1), (-1, -1), 0.6, colors.HexColor("#1E2329")),
        ("ALIGN", (2, 0), (-1, -1), "RIGHT"), ("TOPPADDING", (0, 0), (-1, -1), 1.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.2)]))
    d43 = dif.loc["G4 - G3"]
    h += [tb, Spacer(1, 3), P(
        f"Todas as diferenças são consistentes, incluindo G4 − G3 = +{f(d43.valor)} [{f(d43['IC95 inf'])}; "
        f"{f(d43['IC95 sup'])}]. Por classe, o G1 prevê {f(estr['G1'], 0)}% da <b>estrada</b> (38% dos píxeis do "
        f"teste) como passeio; com o FDA só {f(estr['G3'], 0)}%, e o IoU da estrada passa de "
        f"{f(cls.loc['estrada', 'G1'], 0)} para {f(cls.loc['estrada', 'G3'], 0)} (G4: {f(cls.loc['estrada', 'G4'], 0)}). "
        f"Estrada e carro dão {f(quota, 0)}% do ganho do G4; vegetação, terreno e pessoa quase não mudam. No "
        "Grad-CAM (figura), o G1 procura a estrada nos bordos (passeios, carros) e não no asfalto; o G3 e o R2 "
        "usam o próprio asfalto.")]
    h += [Spacer(1, 2), figura(AP / "gradcam_estrada.png", 17.6 * cm), P("Grad-CAM para a classe estrada numa imagem do teste sorteada (contorno = zona "
                               "verdadeira; vermelho = mais evidência). Da esquerda: imagem, G1, G3, R2.", LEG)]

    h += [P("5. Discussão e limitações", SEC), P(
        f"Mudar só o aspeto das imagens do jogo recupera {f(rec.loc['G4', 'valor'], 0)}% da diferença para os dados "
        "reais sem um único label real. O FDA ganha quase o triplo dos filtros porque é uma correção "
        "<i>dirigida</i>: usa a estatística das imagens reais, enquanto os filtros só variam o aspeto ao acaso. Que "
        "o FDA, que só mexe na amplitude de baixa frequência, corrija a maior parte da confusão estrada/passeio "
        "indica que essa confusão é sobretudo de cor e iluminação, não de forma; as classes que não melhoram "
        "(vegetação, terreno, pessoa) diferem em textura e forma, que o FDA não muda. Os filtros ainda somam um "
        "pouco por cima do FDA (G4 − G3), por darem robustez a variações que o FDA não cobre. Limitações: uma seed "
        "por experiência (o bootstrap mede só a incerteza da escolha das imagens de teste, não a do treino); "
        "afinação um parâmetro de cada vez (sem interações); o SegFormer mais pequeno (B0) e imagens a 512 px. "
        "<b>Trabalho futuro:</b> self-training com pseudo-labels nas imagens reais sem labels (DAFormer, Hoyer et "
        "al., 2022), já implementado numa versão simplificada mas não treinado; tradução de imagem com CycleGAN; "
        "encoders maiores.")]

    h += [P("Referências", SEC), P(
        "Xie et al., SegFormer, NeurIPS 2021 · Yang e Soatto, FDA, CVPR 2020 · Richter et al., Playing for Data "
        "(GTA5), ECCV 2016 · Cordts et al., Cityscapes, CVPR 2016 · Ben-David et al., A theory of learning from "
        "different domains, Machine Learning 2010 · Selvaraju et al., Grad-CAM, ICCV 2017 · Hoyer et al., DAFormer, "
        "CVPR 2022 · Efron, Bootstrap methods, Annals of Statistics 1979.", REF)]

    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.7 * cm, rightMargin=1.7 * cm, topMargin=1.4 * cm,
                            bottomMargin=1.3 * cm, title="Do jogo para a rua", author="Duarte Reis, João Castro")
    doc.build(h)
    print(f"relatório em {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
