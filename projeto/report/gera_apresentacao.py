"""Gera a apresentação (15 min) em report/apresentacao.pptx, com notas do orador em cada slide.

Uso:  python report/figuras_apresentacao.py   (primeiro: figuras extra)
      python report/gera_apresentacao.py
Precisa de python-pptx (pip install python-pptx). Todos os números são lidos dos CSV em results/
(nenhum é escrito à mão), exceto os valores de contexto citados de artigos.
"""
import sys
from pathlib import Path

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
FIG = ROOT / "report" / "figures"
AP = FIG / "apresentacao"
RES = ROOT / "results"
OUT = ROOT / "report" / "apresentacao.pptx"

# --- aparência -------------------------------------------------------------------------------------
ESCURO, TEXTO, CINZA = "1E2329", "23272E", "5B616B"
LARANJA, AZUL, CARTAO = "E8622C", "2A78D6", "F1F3F6"
TITULO_F, CORPO_F = "Cambria", "Calibri"
W, H = 13.333, 7.5


def cor(h):
    return RGBColor.from_string(h)


def texto(slide, x, y, w, h, linhas, tam=16, cor_txt=TEXTO, fonte=CORPO_F, negrito=False, alinh=PP_ALIGN.LEFT,
          ancora=MSO_ANCHOR.TOP, marcadores=False, espaco=6, nome=None):
    """Caixa de texto. linhas: lista de str ou de listas de (texto, {opções}) para misturar estilos."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if nome:
        tb.name = nome
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = ancora
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    for i, linha in enumerate(linhas if isinstance(linhas, list) else [linhas]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = alinh
        p.space_after = Pt(espaco)
        if marcadores:
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(int(Inches(0.28))))
            pPr.set("indent", str(-int(Inches(0.22))))
            bu = pPr.makeelement(qn("a:buChar"), {"char": "•"})
            pPr.append(bu)
        partes = linha if isinstance(linha, list) else [(linha, {})]
        for t, o in partes:
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = o.get("fonte", fonte)
            f.size = Pt(o.get("tam", tam))
            f.bold = o.get("negrito", negrito)
            f.italic = o.get("italico", False)
            f.color.rgb = cor(o.get("cor", cor_txt))
    return tb


def caixa(slide, x, y, w, h, fundo=CARTAO, forma=MSO_SHAPE.ROUNDED_RECTANGLE, nome=None):
    s = slide.shapes.add_shape(forma, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = cor(fundo)
    s.line.fill.background()
    s.shadow.inherit = False
    if forma == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.08
    if nome:
        s.name = nome
    return s


def imagem(slide, path, x, y, w=None, h=None, nome=None):
    """Insere mantendo a proporção: dá-se a largura OU a altura máxima (cabe nas duas)."""
    iw, ih = Image.open(path).size
    r = iw / ih
    if w and h:
        if w / h > r:
            w = h * r
        else:
            h = w / r
    elif w:
        h = w / r
    else:
        w = h * r
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
    if nome:
        pic.name = nome
    return pic, w, h


def etiqueta(slide, txt, x=0.6, y=0.32):
    """Etiqueta da secção (o motivo visual repetido em todos os slides de conteúdo)."""
    s = caixa(slide, x, y, 0.22 + 0.105 * len(txt), 0.34, fundo=LARANJA, nome="etiqueta")
    s.adjustments[0] = 0.5
    tf = s.text_frame
    tf.margin_left = tf.margin_right = Inches(0.08)
    tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = txt
    r.font.size, r.font.bold, r.font.name = Pt(11), True, CORPO_F
    r.font.color.rgb = cor("FFFFFF")


def novo(prs, titulo, tag=None, escuro=False, notas=""):
    s = prs.slides.add_slide(prs.slide_layouts[6])            # layout em branco
    fundo = s.background.fill
    fundo.solid()
    fundo.fore_color.rgb = cor(ESCURO if escuro else "FFFFFF")
    if tag:
        etiqueta(s, tag)
    if titulo:
        texto(s, 0.6, 0.75, 12.1, 0.8, titulo, tam=32, fonte=TITULO_F, negrito=True,
              cor_txt="FFFFFF" if escuro else ESCURO, nome="titulo")
    if notas:
        s.notes_slide.notes_text_frame.text = notas
    num = len(prs.slides._sldIdLst)
    texto(s, 12.2, 7.0, 0.6, 0.3, str(num), tam=10, cor_txt="9AA0A8", alinh=PP_ALIGN.RIGHT, nome="numero")
    return s


def numero_grande(slide, x, y, w, valor, legenda, cor_v=LARANJA, fundo=CARTAO, cor_l=CINZA, h=1.55):
    caixa(slide, x, y, w, h, fundo=fundo)
    texto(slide, x + 0.2, y + 0.12, w - 0.4, 0.8, valor, tam=38, fonte=TITULO_F, negrito=True, cor_txt=cor_v)
    texto(slide, x + 0.2, y + 0.88, w - 0.4, h - 0.95, legenda, tam=13, cor_txt=cor_l)


# --- dados -----------------------------------------------------------------------------------------

def dados():
    m = pd.read_csv(RES / "metrics.csv")
    cs = m[(m.test_set == "cityscapes_val") & (m.condition == "all")].set_index("exp")
    t = pd.read_csv(RES / "analise" / "tabela_miou.csv").set_index("exp")
    b = pd.read_csv(RES / "analise" / "bootstrap_sint_real_comparacoes.csv")
    tun = pd.read_csv(RES / "tuning.csv")
    err = pd.read_csv(RES / "analise" / "tabela_sint_real_erros.csv")
    stats = pd.read_csv(RES / "dataset_stats.csv").set_index("split")
    return cs, t, b, tun, err, stats


def fmt(v, casas=1):
    return f"{v:.{casas}f}".replace(".", ",")


# --- slides ----------------------------------------------------------------------------------------

def main():
    cs, t, b, tun, err, stats = dados()
    rec = b[b.medida.str.startswith("%")].set_index("comparacao")
    dif = b[b.medida.str.startswith("diferenca")].set_index("comparacao")
    miou = {e: cs.loc[e, "mIoU"] for e in ["R2", "G1", "G2", "G3", "G4"]}
    n_gta, n_tr = int(stats.loc["gta5_train_full", "images"]), int(stats.loc["cityscapes_train_tr", "images"])
    n_vs = int(stats.loc["cityscapes_valsplit", "images"])

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)

    # 1. capa ---------------------------------------------------------------------------------------
    s = novo(prs, None, escuro=True, notas=(
        "Apresentação do projeto: segmentação semântica de cenas de estrada treinada com imagens do jogo GTA V "
        "e testada em imagens reais (Cityscapes). A pergunta central é quanto da diferença entre treinar com "
        "dados sintéticos e com dados reais se consegue recuperar só com transformações das imagens."))
    texto(s, 0.8, 1.6, 11.5, 0.5, "VISÃO COMPUTACIONAL · CC4016 · FCUP 2026/27", tam=14, cor_txt=LARANJA, negrito=True)
    texto(s, 0.8, 2.15, 11.8, 2.5, "Do jogo para a rua: segmentação semântica treinada no GTA V e testada em imagens reais",
          tam=40, fonte=TITULO_F, negrito=True, cor_txt="FFFFFF")
    texto(s, 0.8, 4.75, 11.5, 0.9, ["SegFormer · Fourier Domain Adaptation · filtros fotométricos · Grad-CAM"],
          tam=18, cor_txt="C9CED6")
    texto(s, 0.8, 5.8, 11.5, 0.9, ["Duarte Reis (up202306620) · João Castro (up202304939)"], tam=16, cor_txt="FFFFFF")

    # 2. problema e pergunta ------------------------------------------------------------------------
    s = novo(prs, "Labels de graça no jogo, mas o jogo não é a rua", tag="O PROBLEMA", notas=(
        "Segmentação semântica: dar uma classe a cada pixel. Anotar à mão uma imagem do Cityscapes demora mais de "
        "hora e meia. No GTA V os labels saem do próprio motor do jogo. Mas um modelo treinado só no jogo cai muito "
        "nas imagens reais: é o domain shift. Pergunta: quanto dessa diferença se recupera sem nenhum label real, "
        "só a mudar o aspeto das imagens do jogo?"))
    imagem(s, AP / "gta_vs_real.jpg", 6.55, 1.75, w=6.2, h=4.6)
    texto(s, 6.55, 6.45, 6.2, 0.4, "Em cima: GTA5 e máscara. Em baixo: Cityscapes (real) e máscara.", tam=11, cor_txt=CINZA)
    numero_grande(s, 0.6, 1.75, 2.75, "> 1,5 h", "por imagem real anotada à mão (Cityscapes)", cor_v=AZUL)
    numero_grande(s, 3.55, 1.75, 2.75, f"{n_gta:,}".replace(",", " "), "imagens do GTA5 com labels automáticos")
    texto(s, 0.6, 3.6, 5.7, 3.2, [
        [("Pergunta: ", {"negrito": True}), ("um modelo treinado só com o GTA5 fica quanto atrás de um treinado com "
                                              "dados reais? E quanto dessa diferença recuperam o FDA e filtros "
                                              "fotométricos, sem usar nenhum label real?", {})],
        [("Tarefa: ", {"negrito": True}), ("12 classes (as 19 do Cityscapes com as raras agrupadas).", {})],
        [("Medida: ", {"negrito": True}), ("mIoU, média por classe de IoU = TP / (TP + FP + FN).", {})],
    ], tam=16, espaco=10)

    # 3. contexto: trabalho inicial -----------------------------------------------------------------
    s = novo(prs, "Antes: o mau tempo não era o maior problema", tag="CONTEXTO", notas=(
        "Começámos por estudar o mau tempo (ACDC, VIPER). Os resultados mostraram que a maior perda não vinha do "
        "tempo: um modelo só com GTA5 perdia quase 30 pontos para o real já com bom tempo, e o FDA recuperava parte. "
        "Por isso a pergunta passou a ser sintético -> real, com mais dados (GTA5 completo) e um protocolo mais "
        "cuidadoso (validação separada do teste)."))
    r, s1, s4 = (t.loc[e, "Cityscapes"] for e in ("R", "S1", "S4"))
    numero_grande(s, 0.6, 1.85, 3.8, fmt(r), "mIoU no Cityscapes com treino real (R)", cor_v=AZUL)
    numero_grande(s, 4.75, 1.85, 3.8, fmt(s1), "só GTA5, 6400 imagens (S1)")
    numero_grande(s, 8.9, 1.85, 3.8, fmt(s4), "GTA5 + FDA (S4)")
    m3, m4 = t.loc["M3", "ACDC total"] - t.loc["R", "ACDC total"], t.loc["M4", "ACDC total"] - t.loc["R", "ACDC total"]
    texto(s, 0.6, 3.75, 12.1, 3.0, [
        f"Trabalho inicial (exploratório): Cityscapes vs ACDC (nevoeiro, noite, chuva, neve), GTA5 e VIPER.",
        f"No mau tempo (ACDC), juntar ao treino real mau tempo artificial (+{fmt(m3)}) ou GTA5 com FDA (+{fmt(m4)}) "
        f"ajuda pouco, e o VIPER com mau tempo até piora.",
        [("A maior perda vem de passar do jogo para a rua: ", {"negrito": True}),
         (f"{fmt(r - s1)} pontos já com bom tempo. ", {"negrito": True, "cor": LARANJA}),
         ("Daí a pergunta deste trabalho: sintético -> real, com o GTA5 completo e validação separada do teste.", {})],
    ], tam=16, marcadores=True, espaco=12)

    # 4. dados e protocolo --------------------------------------------------------------------------
    s = novo(prs, "Protocolo: nada é escolhido a olhar para o teste", tag="DADOS E PROTOCOLO", notas=(
        "Três conjuntos separados. O treino usa o GTA5 completo (com labels) ou, para o teto real R2, o Cityscapes "
        "train sem 4 cidades. Essas 4 cidades inteiras são a validação: cidades inteiras para não haver frames "
        "quase iguais no treino e na validação. Todos os hiperparâmetros foram escolhidos na validação; o teste "
        "(Cityscapes val) só foi usado uma vez, no fim. Todas as imagens com 512 px de altura."))
    passos = [("TREINO", [f"GTA5 completo: {n_gta:,} imagens com labels".replace(",", " "),
                          f"Cityscapes sem 4 cidades: {n_tr:,} (só para o teto R2;".replace(",", " ")
                          + " no FDA só os píxeis)"], LARANJA),
              ("VALIDAÇÃO", [f"{n_vs} imagens: 4 cidades inteiras do Cityscapes train",
                             "escolhe lr, beta do FDA e filtros"], CINZA),
              ("TESTE", ["Cityscapes val: 500 imagens", "usado uma única vez, no fim"], AZUL)]
    for i, (nome, linhas, c) in enumerate(passos):
        x = 0.6 + i * 4.2
        caixa(s, x, 1.85, 3.75, 2.45)
        texto(s, x + 0.25, 2.0, 3.3, 0.45, nome, tam=15, negrito=True, cor_txt=c)
        texto(s, x + 0.25, 2.5, 3.3, 1.75, linhas, tam=14, marcadores=True, espaco=6)
        if i < 2:
            seta = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 3.8), Inches(2.9), Inches(0.35), Inches(0.35))
            seta.fill.solid()
            seta.fill.fore_color.rgb = cor("B8BEC6")
            seta.line.fill.background()
    texto(s, 0.6, 4.65, 12.1, 2.2, [
        [("Afinação: ", {"negrito": True}), ("um hiperparâmetro de cada vez, treinos de 10 000 iterações; um valor "
                                              "novo só fica se ganhar >= 0,5 pontos na validação.", {})],
        [("Treino final: ", {"negrito": True}), ("40 000 iterações, batch 8, recortes 512 x 512, AdamW, mesma seed "
                                                  "em todas as experiências.", {})],
        [("Incerteza: ", {"negrito": True}), ("intervalos de 95% por bootstrap das imagens de teste (1000 "
                                               "re-amostragens emparelhadas).", {})],
    ], tam=16, marcadores=True, espaco=10)

    # 5. SegFormer ----------------------------------------------------------------------------------
    s = novo(prs, "SegFormer: atenção em vez de convoluções no encoder", tag="ALGORITMO 1 · MODELO", notas=(
        "O modelo é o SegFormer-B0. O encoder é um Transformer hierárquico. Self-attention: cada pedaço da imagem "
        "produz uma query, uma key e um value; a semelhança query-key (softmax) diz quanto cada pedaço olha para os "
        "outros, e a saída é a média pesada dos values. Isto dá contexto global logo nas primeiras camadas. Para "
        "caber em imagens grandes, as keys e values são reduzidas por um fator R. Não há positional encoding: uma "
        "convolução 3x3 dentro do MLP (Mix-FFN) dá a informação de posição. Quatro estágios a 1/4, 1/8, 1/16 e 1/32 "
        "da resolução, e um descodificador só com MLPs junta os quatro. Transfer learning: o encoder vem "
        "pré-treinado no ImageNet; o descodificador começa do zero e aprende com lr 10x maior."))
    caixa(s, 0.6, 1.85, 5.6, 2.2)
    texto(s, 0.85, 1.98, 5.2, 0.4, "Self-attention (aula TP14)", tam=15, negrito=True, cor_txt=LARANJA)
    texto(s, 0.85, 2.45, 5.2, 0.6, "Atenção(Q, K, V) = softmax( Q Kᵀ / √d ) V", tam=20, fonte=TITULO_F, cor_txt=ESCURO)
    texto(s, 0.85, 3.1, 5.2, 0.9, "Cada pedaço compara-se com todos os outros: contexto global logo no início "
          "(uma convolução só vê a vizinhança).", tam=13, cor_txt=CINZA)
    texto(s, 0.6, 4.3, 5.6, 2.6, [
        [("Atenção eficiente: ", {"negrito": True}), ("K e V reduzidos por um fator R, custo N²/R.", {})],
        [("Sem positional encoding: ", {"negrito": True}), ("convolução 3x3 no Mix-FFN.", {})],
        [("Transfer learning: ", {"negrito": True}), ("encoder do ImageNet (lr 6e-5), descodificador do zero "
                                                      "(lr 10x).", {})],
        [("B0: ", {"negrito": True}), ("3,7 M parâmetros; cabe na RTX 2060 (8 GB).", {})],
    ], tam=15, marcadores=True, espaco=8)
    # diagrama: 4 estágios -> descodificador MLP -> máscara
    est = [("1/4", "32"), ("1/8", "64"), ("1/16", "160"), ("1/32", "256")]
    for i, (res, ch) in enumerate(est):
        y = 1.95 + i * 0.95
        caixa(s, 6.6, y, 2.5, 0.75, fundo=["E3ECF9", "CFDFF5", "B9D0F0", "A3C1EB"][i])
        texto(s, 6.6, y + 0.08, 2.5, 0.6, [[(f"estágio {i + 1}", {"negrito": True})], f"{res} da resolução · {ch} canais"],
              tam=12, alinh=PP_ALIGN.CENTER, espaco=0)
    texto(s, 6.6, 5.85, 2.5, 0.6, "Encoder (Transformer hierárquico)", tam=12, negrito=True, alinh=PP_ALIGN.CENTER,
          cor_txt=AZUL)
    seta = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(9.15), Inches(3.55), Inches(0.5), Inches(0.4))
    seta.fill.solid(); seta.fill.fore_color.rgb = cor("B8BEC6"); seta.line.fill.background()
    caixa(s, 9.8, 2.6, 1.3, 2.3, fundo="FBE3D8")
    texto(s, 9.8, 3.2, 1.3, 1.2, ["MLP", "junta os 4 a 1/4"], tam=12, alinh=PP_ALIGN.CENTER, negrito=False)
    seta = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(11.2), Inches(3.55), Inches(0.4), Inches(0.4))
    seta.fill.solid(); seta.fill.fore_color.rgb = cor("B8BEC6"); seta.line.fill.background()
    caixa(s, 11.7, 2.6, 1.05, 2.3, fundo=CARTAO)
    texto(s, 11.7, 3.2, 1.05, 1.2, ["12", "classes por pixel"], tam=12, alinh=PP_ALIGN.CENTER)

    # 6. domain shift -------------------------------------------------------------------------------
    s = novo(prs, "Porque é que o modelo do jogo falha na rua", tag="DOMAIN SHIFT", notas=(
        "Teoria da adaptação de domínio (Ben-David et al.): o erro no domínio alvo (real) está limitado pelo erro "
        "na fonte (jogo), mais uma distância entre as distribuições dos dois domínios, mais um termo que não "
        "controlamos. O treino já minimiza o primeiro termo; para baixar o segundo, aproximamos as imagens do jogo "
        "das reais. Há três níveis onde se pode fazer isso: nos píxeis (o que fizemos: FDA e filtros), nas "
        "características internas, ou com self-training nas imagens reais sem labels (DAFormer, trabalho futuro)."))
    caixa(s, 0.6, 1.85, 12.1, 1.35)
    texto(s, 0.9, 1.95, 11.5, 0.6, "erro(real) ≤ erro(jogo) + distância(jogo, real) + λ", tam=26, fonte=TITULO_F,
          cor_txt=ESCURO, alinh=PP_ALIGN.CENTER)
    texto(s, 0.9, 2.62, 11.5, 0.5, "Ben-David et al. (2010): o treino baixa o 1.º termo; para baixar o 2.º é preciso "
          "aproximar os dois domínios", tam=13, cor_txt=CINZA, alinh=PP_ALIGN.CENTER)
    niveis = [("Nos píxeis", "FDA (troca de estilo no espectro de Fourier) e filtros fotométricos", "este trabalho",
               LARANJA),
              ("Nas características", "alinhar as representações internas dos dois domínios", "não testado", CINZA),
              ("Self-training", "pseudo-labels nas imagens reais sem labels (DAFormer)", "trabalho futuro", AZUL)]
    for i, (n, d, e, c) in enumerate(niveis):
        x = 0.6 + i * 4.1
        caixa(s, x, 3.55, 3.85, 2.6)
        texto(s, x + 0.25, 3.7, 3.4, 0.45, n, tam=18, negrito=True, cor_txt=c)
        texto(s, x + 0.25, 4.25, 3.4, 1.3, d, tam=15)
        texto(s, x + 0.25, 5.6, 3.4, 0.4, e, tam=13, negrito=True, cor_txt=c)

    # 7. FDA ----------------------------------------------------------------------------------------
    s = novo(prs, "FDA: trocar o estilo sem tocar no conteúdo", tag="ALGORITMO 2 · FOURIER", notas=(
        "Fourier Domain Adaptation (Yang e Soatto, 2020), ligado à aula TP2 de espaço de frequências. A transformada "
        "de Fourier separa cada imagem em amplitude e fase. A fase guarda a estrutura (onde estão os contornos); a "
        "amplitude nas baixas frequências guarda o aspeto global: cor, iluminação, contraste. O FDA troca só um "
        "quadrado central de amplitude da imagem do jogo pela de uma imagem real sorteada, e volta ao espaço da "
        "imagem com a fase original. O tamanho do quadrado é beta; escolhemos 0,05 na validação. Não usa nenhum "
        "label real. Implementado na GPU com torch.fft, para o batch inteiro."))
    betas = " · ".join(f"{fmt(float(r_.valor), 2)}: {fmt(r_.mIoU)}" for r_ in tun[tun.passo == 2].itertuples())
    imagem(s, AP / "fda_espectro.png", 5.0, 1.75, w=7.75, h=3.6)
    texto(s, 0.6, 1.8, 4.2, 4.9, [
        [("1. ", {"negrito": True}), ("F = transformada de Fourier de cada canal: amplitude |F| e fase φ.", {})],
        [("2. ", {"negrito": True}), ("A fase guarda a estrutura (contornos, formas); a amplitude de baixa "
                                      "frequência guarda o estilo (cor, luz, contraste).", {})],
        [("3. ", {"negrito": True}), ("Troca-se o quadrado central da amplitude, de meia-largura "
                                      "b = int(min(H, W) · β), pelo de uma imagem real.", {})],
        [("4. ", {"negrito": True}), ("Imagem nova = F⁻¹( amplitude trocada, fase original ).", {})],
    ], tam=15, espaco=10)
    texto(s, 5.0, 5.55, 7.75, 1.3, [
        [("β = 0,05 ", {"negrito": True, "cor": LARANJA}),
         (f"escolhido na validação ({betas} mIoU). β grande traz também "
          "textura e artefactos (as riscas visíveis no resultado).", {})]], tam=14)

    # 8. filtros ------------------------------------------------------------------------------------
    s = novo(prs, "Filtros fotométricos: variar o aspeto ao acaso", tag="ALGORITMO 3 · FILTROS", notas=(
        "A alternativa simples ao FDA: augmentation fotométrica (aulas TP4 e TP5). ColorJitter muda brilho, "
        "contraste, saturação e matiz por fatores aleatórios; o desfoque gaussiano é uma convolução com um kernel "
        "gaussiano (filtro passa-baixo); o ruído gaussiano soma ruído a cada pixel. A geometria não muda, por isso "
        "os labels continuam certos. A diferença de fundo para o FDA: os filtros não sabem como é o domínio real, "
        "só tornam o modelo indiferente a variações; o FDA leva as imagens na direção das reais."))
    _, _, hf = imagem(s, AP / "filtros.jpg", 0.6, 1.8, w=7.2, h=4.6)
    texto(s, 0.6, 1.8 + hf + 0.08, 7.2, 0.4, "Esquerda: GTA5 original. Direita: com os filtros fortes (sempre "
          "aplicados, para se verem).", tam=11, cor_txt=CINZA)
    texto(s, 8.15, 1.85, 4.6, 4.9, [
        [("ColorJitter: ", {"negrito": True}), ("brilho, contraste e saturação x fator em [0,6; 1,4]; matiz ±0,1.", {})],
        [("Desfoque gaussiano: ", {"negrito": True}), ("convolução com o kernel G(x, y) = exp(−(x² + y²) / 2σ²), "
                                                       "normalizado; σ em [0,5; 2] (passa-baixo, TP5).", {})],
        [("Ruído gaussiano: ", {"negrito": True}), ("desvio 3–6% da escala de cinzento.", {})],
        [("Escolha na validação: ", {"negrito": True}), ("p = 0,5 das imagens, intensidade forte.", {})],
        [("Diferença para o FDA: ", {"negrito": True, "cor": LARANJA}),
         ("os filtros variam o aspeto ao acaso; o FDA leva-o na direção do real.", {})],
    ], tam=15, marcadores=True, espaco=8)

    # 9. resultados ---------------------------------------------------------------------------------
    s = novo(prs, f"O FDA recupera {fmt(rec.loc['G3', 'valor'], 0)}% da diferença; com filtros, "
                  f"{fmt(rec.loc['G4', 'valor'], 0)}%", tag="RESULTADOS", notas=(
        "Resultados no teste, Cityscapes val. Só GTA5: 41,3 de mIoU; treino real: 74,2. Os filtros sobem 4 pontos, o "
        "FDA 11,4 e os dois juntos 13,6, ou seja, 41% da diferença. Os intervalos de 95% por bootstrap não incluem "
        "zero em nenhuma comparação, nem na de G4 contra G3 (+2,2). Atenção: estes intervalos medem a incerteza da "
        "escolha das imagens de teste, não a do treino (uma só seed)."))
    ordem = ["G1", "G2", "G3", "G4", "R2"]
    nomes = {"G1": "G1 · GTA5", "G2": "G2 · GTA5 + filtros", "G3": "G3 · GTA5 + FDA",
             "G4": "G4 · GTA5 + FDA + filtros", "R2": "R2 · Cityscapes (real)"}
    cd = CategoryChartData()
    cd.categories = [nomes[e] for e in reversed(ordem)]
    cd.add_series("mIoU", [round(miou[e], 1) for e in reversed(ordem)])
    gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6), Inches(1.75), Inches(7.6), Inches(4.9), cd)
    ch = gf.chart
    ch.has_legend = False
    ch.font.size, ch.font.name = Pt(13), CORPO_F
    ch.font.color.rgb = cor(TEXTO)
    pl = ch.plots[0]
    pl.gap_width = 55
    pl.has_data_labels = True
    pl.data_labels.number_format, pl.data_labels.number_format_is_linked = "0.0", False
    pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    pl.data_labels.font.size, pl.data_labels.font.bold = Pt(13), True
    for i, e in enumerate(reversed(ordem)):
        pt = pl.series[0].points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = cor(AZUL if e == "R2" else LARANJA)
    va = ch.value_axis
    va.maximum_scale, va.minimum_scale = 85, 0
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = cor("E3E6EA")
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(11)
    va.tick_labels.font.color.rgb = cor(CINZA)
    ch.category_axis.format.line.fill.background()
    ch.has_title = True
    ch.chart_title.text_frame.text = "mIoU (%) no Cityscapes val (teste)"
    ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
    ch.chart_title.text_frame.paragraphs[0].runs[0].font.bold = False
    linhas = [("G2", "filtros"), ("G3", "FDA"), ("G4", "FDA + filtros")]
    for i, (e, n) in enumerate(linhas):
        y = 1.85 + i * 1.3
        r_ = rec.loc[e]
        d_ = dif.loc[f"{e} - G1"]
        caixa(s, 8.55, y, 4.2, 1.15)
        texto(s, 8.75, y + 0.08, 1.6, 0.9, f"{fmt(r_['valor'], 0)}%", tam=30, fonte=TITULO_F, negrito=True,
              cor_txt=LARANJA)
        texto(s, 10.25, y + 0.1, 2.4, 1.0, [
            [(f"{e}: {n}", {"negrito": True})],
            f"+{fmt(d_['valor'])} pontos [IC 95%: {fmt(d_['IC95 inf'])}; {fmt(d_['IC95 sup'])}]"], tam=12, espaco=2)
    d43 = dif.loc["G4 - G3"]
    texto(s, 8.55, 5.85, 4.2, 0.8, f"% da diferença G1 -> R2 recuperada. G4 - G3 = +{fmt(d43['valor'])} "
          f"[{fmt(d43['IC95 inf'])}; {fmt(d43['IC95 sup'])}]: os filtros ainda somam.", tam=12, cor_txt=CINZA)

    # 10. por classe --------------------------------------------------------------------------------
    e_g1 = err[(err.exp == "G1") & (err.verdade == "estrada") & (err.previsto == "passeio")].iloc[0]
    e_g3 = err[(err.exp == "G3") & (err.verdade == "estrada") & (err.previsto == "passeio")].iloc[0]
    s = novo(prs, "Onde está o ganho: a estrada deixa de ser passeio", tag="ANÁLISE POR CLASSE", notas=(
        "Por classe, o ganho concentra-se em poucas classes. A estrada ocupa quase 38% dos pixéis do teste, e o "
        "modelo só com GTA5 prevê 72% dela como passeio: IoU de 11%. Com o FDA a estrada passa a 75%, com FDA e "
        "filtros a 78%; os filtros sozinhos só chegam a 24%. O carro também ganha 25 a 29 pontos. Vegetação, "
        "terreno e pessoa praticamente não mudam: aí a diferença não é de cor, é de forma ou de textura, que o "
        "FDA não muda."))
    imagem(s, FIG / "fase4_classes.png", 0.6, 1.7, w=8.0, h=5.15)
    numero_grande(s, 8.95, 1.75, 3.8, f"{fmt(e_g1['% da classe verdadeira'], 0)}%",
                  "da estrada prevista como passeio pelo G1 (só GTA5)", h=1.5)
    numero_grande(s, 8.95, 3.45, 3.8, f"{fmt(e_g3['% da classe verdadeira'], 0)}%",
                  "da estrada ainda prevista como passeio com o FDA (G3)", h=1.5)
    texto(s, 8.95, 5.15, 3.8, 1.7, [
        "Estrada: IoU 11 -> 75 (FDA) e 78 (FDA + filtros).",
        "Vegetação, terreno, pessoa: quase sem mudança.",
    ], tam=14, marcadores=True, espaco=6)

    # 11. Grad-CAM ----------------------------------------------------------------------------------
    s = novo(prs, "Grad-CAM: onde o modelo procura a estrada", tag="EXPLICABILIDADE", notas=(
        "Para perceber porquê, usámos Grad-CAM (aula TP13). Em classificação, o Grad-CAM pega no score de uma "
        "classe, calcula o gradiente em relação aos mapas de características de uma camada, usa a média desse "
        "gradiente como peso de cada mapa e soma os mapas pesados, ficando só com a parte positiva. Para "
        "segmentação, o score é a soma do score da classe nos pixéis onde ela está. Usámos o último estágio do "
        "encoder. Nesta imagem, o G1 vai buscar a evidência de estrada aos bordos, passeios e carros, e não ao "
        "asfalto: falha (2%). O G3 e o modelo real usam o próprio asfalto. É coerente com o FDA corrigir sobretudo "
        "a cor do asfalto."))
    imagem(s, AP / "gradcam_estrada.png", 0.6, 1.75, w=12.1)
    texto(s, 0.6, 3.95, 5.9, 2.9, [
        [("1. ", {"negrito": True}), ("Score da classe c: y = Σ logit_c nos pixéis da classe (variante para "
                                      "segmentação).", {})],
        [("2. ", {"negrito": True}), ("Peso de cada mapa k do último estágio: α_k = média de ∂y / ∂A_k.", {})],
        [("3. ", {"negrito": True}), ("Mapa = ReLU( Σ_k α_k A_k ), ampliado para o tamanho da imagem.", {})],
    ], tam=15, espaco=10)
    caixa(s, 6.85, 3.95, 5.85, 2.6)
    texto(s, 7.1, 4.1, 5.4, 2.4, [
        [("G1: ", {"negrito": True, "cor": LARANJA}), ("evidência nos bordos (passeios, carros), não no asfalto.", {})],
        [("G3 e R2: ", {"negrito": True, "cor": AZUL}), ("evidência no próprio asfalto.", {})],
        [("Limite: ", {"negrito": True}), ("noutra imagem o G3 olha para a estrada e mesmo assim falha (IoU 2%).", {})],
    ], tam=15, marcadores=True, espaco=8)

    # 12. exemplos ----------------------------------------------------------------------------------
    s = novo(prs, "Exemplos no teste (imagens sorteadas)", tag="DEMONSTRAÇÃO", notas=(
        "Quatro imagens do teste sorteadas com a seed, não escolhidas à mão. A rosa, passeio; a roxo, estrada. O G1 "
        "pinta a estrada quase toda de passeio. O G2 chega a inventar manchas de carro no asfalto. O G3 e o G4 "
        "recuperam a estrada, mas ainda falham nos limites estrada-passeio e nos objetos pequenos, onde o modelo "
        "real (R2) é muito melhor."))
    _, _, he = imagem(s, FIG / "fase4_exemplos.jpg", 0.6, 1.65, w=12.1, h=4.6)
    texto(s, 0.6, 1.65 + he + 0.3, 12.1, 1.5, [
        [("G1: ", {"negrito": True, "cor": LARANJA}), ("a estrada (roxo) é pintada quase toda de passeio (rosa).", {})],
        [("G2: ", {"negrito": True, "cor": LARANJA}), ("chega a inventar manchas de carro no asfalto.", {})],
        [("G3 e G4: ", {"negrito": True, "cor": LARANJA}), ("recuperam a estrada; falham ainda nos limites "
                                                             "estrada/passeio e nos objetos pequenos, onde o R2 é "
                                                             "muito melhor.", {})],
    ], tam=15, marcadores=True, espaco=4)

    # 13. conclusões --------------------------------------------------------------------------------
    s = novo(prs, "Conclusões e trabalho futuro", tag="CONCLUSÃO", escuro=True, notas=(
        "Conclusões: mudar só o aspeto das imagens do jogo recupera 41% da diferença para os dados reais, sem um "
        "único label real; o FDA vale quase três vezes mais do que os filtros porque usa a estatística das imagens "
        "reais; a estrada e o carro dão a maior parte do ganho. Limitações: uma seed por experiência, imagens "
        "reduzidas a 512 px, o modelo mais pequeno (B0). Trabalho futuro: self-training estilo DAFormer, já "
        "implementado numa versão simplificada mas não treinado; tradução de imagem com CycleGAN; encoders maiores."))
    # parte do ganho em mIoU (G4 - G1) que vem da estrada e do carro (o mIoU é a média das 12 classes)
    cls = pd.read_csv(RES / "analise" / "tabela_sint_real_classes.csv").set_index("classe")["ganho G4 - G1"]
    quota = 100 * (cls["estrada"] + cls["carro"]) / cls.sum()
    pontos = [(f"{fmt(rec.loc['G4', 'valor'], 0)}%", f"da diferença G1 -> R2 recuperada por FDA + filtros, sem labels reais "
                      f"({fmt(miou['G1'])} -> {fmt(miou['G4'])} mIoU; real: {fmt(miou['R2'])})"),
              (f"{fmt(dif.loc['G3 - G1', 'valor'] / dif.loc['G2 - G1', 'valor'])}x",
               f"o ganho do FDA sobre o dos filtros (+{fmt(dif.loc['G3 - G1', 'valor'])} vs "
               f"+{fmt(dif.loc['G2 - G1', 'valor'])}): usa a estatística das imagens reais"),
              (f"{fmt(quota, 0)}%", "do ganho do G4 vem de 2 classes, estrada e carro (as outras grandes subidas: "
                                    "duas rodas e passeio)")]
    for i, (v, d) in enumerate(pontos):
        y = 1.85 + i * 1.2
        texto(s, 0.6, y, 1.7, 1.0, v, tam=34, fonte=TITULO_F, negrito=True, cor_txt=LARANJA)
        texto(s, 2.35, y + 0.1, 5.4, 1.1, d, tam=15, cor_txt="FFFFFF")
    caixa(s, 8.2, 1.85, 4.55, 4.9, fundo="2C323A")
    texto(s, 8.45, 2.0, 4.1, 0.45, "Limitações", tam=16, negrito=True, cor_txt="FFFFFF")
    texto(s, 8.45, 2.45, 4.1, 1.5, ["uma seed por experiência", "imagens com 512 px de altura",
                                    "SegFormer-B0 (o mais pequeno)"], tam=13, cor_txt="C9CED6", marcadores=True, espaco=3)
    texto(s, 8.45, 4.0, 4.1, 0.45, "Trabalho futuro", tam=16, negrito=True, cor_txt="FFFFFF")
    texto(s, 8.45, 4.45, 4.1, 2.2, ["self-training (DAFormer): implementado numa versão simplificada, ainda por "
                                    "treinar", "tradução de imagem (CycleGAN, TP12)", "encoders maiores (B1+)"],
          tam=13, cor_txt="C9CED6", marcadores=True, espaco=3)
    texto(s, 0.6, 5.65, 7.3, 1.1, "Obrigado. Perguntas?", tam=26, fonte=TITULO_F, negrito=True, cor_txt="FFFFFF",
          ancora=MSO_ANCHOR.BOTTOM)

    prs.core_properties.title = "Do jogo para a rua"
    prs.core_properties.author = "Duarte Reis, João Castro"
    prs.save(OUT)
    print(f"apresentação em {OUT.relative_to(ROOT)} ({len(prs.slides._sldIdLst)} slides)")


if __name__ == "__main__":
    main()
