"""Fase 4: afinação dos hiperparâmetros, um de cada vez, na VALIDAÇÃO (cityscapes_valsplit).

Uso:  python src/tuning.py            (os 3 passos seguidos: 10 treinos de 10 000 iterações, ~7 h)
      python src/tuning.py --passo 2   (só até ao passo 2; os passos anteriores têm de estar feitos)
      (normalmente corre-se por etapas com src/fase4.py afinar1 / afinar2 / afinar3)

O teste final (cityscapes_val) nunca é usado para escolher nada.
  Passo 1: lr do encoder em G1 (só GTA5): 3e-5, 6e-5, 1.2e-4 (o descodificador usa sempre 10x)
  Passo 2: beta do FDA em G3, com a melhor lr: 0.01, 0.05, 0.09
  Passo 3: filtros em G2, com a melhor lr: p em {0.5, 0.8} x intensidade em {suave, forte}
Critério: mIoU em cityscapes_valsplit. O valor novo só substitui o atual (o do base.yaml) se
for melhor por pelo menos 0,5 pontos (diferenças menores podem ser só ruído do treino).
Todos os treinos com a mesma seed e 10 000 iterações (a escala de tempo do treino final é 40 000).

Saídas:
  results/tuning.csv     passo, parâmetro, valor, mIoU, tempo (min), nome do treino
  configs/final.yaml     valores escolhidos (usados por R2 e G1–G4)
Treinos já feitos são saltados e treinos interrompidos continuam (como fase2.py).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch
import yaml

import evaluate
from dataset import CFG, ROOT

SRC = Path(__file__).resolve().parent
OUT = ROOT / "results" / "tuning.csv"
FINAL = ROOT / "configs" / "final.yaml"
ITERS = 10000
MIN_GANHO = 0.5                                             # pontos de mIoU para mudar o valor atual

# (passo, experiência, parâmetro(s), valores a testar)
PASSOS = [
    (1, "G1", ("lr",), [(3e-5,), (6e-5,), (1.2e-4,)]),
    (2, "G3", ("fda_beta",), [(0.01,), (0.05,), (0.09,)]),
    (3, "G2", ("photo_p", "photo_strength"), [(0.5, "suave"), (0.5, "forte"), (0.8, "suave"), (0.8, "forte")]),
]
OPCAO = {"lr": "--lr", "fda_beta": "--fda-beta", "photo_p": "--photo-p",
         "photo_strength": "--photo-strength", "encoder": "--encoder"}


def treina_e_avalia(exp, nome, hp, device):
    """Treina (se ainda não existir o checkpoint) e devolve (mIoU na validação, tempo em minutos)."""
    if not (ROOT / "checkpoints" / f"{nome}.pt").exists():
        cmd = [sys.executable, str(SRC / "train.py"), "--exp", exp, "--iters", str(ITERS), "--name", nome]
        for k, v in hp.items():                             # TODOS os valores explícitos (não depende do final.yaml)
            cmd += [OPCAO[k], str(v)]
        subprocess.run(cmd, check=True)
    linha = evaluate.evaluate(nome, device, sets=["cityscapes_valsplit"], save_confusion=False)[0]
    torch.cuda.empty_cache()                                # liberta a GPU para o treino seguinte
    info = json.loads((ROOT / "checkpoints" / f"{nome}.json").read_text(encoding="utf-8"))
    return linha["mIoU"], round(info.get("s_por_iteracao", float("nan")) * ITERS / 60, 1)


def nome_treino(passo, params, valor):
    return f"tune{passo}_" + "_".join(f"{p}{v}" for p, v in zip(params, valor))


def main(ate=len(PASSOS)):
    """Corre os passos 1..ate. Os passos antes de 'ate' têm de estar completos em tuning.csv
    (só se lê o resultado deles); o configs/final.yaml só é escrito depois do último passo."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # valores atuais = os do base.yaml
    escolha = {"lr": CFG["train"]["lr"], "fda_beta": CFG["fda"]["beta"], "photo_p": CFG["photo_aug"]["p"],
               "photo_strength": CFG["photo_aug"]["strength"], "encoder": CFG["model"]["encoder"]}
    feitos = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["nome"])

    for passo, exp, params, valores in PASSOS[:ate]:
        resultados = {}
        for valor in valores:
            nome = nome_treino(passo, params, valor)
            if passo < ate and nome not in set(feitos["nome"]):
                raise SystemExit(f"o passo {passo} da afinação ainda não está completo: corre-o primeiro "
                                 f"(python src/fase4.py afinar{passo})")
            if nome in set(feitos["nome"]):
                resultados[valor] = feitos.set_index("nome").loc[nome, "mIoU"]
                print(f"[ok] {nome}: mIoU {resultados[valor]}")
                continue
            hp = {**escolha, **dict(zip(params, valor))}
            miou, tempo = treina_e_avalia(exp, nome, hp, device)
            resultados[valor] = miou
            linha = {"passo": passo, "experiencia": exp, "parametro": "+".join(params),
                     "valor": " ".join(map(str, valor)), "mIoU": miou, "tempo_min": tempo, "nome": nome}
            feitos = pd.concat([feitos, pd.DataFrame([linha])], ignore_index=True)
            feitos.to_csv(OUT, index=False)
            print(f"{nome}: mIoU {miou} na validação")

        # escolha: o melhor, mas só se ganhar ao valor atual por pelo menos MIN_GANHO
        atual = tuple(escolha[p] for p in params)
        melhor = max(resultados, key=resultados.get)
        if resultados[melhor] - resultados[atual] >= MIN_GANHO:
            escolha.update(dict(zip(params, melhor)))
        print(f"passo {passo} ({'+'.join(params)}): atual {atual} {resultados[atual]}, melhor {melhor} "
              f"{resultados[melhor]} -> fica {tuple(escolha[p] for p in params)}")

    if ate < len(PASSOS):
        print(f"passo {ate} concluído; falta(m) o(s) passo(s) {ate + 1}–{len(PASSOS)}")
        return
    FINAL.write_text("# Valores escolhidos por src/tuning.py (validação: cityscapes_valsplit). Usados por R2, G1–G4.\n"
                     + yaml.safe_dump(escolha, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"valores finais em {FINAL.relative_to(ROOT)}: {escolha}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--passo", type=int, choices=range(1, len(PASSOS) + 1), default=len(PASSOS),
                    help="corre até este passo (por omissão: todos)")
    main(ap.parse_args().passo)
