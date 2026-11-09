"""Fase 2 completa com um só comando: treina as 9 experiências e avalia todos os modelos.

Uso:  python src/fase2.py

Experiências já treinadas (checkpoints/<exp>.pt existe) são saltadas; um treino interrompido
continua do último checkpoint intermédio. Por isso pode correr-se outra vez sem perder trabalho.
Tempo medido na RTX 2060 SUPER: ~70 min por experiência (S4 e M4, com FDA, 2,5-3 h); ~14 h no total.
Ordem: R, depois as do VIPER e por fim as do GTA5 (ver train.py para o que é cada uma).
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(__file__).resolve().parent
EXPS = ["R", "S2", "S3", "S1", "S4", "M2", "M3", "M1", "M4"]

if __name__ == "__main__":
    for exp in EXPS:
        if (ROOT / "checkpoints" / f"{exp}.pt").exists():
            print(f"[ok] {exp} já treinada")
            continue
        # cada treino num processo próprio: a memória da GPU é libertada entre experiências
        subprocess.run([sys.executable, str(SRC / "train.py"), "--exp", exp], check=True)
    subprocess.run([sys.executable, str(SRC / "evaluate.py"), *EXPS], check=True)
