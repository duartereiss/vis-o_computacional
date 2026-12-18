"""Fase 1 completa com um só comando: download -> conversão/splits -> exemplos visuais.

Uso:  python src/fase1.py
(Cityscapes e ACDC têm de estar já em data/raw/, ver README.)
"""
import download_data
import prepare_data
import show_samples

if __name__ == "__main__":
    download_data.main()
    prepare_data.main()
    show_samples.main()
