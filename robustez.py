"""Mede quanto o modelo piora com fotos mais difíceis.

    python robustez.py --modelo baseline
    python robustez.py --modelo cnn --split teste
"""
import argparse

import cv2
import numpy as np
import pandas as pd

from avaliacao import MODULOS, RESULTADOS, carregar_prever, prever_split
from dados import ler_split, trocar_fundo


def brilho(fator):
    return lambda foto: cv2.convertScaleAbs(foto, alpha=fator)


def desfoque(sigma):
    return lambda foto: cv2.GaussianBlur(foto, (0, 0), sigma)


def fundo_de_campo():
    rng = np.random.default_rng(42)
    return lambda foto: trocar_fundo(foto, rng)


CONDICOES = {
    "original": None,
    "escura (brilho x0,5)": brilho(0.5),
    "clara (brilho x1,5)": brilho(1.5),
    "desfoque leve": desfoque(1),
    "desfoque forte": desfoque(3),
    "fundo de campo": fundo_de_campo(),
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", choices=MODULOS, default="cnn")
    parser.add_argument("--split", choices=["val", "teste"], default="val")
    args = parser.parse_args()

    prever, df = carregar_prever(args.modelo), ler_split(args.split)
    linhas = []
    for nome, alterar in CONDICOES.items():
        print(f"Avaliando: {nome}")
        r = prever_split(prever, df, alterar)
        linhas.append({"condicao": nome, "f1_macro": r["f1_macro"], "qwk_severidade": r["qwk_severidade"]})

    tabela = pd.DataFrame(linhas)
    tabela["queda_f1"] = tabela["f1_macro"][0] - tabela["f1_macro"]
    RESULTADOS.mkdir(exist_ok=True)
    tabela.round(3).to_csv(RESULTADOS / f"robustez_{args.modelo}_{args.split}.csv", index=False)
    print("\n" + tabela.round(3).to_string(index=False))
