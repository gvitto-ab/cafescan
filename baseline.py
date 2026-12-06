"""Baselines: classe majoritária e HSV + LBP + Random Forest.

    python baseline.py    treina, avalia na validação e salva em modelos/baseline.joblib
"""
from functools import lru_cache

import cv2
import joblib
import numpy as np
from skimage.feature import local_binary_pattern
from sklearn.ensemble import RandomForestClassifier

from avaliacao import avaliar, mostrar, salvar
from dados import RAIZ, ler_foto, ler_split

MODELO = RAIZ / "modelos" / "baseline.joblib"


def extrair_atributos(imagem):
    """Histograma de cor (HSV) + histograma de textura (LBP)."""
    imagem = cv2.resize(imagem, (512, 256), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(imagem, cv2.COLOR_RGB2HSV)
    partes = [np.histogram(hsv[..., c], bins=32, range=(0, limite))[0] for c, limite in enumerate([180, 256, 256])]
    cinza = cv2.cvtColor(imagem, cv2.COLOR_RGB2GRAY)
    for raio in (1, 3):
        lbp = local_binary_pattern(cinza, P=8, R=raio, method="uniform")
        partes.append(np.histogram(lbp, bins=10, range=(0, 10))[0])
    return np.concatenate(partes) / cinza.size


def atributos_do_split(df):
    return np.array([extrair_atributos(ler_foto(i)) for i in df["id"]])


@lru_cache(maxsize=1)
def _carregar():
    if not MODELO.exists():
        raise FileNotFoundError("Baseline ainda não treinado. Rode antes: python baseline.py")
    return joblib.load(MODELO)


def prever(imagem):
    """Mesmo formato do prever() da CNN, mas sem mapa de calor."""
    x = extrair_atributos(imagem)[None]
    florestas = _carregar()
    return {
        "probs_estresse": florestas["estresse"].predict_proba(x)[0],
        "probs_severidade": florestas["severidade"].predict_proba(x)[0],
        "heatmap": None,
    }


if __name__ == "__main__":
    treino, val = ler_split("treino"), ler_split("val")

    maioria = {c: np.full(len(val), treino[c].mode()[0]) for c in ("estresse", "severidade")}
    resultado = avaliar(val["estresse"], maioria["estresse"], val["severidade"], maioria["severidade"])
    mostrar("Classe majoritária (val)", resultado)
    salvar("majoritaria_val", resultado)

    print("\nExtraindo atributos e treinando o Random Forest...")
    x_treino, x_val = atributos_do_split(treino), atributos_do_split(val)
    florestas = {
        c: RandomForestClassifier(500, class_weight="balanced", min_samples_leaf=2, random_state=42, n_jobs=-1)
        .fit(x_treino, treino[c])
        for c in ("estresse", "severidade")
    }
    for floresta in florestas.values():
        floresta.n_jobs = 1  # mais rápido para prever uma foto por vez
    MODELO.parent.mkdir(exist_ok=True)
    joblib.dump(florestas, MODELO, compress=3)

    resultado = avaliar(
        val["estresse"], florestas["estresse"].predict(x_val),
        val["severidade"], florestas["severidade"].predict(x_val),
    )
    mostrar("HSV + LBP + Random Forest (val)", resultado)
    salvar("baseline_val", resultado)
