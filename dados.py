"""Dataset, split fixo e aumentos de dados.

    python dados.py              mostra o resumo do split
    python dados.py --recriar    gera o splits.csv de novo (combine com a dupla antes!)

No treino:
    from dados import criar_loader, pesos_classes
    loader = criar_loader("treino", tamanho=224, batch=32)
    for imagem, estresse, severidade in loader: ...
"""
import argparse
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

RAIZ = Path(__file__).parent
PASTA_FOTOS = RAIZ / "dataset" / "leaf"
ROTULOS = RAIZ / "dataset" / "dataset.csv"
SPLITS = RAIZ / "splits.csv"

# A posição na lista é o rótulo numérico (0 a 4).
ESTRESSES = ["saudável", "bicho-mineiro", "ferrugem", "phoma", "cercosporiose"]
SEVERIDADES = ["saudável", "muito baixa", "baixa", "alta", "muito alta"]

# Mesma folha fotografada duas vezes: as duas fotos precisam ficar no mesmo split.
FOLHAS_REPETIDAS = {1022: 813, 1356: 1352, 759: 758, 764: 760, 471: 469}


def criar_splits(semente=42):
    """Divide em 70/15/15, estratificando por estresse e severidade ao mesmo tempo."""
    df = pd.read_csv(ROTULOS).rename(columns={"predominant_stress": "estresse", "severity": "severidade"})
    df = df[["id", "estresse", "severidade"]]
    unicas = df[~df["id"].isin(FOLHAS_REPETIDAS)]

    # Combinações raras (ex.: cercosporiose muito alta tem 1 foto) se juntam ao nível de baixo.
    nivel = unicas["severidade"].copy()
    for n in (4, 3, 2):
        tamanho_grupo = nivel.groupby([unicas["estresse"], nivel]).transform("size")
        nivel[(nivel == n) & (tamanho_grupo < 10)] = n - 1
    grupo = unicas["estresse"] * 10 + nivel

    treino, resto = train_test_split(unicas["id"], test_size=0.30, stratify=grupo, random_state=semente)
    val, teste = train_test_split(resto, test_size=0.50, stratify=grupo[resto.index], random_state=semente)

    split = {i: nome for nome, ids in [("treino", treino), ("val", val), ("teste", teste)] for i in ids}
    df["split"] = [split[FOLHAS_REPETIDAS.get(i, i)] for i in df["id"]]
    df.to_csv(SPLITS, index=False)
    return df


def ler_split(nome):
    df = pd.read_csv(SPLITS)
    return df[df["split"] == nome].reset_index(drop=True)


def ler_foto(id_foto):
    """Devolve a foto como array RGB uint8 (altura, largura, 3)."""
    caminho = PASTA_FOTOS / f"{id_foto}.jpg"
    if not caminho.exists():
        raise FileNotFoundError(f"{caminho} não existe. Rode antes: python baixar_dados.py")
    with Image.open(caminho) as foto:
        return np.array(ImageOps.exif_transpose(foto).convert("RGB"))


def mascara_folha(imagem):
    """Separa a folha do fundo claro do dataset. Não serve para fotos de campo."""
    saturacao = cv2.GaussianBlur(cv2.cvtColor(imagem, cv2.COLOR_RGB2HSV)[..., 1], (5, 5), 0)
    _, mascara = cv2.threshold(saturacao, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    folha = np.zeros_like(mascara)
    if contornos:
        cv2.drawContours(folha, [max(contornos, key=cv2.contourArea)], -1, 255, cv2.FILLED)
    return folha > 0


def trocar_fundo(imagem, rng):
    """Troca o fundo claro por uma textura com cor de terra, palha ou mato."""
    cores = [(110, 75, 50), (150, 125, 85), (70, 95, 50)]
    cor = np.array(cores[rng.integers(len(cores))], dtype=np.float32)
    altura, largura = imagem.shape[:2]
    fundo = np.full((altura, largura, 3), cor, dtype=np.float32)
    for grade, forca in [(8, 25), (64, 20)]:  # manchas grandes + grãos pequenos
        ruido = rng.normal(0, forca, (grade, grade)).astype(np.float32)
        fundo += cv2.resize(ruido, (largura, altura), interpolation=cv2.INTER_LINEAR)[..., None]
    fundo = fundo.clip(0, 255).astype(np.uint8)
    return np.where(mascara_folha(imagem)[..., None], imagem, fundo)


class TrocaFundo(A.ImageOnlyTransform):
    def apply(self, img, **params):
        return trocar_fundo(img, self.random_generator)


def transformacoes(tamanho=224, treino=False):
    """Use treino=False na validação, no teste e dentro do prever()."""
    aumentos = [
        TrocaFundo(p=0.3),
        A.RandomRotate90(p=0.5),  # antes do Resize: cobre foto em pé e deitada
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=20, border_mode=cv2.BORDER_REFLECT_101, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
    ]
    return A.Compose([
        *(aumentos if treino else []),
        A.Resize(tamanho, tamanho, interpolation=cv2.INTER_AREA),
        A.Normalize(),  # média e desvio do ImageNet
        ToTensorV2(),
    ])


class FolhasCafe(Dataset):
    """Cada item é (imagem 3xHxW, estresse 0-4, severidade 0-4)."""

    def __init__(self, split, tamanho=224, aumentar=False):
        self.df = ler_split(split)
        self.transformar = transformacoes(tamanho, treino=aumentar)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        linha = self.df.iloc[i]
        imagem = self.transformar(image=ler_foto(linha["id"]))["image"]
        return imagem, torch.tensor(int(linha["estresse"])), torch.tensor(int(linha["severidade"]))


def criar_loader(split, tamanho=224, batch=32, workers=0):
    """Só o treino é embaralhado e recebe aumentos. No Colab, use workers=2."""
    treino = split == "treino"
    return DataLoader(FolhasCafe(split, tamanho, aumentar=treino), batch_size=batch, shuffle=treino, num_workers=workers)


def pesos_classes(coluna):
    """Pesos para a perda, contra o desbalanceamento. coluna: 'estresse' ou 'severidade'."""
    contagem = np.bincount(ler_split("treino")[coluna], minlength=5)
    return torch.tensor(contagem.sum() / (5 * contagem), dtype=torch.float32)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--recriar", action="store_true")
    if args.parse_args().recriar:
        criar_splits()
    df = pd.read_csv(SPLITS)
    for coluna, nomes in [("estresse", ESTRESSES), ("severidade", SEVERIDADES)]:
        tabela = pd.crosstab(df[coluna], df["split"], margins=True, margins_name="total")
        print(tabela.rename(index=dict(enumerate(nomes)))[["treino", "val", "teste", "total"]], "\n")
