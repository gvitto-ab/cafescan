"""Grad-CAM: onde a CNN olhou para decidir o estresse.

    python gradcam.py                  figura com 2 folhas de cada classe da validação
    python gradcam.py --split teste    (só no final, com o modelo já escolhido)

A figura vai para resultados/gradcam_<split>.png.
"""
import argparse

import cv2
import numpy as np
import torch


def grad_cam(modelo, imagem, classe=None):
    """Grad-CAM da cabeça de estresse para uma foto.

    imagem: tensor (3, H, W) já normalizado, no mesmo dispositivo do modelo.
    classe: estresse a explicar; None explica o estresse previsto.
    Devolve (heatmap h x w de 0 a 1, logits de estresse, logits de severidade).
    """
    # O gradiente da saída em relação ao mapa só depende das cabeças (pooling + linear),
    # então o backbone roda sem grafo e o Grad-CAM custa quase nada além da previsão.
    with torch.no_grad():
        mapa = modelo.mapa(imagem[None])
    mapa = mapa.float().requires_grad_()
    with torch.enable_grad():
        estresse, severidade = modelo.cabecas(mapa)
        classe = int(estresse[0].argmax()) if classe is None else classe
        (gradiente,) = torch.autograd.grad(estresse[0, classe], mapa)

    pesos = gradiente[0].mean(dim=(1, 2))                       # importância de cada canal
    cam = torch.relu((pesos[:, None, None] * mapa[0].detach()).sum(0))
    maximo = cam.max()
    cam = cam / maximo if maximo > 0 else torch.zeros_like(cam)
    return cam.cpu().numpy(), estresse[0].detach(), severidade[0].detach()


def figura(split="val", por_classe=2):
    from matplotlib.figure import Figure

    from avaliacao import RESULTADOS
    from dados import ESTRESSES, ler_foto, ler_split
    from inferencia import prever

    df = ler_split(split)
    exemplos = df.groupby("estresse").head(por_classe).sort_values("estresse")
    fig = Figure(figsize=(4 * por_classe, 2.4 * len(ESTRESSES)), layout="constrained")
    eixos = fig.subplots(len(ESTRESSES), por_classe, squeeze=False).ravel()
    for eixo, linha in zip(eixos, exemplos.itertuples()):
        foto = ler_foto(linha.id)
        saida = prever(foto)
        altura, largura = foto.shape[:2]
        previsto = int(np.argmax(saida["probs_estresse"]))
        eixo.imshow(foto)
        eixo.imshow(cv2.resize(saida["heatmap"], (largura, altura)), cmap="jet", alpha=0.4, vmin=0, vmax=1)
        eixo.set_title(f"real: {ESTRESSES[linha.estresse]} | previsto: {ESTRESSES[previsto]} "
                       f"({saida['probs_estresse'][previsto]:.2f})", fontsize=9)
        eixo.axis("off")
    RESULTADOS.mkdir(exist_ok=True)
    caminho = RESULTADOS / f"gradcam_{split}.png"
    fig.savefig(caminho, dpi=120)
    print(f"Figura salva em {caminho}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "teste"], default="val")
    figura(parser.parse_args().split)
