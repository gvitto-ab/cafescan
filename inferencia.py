"""Previsão da CNN para o app e a avaliação (função prever) e medição de tamanho e latência.

    python inferencia.py    mede o modelo escolhido em CPU e compara com as metas do canvas

O modelo usado é modelos/cnn.pt, escolhido com: python treino.py --escolher
"""
import json
import statistics
import time
from functools import lru_cache

import numpy as np
import torch

from dados import RAIZ, ler_foto, ler_split, transformacoes
from gradcam import grad_cam
from modelo import CafeScanNet

CHECKPOINT = RAIZ / "modelos" / "cnn.pt"
META_MB = 30
META_SEGUNDOS = 1.0


@lru_cache(maxsize=None)
def carregar(dispositivo=None):
    """Devolve (modelo, transformação, dispositivo). Sem dispositivo, usa a GPU se houver."""
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"{CHECKPOINT} não existe. Treine e escolha antes: python treino.py --escolher")
    pacote = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    config = pacote["config"]
    modelo = CafeScanNet(config["backbone"], pretrained=False)
    modelo.load_state_dict(pacote["estado"])
    dispositivo = dispositivo or ("cuda" if torch.cuda.is_available() else "cpu")
    return modelo.to(dispositivo).eval(), transformacoes(config["tamanho"]), dispositivo


def prever(imagem, dispositivo=None):
    """imagem: array RGB uint8 (altura, largura, 3). Mesmo formato do prever() do baseline."""
    modelo, transformar, dispositivo = carregar(dispositivo)
    tensor = transformar(image=imagem)["image"].to(dispositivo)
    heatmap, estresse, severidade = grad_cam(modelo, tensor)
    return {
        "probs_estresse": torch.softmax(estresse.float(), 0).cpu().numpy(),
        "probs_severidade": torch.softmax(severidade.float(), 0).cpu().numpy(),
        "heatmap": heatmap,
    }


def medir(repeticoes=30):
    """Tamanho do arquivo e latência de ponta a ponta (pré-processamento + rede + softmax + Grad-CAM) em CPU."""
    modelo, _, _ = carregar("cpu")
    fotos = [ler_foto(i) for i in ler_split("val")["id"][:repeticoes]]
    for foto in fotos[:3]:  # aquecimento
        prever(foto, "cpu")
    tempos = []
    for foto in fotos:
        inicio = time.perf_counter()
        prever(foto, "cpu")
        tempos.append(time.perf_counter() - inicio)

    parametros = sum(p.numel() for p in modelo.parameters())
    resultado = {
        "parametros_milhoes": parametros / 1e6,
        "arquivo_mb": CHECKPOINT.stat().st_size / 1e6,
        "pesos_fp16_mb": parametros * 2 / 1e6,
        "latencia_mediana_s": statistics.median(tempos),
        "latencia_p95_s": float(np.percentile(tempos, 95)),
        "threads_cpu": torch.get_num_threads(),
    }
    print(f"Parâmetros: {resultado['parametros_milhoes']:.1f} milhões")
    print(f"Arquivo: {resultado['arquivo_mb']:.0f} MB em float32, {resultado['pesos_fp16_mb']:.0f} MB em float16 "
          f"(meta: até {META_MB} MB: {'ok' if resultado['arquivo_mb'] <= META_MB else 'acima da meta'})")
    print(f"Latência em CPU ({resultado['threads_cpu']} threads): mediana {resultado['latencia_mediana_s']:.3f} s, "
          f"p95 {resultado['latencia_p95_s']:.3f} s "
          f"(meta: até {META_SEGUNDOS:.0f} s: {'ok' if resultado['latencia_p95_s'] <= META_SEGUNDOS else 'acima da meta'})")
    pasta = RAIZ / "resultados"
    pasta.mkdir(exist_ok=True)
    (pasta / "inferencia_cpu.json").write_text(json.dumps(resultado, indent=2), encoding="utf-8")


if __name__ == "__main__":
    medir()
