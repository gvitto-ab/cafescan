"""Métricas do projeto e comparação com as metas do canvas.

    python avaliacao.py --modelo baseline
    python avaliacao.py --modelo cnn                  (usa o prever() de inferencia.py)
    python avaliacao.py --modelo cnn --split teste    (só no final, com o modelo já escolhido)
"""
import argparse
import importlib
import json

import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, recall_score

from dados import ESTRESSES, RAIZ, SEVERIDADES, ler_foto, ler_split

RESULTADOS = RAIZ / "resultados"
CLASSES = range(5)
METAS = {"f1_macro": 0.90, "recall_min_doencas": 0.85, "qwk_severidade": 0.85, "acuracia_severidade": 0.80}
MODULOS = {"cnn": "inferencia", "baseline": "baseline"}


def carregar_prever(modelo):
    """Devolve a função prever() da CNN (inferencia.py) ou do baseline (baseline.py)."""
    if modelo == "cnn" and not (RAIZ / "inferencia.py").exists():
        raise SystemExit("inferencia.py ainda não existe. Enquanto isso, use --modelo baseline")
    return importlib.import_module(MODULOS[modelo]).prever


def avaliar(estresse, pred_estresse, severidade, pred_severidade):
    recall = recall_score(estresse, pred_estresse, labels=CLASSES, average=None, zero_division=0)
    return {
        "f1_macro": float(f1_score(estresse, pred_estresse, labels=CLASSES, average="macro", zero_division=0)),
        "acuracia_estresse": float(accuracy_score(estresse, pred_estresse)),
        "recall_min_doencas": float(recall[1:].min()),
        "recall_por_classe": dict(zip(ESTRESSES, recall.tolist())),
        "qwk_severidade": float(cohen_kappa_score(severidade, pred_severidade, labels=CLASSES, weights="quadratic")),
        "acuracia_severidade": float(accuracy_score(severidade, pred_severidade)),
        "matriz_estresse": confusion_matrix(estresse, pred_estresse, labels=CLASSES).tolist(),
        "matriz_severidade": confusion_matrix(severidade, pred_severidade, labels=CLASSES).tolist(),
    }


def prever_split(prever, df, alterar=None):
    """Roda prever() em cada foto. alterar: função opcional aplicada à foto antes."""
    estresse, severidade = [], []
    for id_foto in df["id"]:
        foto = ler_foto(id_foto)
        saida = prever(alterar(foto) if alterar else foto)
        estresse.append(int(np.argmax(saida["probs_estresse"])))
        severidade.append(int(np.argmax(saida["probs_severidade"])))
    return avaliar(df["estresse"], estresse, df["severidade"], severidade)


def mostrar(titulo, resultado):
    print(f"\n{titulo}")
    for nome, meta in METAS.items():
        situacao = "ok" if resultado[nome] >= meta else "abaixo da meta"
        print(f"  {nome:<21}{resultado[nome]:.3f}  (meta {meta:.2f}: {situacao})")
    print("  recall por classe:   ", ", ".join(f"{n} {r:.2f}" for n, r in resultado["recall_por_classe"].items()))


def salvar(nome, resultado):
    """Grava as métricas em JSON e as matrizes de confusão em PNG."""
    from matplotlib.figure import Figure

    RESULTADOS.mkdir(exist_ok=True)
    (RESULTADOS / f"{nome}.json").write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")

    figura = Figure(figsize=(11, 5), layout="constrained")
    for eixo, tarefa, nomes in zip(figura.subplots(1, 2), ["estresse", "severidade"], [ESTRESSES, SEVERIDADES]):
        matriz = np.array(resultado[f"matriz_{tarefa}"])
        eixo.imshow(matriz, cmap="Greens")
        eixo.set(title=tarefa.capitalize(), xlabel="Previsto", ylabel="Real")
        eixo.set_xticks(CLASSES, nomes, rotation=30, ha="right")
        eixo.set_yticks(CLASSES, nomes)
        for i, j in np.ndindex(matriz.shape):
            eixo.text(j, i, matriz[i, j], ha="center", va="center",
                      color="white" if matriz[i, j] > matriz.max() / 2 else "black")
    figura.savefig(RESULTADOS / f"{nome}.png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", choices=MODULOS, default="cnn")
    parser.add_argument("--split", choices=["val", "teste"], default="val")
    args = parser.parse_args()

    resultado = prever_split(carregar_prever(args.modelo), ler_split(args.split))
    mostrar(f"{args.modelo} ({args.split})", resultado)
    salvar(f"{args.modelo}_{args.split}", resultado)

    arquivo_baseline = RESULTADOS / f"baseline_{args.split}.json"
    if args.modelo == "cnn" and arquivo_baseline.exists():
        base = json.loads(arquivo_baseline.read_text(encoding="utf-8"))["f1_macro"]
        print(f"  Ganho sobre o baseline: {100 * (resultado['f1_macro'] - base):+.1f} p.p. de F1-macro (meta: +10)")
