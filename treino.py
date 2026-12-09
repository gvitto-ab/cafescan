"""Treino da CNN multitarefa: experimentos E1 a E4 do canvas.

    python treino.py --experimento E1 --backbone efficientnetv2_s    congela o backbone, treina só as cabeças
    python treino.py --experimento E2 --backbone convnext_tiny       fine-tuning completo, CE ponderada
    python treino.py --experimento E3                                 perda ordinal na severidade
    python treino.py --experimento E3 --perda comum                   CE sem pesos na severidade
    python treino.py --experimento E4                                 384 px
    python treino.py --experimento E2 --semente 1                     outra semente (o canvas pede 3)
    python treino.py --escolher                                       compara os treinos e copia o melhor para modelos/cnn.pt

Cada treino grava o melhor checkpoint (F1-macro da validação) em modelos/, uma linha em
resultados/experimentos.csv e um run no MLflow. Para ver os runs: mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
import argparse
import math
import random
import shutil
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from avaliacao import RESULTADOS, avaliar
from dados import RAIZ, FolhasCafe, pesos_classes
from modelo import BACKBONES, CafeScanNet

MODELOS = RAIZ / "modelos"
TABELA = RESULTADOS / "experimentos.csv"
MLFLOW_URI = f"sqlite:///{(RAIZ / 'mlflow.db').as_posix()}"

# lr: backbone; lr_cabecas: cabeças, que começam do zero. Os atributos do backbone têm escala pequena
# (desvio ~0,2), então com lr 1e-3 as cabeças quase não saem do lugar em 5 épocas (F1 0,32 no E1).
# Batch 16 (224 px) e 8 (384 px) cabem em 6 GB de GPU em float32; acima disso o Windows usa a RAM e fica ~20x mais lento.
EXPERIMENTOS = {
    "E1": dict(congelar=True, epocas=5, lr=0.0, lr_cabecas=1e-2, perda="ponderada", tamanho=224, batch=32),
    "E2": dict(congelar=False, epocas=30, lr=1e-4, lr_cabecas=1e-3, perda="ponderada", tamanho=224, batch=16),
    "E3": dict(congelar=False, epocas=30, lr=1e-4, lr_cabecas=1e-3, perda="ordinal", tamanho=224, batch=16),
    "E4": dict(congelar=False, epocas=30, lr=1e-4, lr_cabecas=1e-3, perda="ponderada", tamanho=384, batch=8),
}
METRICAS = ["f1_macro", "recall_min_doencas", "qwk_severidade", "acuracia_severidade", "acuracia_estresse"]
CONFIG = ["experimento", "backbone", "tamanho", "perda"]


def perda_severidade(logits, alvo, tipo, pesos):
    """comum: CE; ponderada: CE com pesos por classe; ordinal: CE ponderada com rótulo suave (SORD).

    No rótulo suave, os níveis vizinhos do correto recebem parte da probabilidade
    (proporcional a exp(-distância²)), então errar 1 nível custa menos que errar 3.
    """
    if tipo == "comum":
        return F.cross_entropy(logits, alvo)
    if tipo == "ponderada":
        return F.cross_entropy(logits, alvo, weight=pesos)
    niveis = torch.arange(logits.shape[1], device=logits.device)
    suave = torch.softmax(-((niveis[None] - alvo[:, None]).float() ** 2), dim=1)
    por_foto = -(suave * F.log_softmax(logits, dim=1)).sum(1)
    peso = pesos[alvo]
    return (peso * por_foto).sum() / peso.sum()


def semear(semente):
    random.seed(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)


def tensores_val(tamanho):
    """A validação não tem aumentos: prepara as fotos uma vez só."""
    dados = FolhasCafe("val", tamanho)
    return torch.stack([dados[i][0] for i in range(len(dados))]), dados.df


@torch.no_grad()
def validar(modelo, imagens, df, dispositivo, fp16, batch=64):
    modelo.eval()
    pred_estresse, pred_severidade = [], []
    for inicio in range(0, len(imagens), batch):
        x = imagens[inicio:inicio + batch].to(dispositivo)
        with torch.autocast(dispositivo, dtype=torch.float16, enabled=fp16):
            estresse, severidade = modelo(x)
        pred_estresse.append(estresse.argmax(1).cpu())
        pred_severidade.append(severidade.argmax(1).cpu())
    return avaliar(df["estresse"], torch.cat(pred_estresse).numpy(),
                   df["severidade"], torch.cat(pred_severidade).numpy())


def treinar(cfg):
    import mlflow

    semear(cfg["semente"])
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    # A GTX 16xx (Turing sem tensor cores) dá NaN em todas as fotos com float16 no cuDNN; nela, float32.
    fp16 = dispositivo == "cuda" and "GTX 16" not in torch.cuda.get_device_name()
    torch.backends.cudnn.benchmark = True
    nome = f"{cfg['experimento']}_{cfg['backbone']}_{cfg['tamanho']}_{cfg['perda']}_s{cfg['semente']}"

    modelo = CafeScanNet(cfg["backbone"]).to(dispositivo)
    modelo.congelar_backbone(cfg["congelar"])
    # DataLoader montado aqui (e não com criar_loader) para manter os processos de leitura vivos entre as épocas.
    treino = DataLoader(
        FolhasCafe("treino", cfg["tamanho"], aumentar=True), batch_size=cfg["batch"], shuffle=True,
        num_workers=cfg["workers"], persistent_workers=cfg["workers"] > 0, pin_memory=dispositivo == "cuda",
        drop_last=True, generator=torch.Generator().manual_seed(cfg["semente"]),
    )
    imagens_val, df_val = tensores_val(cfg["tamanho"])

    cabecas = [*modelo.cabeca_estresse.parameters(), *modelo.cabeca_severidade.parameters()]
    grupos = [{"params": cabecas, "lr": cfg["lr_cabecas"]}]
    if not cfg["congelar"]:
        grupos.append({"params": modelo.backbone.parameters(), "lr": cfg["lr"]})
    otimizador = torch.optim.AdamW(grupos, weight_decay=0.05)
    agenda = torch.optim.lr_scheduler.CosineAnnealingLR(otimizador, T_max=cfg["epocas"] * len(treino))
    escala = torch.amp.GradScaler(enabled=fp16)
    peso_estresse = pesos_classes("estresse").to(dispositivo)
    peso_severidade = pesos_classes("severidade").to(dispositivo)

    mlflow.set_tracking_uri(MLFLOW_URI)
    if mlflow.get_experiment_by_name("cafescan") is None:
        mlflow.create_experiment("cafescan", artifact_location=(RAIZ / "mlruns").as_uri())
    mlflow.set_experiment("cafescan")

    MODELOS.mkdir(exist_ok=True)
    melhor, epoca_melhor, sem_melhora = None, 0, 0
    inicio = time.time()
    with mlflow.start_run(run_name=nome):
        mlflow.log_params({**cfg, "timm": BACKBONES[cfg["backbone"]], "dispositivo": dispositivo, "fp16": fp16})
        for epoca in range(1, cfg["epocas"] + 1):
            modelo.train()
            if cfg["congelar"]:
                modelo.backbone.eval()  # não atualiza as estatísticas do BatchNorm do backbone congelado
            soma, n = 0.0, 0
            for x, estresse, severidade in treino:
                x = x.to(dispositivo, non_blocking=True)
                estresse, severidade = estresse.to(dispositivo), severidade.to(dispositivo)
                with torch.autocast(dispositivo, dtype=torch.float16, enabled=fp16):
                    logits_estresse, logits_severidade = modelo(x)
                perda = (F.cross_entropy(logits_estresse.float(), estresse, weight=peso_estresse)
                         + perda_severidade(logits_severidade.float(), severidade, cfg["perda"], peso_severidade))
                otimizador.zero_grad(set_to_none=True)
                escala.scale(perda).backward()
                escala.step(otimizador)
                escala.update()
                agenda.step()
                soma, n = soma + perda.item() * len(x), n + len(x)

            if not math.isfinite(soma):
                raise RuntimeError(f"[{nome}] perda NaN/inf na época {epoca}: o treino divergiu")

            metricas = validar(modelo, imagens_val, df_val, dispositivo, fp16)
            mlflow.log_metrics({"perda_treino": soma / n, **{m: metricas[m] for m in METRICAS}}, step=epoca)
            print(f"[{nome}] época {epoca:2d}  perda {soma / n:.3f}  F1 {metricas['f1_macro']:.3f}  "
                  f"recall mín. {metricas['recall_min_doencas']:.3f}  QWK {metricas['qwk_severidade']:.3f}  "
                  f"acc sev. {metricas['acuracia_severidade']:.3f}", flush=True)

            if melhor is None or metricas["f1_macro"] > melhor["f1_macro"]:
                melhor, epoca_melhor, sem_melhora = metricas, epoca, 0
                estado = {k: v.detach().cpu() for k, v in modelo.state_dict().items()}
                torch.save({"config": cfg, "estado": estado, "epoca": epoca, "metricas_val": metricas},
                           MODELOS / f"{nome}.pt")
            else:
                sem_melhora += 1
                if sem_melhora >= cfg["paciencia"]:
                    print(f"[{nome}] parada antecipada: {sem_melhora} épocas sem melhorar o F1-macro")
                    break

        minutos = (time.time() - inicio) / 60
        mlflow.log_metrics({f"melhor_{m}": melhor[m] for m in METRICAS} | {"epoca_melhor": epoca_melhor,
                                                                             "minutos": minutos})
        mlflow.log_dict(melhor, "metricas_val.json")
        mlflow.set_tag("checkpoint", str(MODELOS / f"{nome}.pt"))

    linha = {"run": nome, **{c: cfg[c] for c in CONFIG}, "semente": cfg["semente"],
             "epoca_melhor": epoca_melhor, **{m: round(melhor[m], 4) for m in METRICAS}, "minutos": round(minutos, 1)}
    tabela = pd.read_csv(TABELA) if TABELA.exists() else pd.DataFrame()
    if not tabela.empty:
        tabela = tabela[tabela["run"] != nome]  # treinar de novo substitui a linha antiga
    RESULTADOS.mkdir(exist_ok=True)
    pd.concat([tabela, pd.DataFrame([linha])]).to_csv(TABELA, index=False)
    print(f"[{nome}] melhor época {epoca_melhor}: F1 {melhor['f1_macro']:.3f}, QWK {melhor['qwk_severidade']:.3f} "
          f"({minutos:.1f} min)")


def escolher():
    """Escolhe a configuração com maior F1-macro médio e copia o melhor checkpoint dela para modelos/cnn.pt.

    Só concorrem as configurações com o maior número de sementes, para uma semente com sorte não
    vencer uma média de 3.
    """
    tabela = pd.read_csv(TABELA)
    tabela = tabela[tabela["run"].map(lambda run: (MODELOS / f"{run}.pt").exists())]
    if tabela.empty:
        raise SystemExit("Nenhum checkpoint em modelos/. Treine antes: python treino.py --experimento E2")
    resumo = tabela.groupby(CONFIG)[METRICAS[:4]].agg(["mean", "std"])
    resumo["sementes"] = tabela.groupby(CONFIG).size()
    resumo = resumo.sort_values(("f1_macro", "mean"), ascending=False)
    resumo.round(4).to_csv(RESULTADOS / "experimentos_resumo.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(resumo.round(3).to_string())

    concorrentes = resumo[resumo["sementes"] == resumo["sementes"].max()]
    config = dict(zip(CONFIG, concorrentes.index[0]))
    candidatos = tabela[(tabela[CONFIG] == pd.Series(config)).all(axis=1)]
    run = candidatos.loc[candidatos["f1_macro"].idxmax(), "run"]
    shutil.copy(MODELOS / f"{run}.pt", MODELOS / "cnn.pt")
    print(f"\nEscolhido: {run} -> modelos/cnn.pt "
          f"(entre as configurações com {resumo['sementes'].max()} sementes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--escolher", action="store_true")
    parser.add_argument("--experimento", choices=EXPERIMENTOS, default="E2")
    parser.add_argument("--backbone", choices=BACKBONES, default="efficientnetv2_s")
    parser.add_argument("--perda", choices=["comum", "ponderada", "ordinal"], help="perda da severidade")
    parser.add_argument("--tamanho", type=int)
    parser.add_argument("--epocas", type=int)
    parser.add_argument("--lr", type=float, help="learning rate do backbone")
    parser.add_argument("--lr-cabecas", type=float)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--semente", type=int, default=0)
    parser.add_argument("--paciencia", type=int, default=8, help="épocas sem melhora até a parada antecipada")
    parser.add_argument("--workers", type=int, default=2, help="processos de leitura das fotos")
    args = vars(parser.parse_args())

    if args.pop("escolher"):
        escolher()
    else:
        cfg = {**EXPERIMENTOS[args["experimento"]], **{k: v for k, v in args.items() if v is not None}}
        treinar(cfg)
