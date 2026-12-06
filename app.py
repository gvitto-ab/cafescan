"""Protótipo do CaféScan em Gradio.

    python app.py

Usa a CNN se inferencia.py existir. Senão, usa o baseline.
"""
import cv2
import gradio as gr
import numpy as np

import historico
from avaliacao import carregar_prever
from dados import ESTRESSES, RAIZ, SEVERIDADES

LIMIAR_CONFIANCA = 0.70
AMOSTRA_MINIMA = 20  # folhas por talhão

MODELO = "cnn" if (RAIZ / "inferencia.py").exists() else "baseline"
prever = carregar_prever(MODELO)


def diagnosticar(saida):
    """Transforma a saída do prever() em diagnóstico."""
    estresse = int(np.argmax(saida["probs_estresse"]))
    severidade = int(np.argmax(saida["probs_severidade"]))
    confianca = float(saida["probs_estresse"][estresse])
    # As duas cabeças podem se contradizer, ex.: folha saudável com severidade alta.
    contraditorio = (estresse == 0) != (severidade == 0)
    return {
        "estresse": estresse,
        "severidade": severidade,
        "confianca": confianca,
        "inconclusivo": confianca < LIMIAR_CONFIANCA or contraditorio,
    }


def texto_diagnostico(d, talhao):
    if d["inconclusivo"]:
        return ("## Inconclusivo: tire outra foto\n"
                "Use uma folha só, com boa luz, foco nítido e fundo claro e liso.")
    if d["estresse"] == 0:
        return f"## {talhao}: folha saudável\nConfiança: {d['confianca']:.0%}"
    acao = "priorizar inspeção e controle" if d["severidade"] >= 3 else "acompanhar e amostrar mais folhas"
    return (f"## {talhao}: {ESTRESSES[d['estresse']]}, severidade {SEVERIDADES[d['severidade']]}\n"
            f"Confiança: {d['confianca']:.0%}. Sugestão: **{acao}**.\n\n"
            "Confirme com um agrônomo antes de aplicar defensivo.")


def sobrepor_heatmap(imagem, heatmap):
    """heatmap: array 2D de 0 a 1, em qualquer resolução."""
    if heatmap is None:
        return None
    altura, largura = imagem.shape[:2]
    mapa = cv2.resize(np.asarray(heatmap, dtype=np.float32), (largura, altura)).clip(0, 1)
    cores = cv2.applyColorMap((mapa * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(imagem, 0.6, cv2.cvtColor(cores, cv2.COLOR_BGR2RGB), 0.4, 0)


def analisar(imagem, talhao, guardar_foto):
    if imagem is None:
        raise gr.Error("Envie uma foto da folha.")
    talhao = talhao.strip() or "Sem talhão"
    saida = prever(imagem)
    d = diagnosticar(saida)
    numero = historico.registrar(talhao, MODELO, d, imagem if guardar_foto else None)
    return (
        texto_diagnostico(d, talhao),
        dict(zip(ESTRESSES, map(float, saida["probs_estresse"]))),
        dict(zip(SEVERIDADES, map(float, saida["probs_severidade"]))),
        sobrepor_heatmap(imagem, saida["heatmap"]),
        numero,
    )


def salvar_correcao(numero, estresse, severidade):
    if numero is None or estresse is None or severidade is None:
        raise gr.Error("Preencha o número do registro, o estresse e a severidade.")
    if (estresse == 0) != (severidade == 0):
        raise gr.Error("Folha saudável só combina com severidade saudável.")
    if not historico.corrigir(int(numero), estresse, severidade):
        raise gr.Error(f"O registro {int(numero)} não existe.")
    gr.Info("Correção salva. Ela só entra no re-treino depois de validada por um agrônomo.")


def salvar_revisao(numero):
    if numero is None or not historico.pedir_revisao(int(numero)):
        raise gr.Error("Informe o número de um registro que exista.")
    gr.Info("Registro marcado para revisão de um agrônomo.")


def ver_historico(talhao, limite_alerta):
    df = historico.listar(talhao.strip())
    validos = df[~df["inconclusivo"]]
    if validos.empty:
        return "Nenhum diagnóstico conclusivo ainda.", historico.para_tela(df)
    doentes = 100 * (validos["estresse"] != 0).mean()
    resumo = f"**{doentes:.0f}% de folhas doentes** em {len(validos)} folhas com diagnóstico."
    if doentes >= limite_alerta:
        resumo += " ⚠️ **Acima do limite de alerta.**"
    if len(validos) < AMOSTRA_MINIMA:
        resumo += f" Amostra pequena: fotografe pelo menos {AMOSTRA_MINIMA} folhas por talhão."
    return resumo, historico.para_tela(df)


with gr.Blocks(title="CaféScan") as app:
    gr.Markdown("# CaféScan\nFotografe uma folha de café arábica para identificar o estresse e a severidade.")
    if MODELO == "baseline":
        gr.Markdown("⚠️ **Usando o baseline (Random Forest), que erra bastante.** A CNN ainda não foi integrada.")

    with gr.Tab("Diagnóstico"):
        with gr.Row():
            with gr.Column():
                foto = gr.Image(label="Foto da folha", sources=["upload", "webcam"], type="numpy")
                talhao = gr.Textbox(label="Talhão", placeholder="Talhão 3")
                guardar = gr.Checkbox(label="Autorizo guardar esta foto para melhorar o modelo")
                botao = gr.Button("Analisar", variant="primary")
            with gr.Column():
                texto = gr.Markdown()
                probs_estresse = gr.Label(label="Estresse (2 mais prováveis)", num_top_classes=2)
                probs_severidade = gr.Label(label="Severidade (2 mais prováveis)", num_top_classes=2)
                mapa = gr.Image(label="Onde o modelo olhou (Grad-CAM)", visible=MODELO == "cnn")

        with gr.Accordion("O diagnóstico está errado?", open=False):
            numero = gr.Number(label="Nº do registro", precision=0, value=None)
            with gr.Row():
                certo_estresse = gr.Dropdown([(n, i) for i, n in enumerate(ESTRESSES)], label="Estresse correto", value=None)
                certo_severidade = gr.Dropdown([(n, i) for i, n in enumerate(SEVERIDADES)], label="Severidade correta", value=None)
            with gr.Row():
                botao_corrigir = gr.Button("Salvar correção")
                botao_revisao = gr.Button("Pedir revisão de um agrônomo")

    with gr.Tab("Histórico") as aba_historico:
        with gr.Row():
            filtro = gr.Textbox(label="Talhão (vazio mostra todos)")
            limite = gr.Slider(0, 100, value=20, step=5, label="Alertar a partir de quantos % de folhas doentes")
        botao_historico = gr.Button("Atualizar")
        resumo = gr.Markdown()
        tabela = gr.Dataframe(interactive=False)

    botao.click(analisar, [foto, talhao, guardar], [texto, probs_estresse, probs_severidade, mapa, numero])
    botao_corrigir.click(salvar_correcao, [numero, certo_estresse, certo_severidade])
    botao_revisao.click(salvar_revisao, numero)
    gr.on([botao_historico.click, aba_historico.select], ver_historico, [filtro, limite], [resumo, tabela])

if __name__ == "__main__":
    app.launch()
