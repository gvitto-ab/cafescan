"""Histórico de diagnósticos por talhão e fila de correções (SQLite em registros/)."""
import sqlite3
from contextlib import closing
from datetime import datetime

import pandas as pd
from PIL import Image

from dados import ESTRESSES, RAIZ, SEVERIDADES

PASTA = RAIZ / "registros"
TABELA = """CREATE TABLE IF NOT EXISTS registros (
    id INTEGER PRIMARY KEY, data TEXT, talhao TEXT, modelo TEXT,
    estresse INTEGER, severidade INTEGER, confianca REAL, inconclusivo INTEGER, foto TEXT,
    estresse_corrigido INTEGER, severidade_corrigida INTEGER, pediu_revisao INTEGER DEFAULT 0)"""


def _conectar():
    PASTA.mkdir(exist_ok=True)
    banco = sqlite3.connect(PASTA / "historico.db")
    banco.execute(TABELA)
    return closing(banco)


def registrar(talhao, modelo, diagnostico, imagem=None):
    """Salva o diagnóstico e devolve o número do registro. A foto só é guardada se for passada."""
    with _conectar() as banco, banco:
        numero = banco.execute(
            "INSERT INTO registros (data, talhao, modelo, estresse, severidade, confianca, inconclusivo)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (datetime.now().isoformat(" ", "seconds"), talhao, modelo, diagnostico["estresse"],
             diagnostico["severidade"], diagnostico["confianca"], int(diagnostico["inconclusivo"])),
        ).lastrowid
        if imagem is not None:
            Image.fromarray(imagem).save(PASTA / f"{numero}.jpg", quality=95)
            banco.execute("UPDATE registros SET foto = ? WHERE id = ?", (f"{numero}.jpg", numero))
    return numero


def corrigir(numero, estresse, severidade):
    """Grava a correção do usuário. Devolve False se o registro não existir."""
    return _atualizar("estresse_corrigido = ?, severidade_corrigida = ?", (estresse, severidade, numero))


def pedir_revisao(numero):
    return _atualizar("pediu_revisao = 1", (numero,))


def _atualizar(campos, valores):
    with _conectar() as banco, banco:
        return banco.execute(f"UPDATE registros SET {campos} WHERE id = ?", valores).rowcount == 1


def listar(talhao=""):
    """Registros do mais novo para o mais antigo. A correção do usuário vale mais que o modelo."""
    with _conectar() as banco:
        df = pd.read_sql("SELECT * FROM registros WHERE ? IN ('', talhao) ORDER BY id DESC", banco, params=(talhao,))
    corrigido = df["estresse_corrigido"].notna()
    df["estresse"] = df["estresse_corrigido"].where(corrigido, df["estresse"]).astype(int)
    df["severidade"] = df["severidade_corrigida"].where(corrigido, df["severidade"]).astype(int)
    df["inconclusivo"] = (df["inconclusivo"] == 1) & ~corrigido
    df["corrigido"] = corrigido
    return df


def para_tela(df):
    tela = pd.DataFrame({"Nº": df["id"], "Data": df["data"], "Talhão": df["talhao"]})
    for coluna, nomes in [("estresse", ESTRESSES), ("severidade", SEVERIDADES)]:
        texto = df[coluna].map(dict(enumerate(nomes)))
        tela[coluna.capitalize()] = texto.where(~df["inconclusivo"], "inconclusivo")
    tela["Confiança"] = df["confianca"].round(2)
    tela["Corrigido"] = df["corrigido"].map({True: "sim", False: ""})
    tela["Revisão"] = df["pediu_revisao"].map({1: "pedida", 0: ""})
    return tela
