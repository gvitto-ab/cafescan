# CaféScan

Identifica o estresse (saudável, bicho-mineiro, ferrugem, phoma ou cercosporiose) e a severidade em fotos de folhas de café arábica. Projeto acadêmico de Guilherme Barbosa e Julio Cesar Barreto. Não substitui o agrônomo.

## Como rodar

Com Python 3.11 e git instalados:

```
pip install -r requirements.txt
python baixar_dados.py
python baseline.py
python app.py
```

`baixar_dados.py` baixa as fotos (cerca de 30 MB), `baseline.py` treina o modelo simples e `app.py` abre o protótipo em http://127.0.0.1:7860.

## Quem faz o quê

| Arquivo | Responsável | Situação |
|---|---|---|
| `baixar_dados.py`, `dados.py` (split e aumentos) | Guilherme | pronto |
| `baseline.py` (classe majoritária e HSV + LBP + Random Forest) | Guilherme | pronto |
| `avaliacao.py` (métricas × metas) | Guilherme | pronto |
| `robustez.py` (brilho, desfoque e fundo) | Guilherme | pronto |
| `app.py`, `historico.py` (protótipo Gradio) | Guilherme | pronto, usando o baseline |
| `modelo.py` (backbone do timm com 2 cabeças) | Julio | a fazer |
| `treino.py` (E1 a E4) | Julio | a fazer |
| `gradcam.py` (mapa de calor) | Julio | a fazer |
| `inferencia.py` (função `prever`, tamanho e latência) | Julio | a fazer |
| Model card | Julio | a fazer |

## Como as duas partes se encaixam

**Dados para o treino:**

```python
from dados import criar_loader, pesos_classes

treino = criar_loader("treino", tamanho=224, batch=32)   # com aumentos
val = criar_loader("val", tamanho=224, batch=32)         # sem aumentos
peso_estresse = pesos_classes("estresse")                # para a CrossEntropyLoss
peso_severidade = pesos_classes("severidade")

for imagem, estresse, severidade in treino:  # rótulos de 0 a 4
    ...
```

**Modelo para o app:** `inferencia.py` precisa ter esta função. Quando o arquivo existir, o app e a avaliação passam a usar a CNN sozinhos.

```python
def prever(imagem):  # array RGB uint8 (altura, largura, 3)
    return {
        "probs_estresse": ...,    # 5 probabilidades, na ordem de dados.ESTRESSES
        "probs_severidade": ...,  # 5 probabilidades, na ordem de dados.SEVERIDADES
        "heatmap": ...,           # array 2D de 0 a 1 (Grad-CAM), ou None
    }
```

Dentro do `prever`, prepare a foto com `transformacoes(tamanho)(image=imagem)["image"]`, de `dados.py`.

**Para avaliar a CNN:**

```
python avaliacao.py --modelo cnn
python robustez.py --modelo cnn
```

Usem a validação para escolher o modelo e deixem `--split teste` só para o resultado final.

## Resultados na validação (252 fotos)

| Modelo | F1-macro (estresse) | Menor recall entre as doenças | QWK (severidade) | Acurácia (severidade) |
|---|---|---|---|---|
| Meta | 0,90 | 0,85 | 0,85 | 0,80 |
| Classe majoritária | 0,10 | 0,00 | 0,00 | 0,55 |
| HSV + LBP + Random Forest | 0,69 | 0,18 (cercosporiose) | 0,65 | 0,63 |
| CNN multitarefa | a fazer | | | |

O baseline piora muito com foto escura (F1 de 0,36) e com fundo de campo simulado (0,39). Os detalhes estão em `resultados/`.

## Sobre os dados

- São 1.685 fotos do dataset de [Esgario et al.](https://github.com/esgario/lara2018) (licença MIT), com split fixo de 70/15/15 em `splits.csv`. Não recriem o split sem combinar, senão os resultados deixam de ser comparáveis.
- As fotos do repositório têm 512 × 256 px. Para o E4 (384 px) ter detalhe de verdade, usem as originais do Drive, que está no README do repositório de Esgario.
- Cinco folhas foram fotografadas duas vezes. Cada par fica no mesmo split, para não vazar do treino para o teste.
- Só 56 folhas têm severidade "muito alta" (8 no teste), então o resultado desse nível varia muito.

## Referência

Esgario, J. G. M.; Krohling, R. A.; Ventura, J. A. *Deep learning for classification and severity estimation of coffee leaf biotic stress*. Computers and Electronics in Agriculture, 2020. [arXiv:1907.11561](https://arxiv.org/abs/1907.11561)
