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

### Treino da CNN

Precisa de GPU (testado numa GTX 1660 de 6 GB, de 8 a 14 min por treino em 224 px):

```
python treino.py --experimento E3 --perda comum --backbone convnext_tiny --semente 1
python treino.py --escolher      # compara os treinos e copia o melhor para modelos/cnn.pt
python inferencia.py             # tamanho e latência em CPU
python gradcam.py                # figura do Grad-CAM em resultados/
```

O `treino.py` tem os experimentos E1 a E4 do canvas (`--experimento`, `--backbone`, `--perda`, `--semente`). Cada treino grava o checkpoint em `modelos/`, uma linha em `resultados/experimentos.csv` e um run no MLflow (`mlflow ui --backend-store-uri sqlite:///mlflow.db`). Os resultados de todos os experimentos e as limitações estão no [model card](MODEL_CARD.md).

Na GTX 16xx, o float16 dá NaN, então ali o treino roda em float32 (o `treino.py` detecta isso sozinho). Batch 16 em 224 px e 8 em 384 px cabem em 6 GB.

## Quem faz o quê

| Arquivo | Responsável | Situação |
|---|---|---|
| `baixar_dados.py`, `dados.py` (split e aumentos) | Guilherme | pronto |
| `baseline.py` (classe majoritária e HSV + LBP + Random Forest) | Guilherme | pronto |
| `avaliacao.py` (métricas × metas) | Guilherme | pronto |
| `robustez.py` (brilho, desfoque e fundo) | Guilherme | pronto |
| `app.py`, `historico.py` (protótipo Gradio) | Guilherme | pronto, usando a CNN |
| `modelo.py` (backbone do timm com 2 cabeças) | Julio | pronto |
| `treino.py` (E1 a E4) | Julio | pronto |
| `gradcam.py` (mapa de calor) | Julio | pronto |
| `inferencia.py` (função `prever`, tamanho e latência) | Julio | pronto |
| [Model card](MODEL_CARD.md) | Julio | pronto |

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
| CNN multitarefa (ConvNeXt-Tiny, E3 com CE sem pesos) | 0,96 | 0,86 (cercosporiose) | 0,92 | 0,88 |

O baseline piora muito com foto escura (F1 de 0,36) e com fundo de campo simulado (0,39). Na validação, a CNN fica entre 0,93 e 0,97 em todas as condições do `robustez.py`. Os detalhes estão em `resultados/`.

## Resultado final no teste (252 fotos)

| Modelo | F1-macro (estresse) | Menor recall entre as doenças | QWK (severidade) | Acurácia (severidade) |
|---|---|---|---|---|
| Meta | 0,90 | 0,85 | 0,85 | 0,80 |
| HSV + LBP + Random Forest | 0,69 | 0,18 (cercosporiose) | 0,64 | 0,62 |
| CNN multitarefa | 0,92 | 0,86 (cercosporiose) | 0,91 | 0,86 |

A CNN bate todas as metas de qualidade e a de latência (0,05 s por foto em CPU), mas não a de tamanho: o modelo tem 111 MB, e a meta é de 30 MB.

## Sobre os dados

- São 1.685 fotos do dataset de [Esgario et al.](https://github.com/esgario/lara2018) (licença MIT), com split fixo de 70/15/15 em `splits.csv`. Não recriem o split sem combinar, senão os resultados deixam de ser comparáveis.
- As fotos do repositório têm 512 × 256 px. Para o E4 (384 px) ter detalhe de verdade, usem as originais do Drive, que está no README do repositório de Esgario.
- Cinco folhas foram fotografadas duas vezes. Cada par fica no mesmo split, para não vazar do treino para o teste.
- Só 56 folhas têm severidade "muito alta" (8 no teste), então o resultado desse nível varia muito.

## Referência

Esgario, J. G. M.; Krohling, R. A.; Ventura, J. A. *Deep learning for classification and severity estimation of coffee leaf biotic stress*. Computers and Electronics in Agriculture, 2020. [arXiv:1907.11561](https://arxiv.org/abs/1907.11561)
