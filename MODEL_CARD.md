# Model card: CaféScan CNN multitarefa

Classifica o estresse predominante e a severidade em fotos de uma folha de café arábica. Protótipo acadêmico (Aprendizado Profundo, IMD/UFRN), de Guilherme Barbosa e Julio Cesar Barreto. **Não substitui o agrônomo.**

## Modelo

| | |
|---|---|
| Arquitetura | ConvNeXt-Tiny (`convnext_tiny.fb_in22k_ft_in1k` do timm, pré-treinada no ImageNet-22k) + 2 cabeças lineares com dropout 0,2 sobre o pooling global (`modelo.py`) |
| Saídas | estresse: saudável, bicho-mineiro, ferrugem, phoma, cercosporiose (softmax); severidade: saudável, muito baixa, baixa, alta, muito alta (softmax) |
| Entrada | foto RGB redimensionada para 224 × 224 e normalizada com média e desvio do ImageNet (`dados.transformacoes`) |
| Treino escolhido | `E3_convnext_tiny_224_comum_s1`: fine-tuning completo, AdamW (lr 1e-4 no backbone, 1e-3 nas cabeças, weight decay 0,05), cosine decay, batch 16, float32, CE ponderada no estresse e CE sem pesos na severidade, parada antecipada com paciência 8 (melhor época: 13) |
| Explicação | Grad-CAM da cabeça de estresse sobre o último mapa convolucional (`gradcam.py`) |
| Arquivo | `modelos/cnn.pt` (fora do git): 27,8 milhões de parâmetros, 111 MB em float32 |

## Uso pretendido

- **Quem usa:** pequenos e médios cafeicultores e técnicos de extensão rural, pelo app Gradio (`app.py`).
- **Para quê:** apontar cedo qual praga ou doença está na folha e o quanto ela está afetada, para priorizar inspeção e controle por talhão.
- **Como:** uma folha por foto. O app mostra as 2 classes mais prováveis, a confiança e o Grad-CAM. Com confiança abaixo de 0,70, ou quando as cabeças se contradizem (folha saudável com severidade, ou o contrário), o resultado sai como "inconclusivo, tire outra foto".
- **Fora do escopo:** fotos de drone ou da planta inteira, outras culturas, folhas com mais de um estresse importante e recomendação de produto químico. A decisão de aplicar defensivo é do agrônomo.

## Dados

- Dataset Coffee Leaf Biotic Stress (Esgario, Krohling e Ventura, 2020; licença MIT): 1.685 fotos de folhas de café arábica, uma por foto, sobre fundo claro, rotuladas com o estresse predominante e a severidade.
- As fotos do repositório têm 512 × 256 px.
- Split fixo 70/15/15 (`splits.csv`, 1.181 / 252 / 252), estratificado por estresse e severidade, com as 5 folhas fotografadas duas vezes no mesmo split.
- Desbalanceamento: há só 56 folhas "muito alta" (9 na validação e 8 no teste) e 22 folhas com cercosporiose em cada um. Isso foi tratado com pesos por classe na perda e com aumentos (troca de fundo, rotação, flips, brilho/contraste e desfoque).

## Experimentos (validação, 252 fotos)

Os treinos com 3 sementes mostram média ± desvio. Os demais têm 1 semente. Todos rodaram numa GTX 1660 (6 GB). A tabela completa está em `resultados/experimentos_resumo.csv`, e os runs ficam no MLflow (`mlflow ui --backend-store-uri sqlite:///mlflow.db`).

| Experimento | Backbone | F1-macro | Menor recall (doenças) | QWK | Acurácia (sev.) | Sementes | Tempo/treino |
|---|---|---|---|---|---|---|---|
| E1: backbone congelado, 5 épocas | EfficientNetV2-S | 0,82 | 0,73 | 0,71 | 0,68 | 1 | 1 min |
| E1 | ConvNeXt-Tiny | 0,86 | 0,77 | 0,76 | 0,72 | 1 | 1 min |
| E2: fine-tuning, CE ponderada | EfficientNetV2-S | 0,89 | 0,64 | 0,90 | 0,84 | 1 | 7 min |
| E2 | ConvNeXt-Tiny | 0,953 ± 0,003 | 0,82 | 0,92 | 0,87 | 3 | 7–14 min |
| E3: severidade ordinal (rótulo suave) | EfficientNetV2-S | 0,90 | 0,73 | 0,89 | 0,81 | 1 | 8 min |
| E3 | ConvNeXt-Tiny | 0,952 ± 0,012 | 0,83 | 0,90 | 0,83 | 3 | 9–11 min |
| E3: severidade com CE sem pesos | EfficientNetV2-S | 0,88 | 0,64 | 0,91 | 0,85 | 1 | 7 min |
| **E3: CE sem pesos (escolhido)** | **ConvNeXt-Tiny** | **0,958 ± 0,003** | **0,89** | **0,92** | **0,88** | **3** | 8–12 min |
| E4: 384 px, CE ponderada | EfficientNetV2-S | 0,95 | 0,93 | 0,91 | 0,86 | 1 | 28 min |
| E4 | ConvNeXt-Tiny | 0,96 | 0,91 | 0,92 | 0,87 | 1 | 54 min |

O que os experimentos mostraram:

- **Fine-tuning > backbone congelado:** o ganho foi de cerca de 10 p.p. de F1. Com o backbone congelado, as cabeças precisaram de lr 1e-2: com 1e-3, o F1 ficou em 0,32 em 5 épocas.
- **ConvNeXt-Tiny > EfficientNetV2-S em 224 px:** 0,95 contra 0,89 de F1.
- **Perda da severidade:** a perda ordinal (rótulos suaves no estilo SORD) não melhorou o QWK (0,90 contra 0,92) e variou mais entre as sementes. A CE sem pesos e a ponderada ficaram próximas. A sem pesos venceu por pouco no F1 e no menor recall.
- **384 px (E4):** não ajudou a ConvNeXt e ajudou muito a EfficientNet. O custo é de 4 a 7 vezes mais tempo de treino e de inferência. Como as fotos têm 512 × 256 px, 384 px não traz detalhe novo na altura. Para testar de verdade, usem as fotos originais do Drive de Esgario.
- **Escolha:** `treino.py --escolher` só compara configurações com o mesmo número de sementes. O E4 tem uma só, e a diferença dele para o E3 (0,956 contra 0,958) está dentro do ruído.

## Resultado final no teste (252 fotos, usado uma vez só)

| Modelo | F1-macro | Menor recall (doenças) | QWK | Acurácia (sev.) | Acurácia (estresse) |
|---|---|---|---|---|---|
| Meta do canvas | 0,90 | 0,85 | 0,85 | 0,80 | |
| HSV + LBP + Random Forest | 0,69 | 0,18 (cercosporiose) | 0,64 | 0,62 | 0,76 |
| **CNN (ConvNeXt-Tiny)** | **0,92** | **0,86** (cercosporiose) | **0,91** | **0,86** | **0,93** |
| ResNet50 de Esgario et al. (2020), outro split | | | | 0,87 | 0,95 |

- Todas as metas de qualidade do canvas foram atingidas. O ganho sobre o baseline é de +23 p.p. de F1-macro (meta: +10).
- O recall no teste foi: saudável 1,00, bicho-mineiro 0,88, ferrugem 0,94, phoma 0,96 e cercosporiose 0,86.
- Os erros mais comuns são bicho-mineiro e ferrugem confundidos com cercosporiose (8 folhas). Na severidade, o erro mais comum é "baixa" virar "muito baixa" (19 de 50).
- A queda de 0,96 na validação para 0,92 no teste é esperada: o modelo e a semente foram escolhidos pelo F1 da validação.
- No teste, 3,2% das fotos saem como inconclusivas (confiança < 0,70 ou cabeças contraditórias). Nas conclusivas, a acurácia de estresse é de 95,5%.

## Robustez (`robustez.py`, F1-macro)

| Condição | Validação | Teste |
|---|---|---|
| Original | 0,96 | 0,92 |
| Escura (brilho × 0,5) | 0,96 | 0,93 |
| Clara (brilho × 1,5) | 0,97 | 0,94 |
| Desfoque leve | 0,96 | 0,93 |
| Desfoque forte | 0,93 | 0,96 |
| Fundo de campo simulado | 0,95 | 0,93 |

O baseline cai para 0,36 com foto escura e para 0,39 com fundo de campo. A CNN quase não muda, porque esses aumentos estão no treino. No teste, as condições "piores" às vezes dão F1 maior que a original. Com só 22 folhas de cercosporiose, poucas fotos a mais ou a menos acertadas mudam o F1-macro em alguns centésimos. Esses números medem as perturbações simuladas, não fotos reais de campo.

## Eficiência (`inferencia.py`)

- **Latência em CPU** (i5, 6 threads), de ponta a ponta (redimensionar, normalizar, rede, softmax e Grad-CAM): mediana de 0,05 s e p95 de 0,06 s. Meta: < 1 s. **Ok.**
- **Tamanho:** 111 MB em float32 (56 MB em float16). Meta: ≤ 30 MB. **Acima da meta.** Para o uso offline no celular, ainda falta exportar para ONNX com quantização int8 (cerca de 28 MB) e medir a acurácia de novo.
- **Grad-CAM:** sai quase de graça. O gradiente é calculado só nas cabeças, a partir do mapa da última camada.

## Explicabilidade

`resultados/gradcam_val.png` mostra 2 folhas de cada classe. Nas doenças, o mapa cai sobre as lesões (manchas de ferrugem, minas, lesão de phoma). Na folha saudável, cai sobre a nervura central. O Grad-CAM tem resolução 7 × 7, então mostra a região e não o contorno da lesão. Para medir a % de área lesionada, falta a extensão com U-Net.

## Limitações e riscos

1. **Mudança de domínio:** todas as fotos são de folhas soltas sobre fundo claro e com boa luz. Fotos de campo (sol, sombra, terra, folha na planta) não foram testadas, só simuladas. Mitigações: o limiar de confiança, o "tire outra foto", o guia de captura no app e o holdout de fotos reais previsto no canvas.
2. **Doenças parecidas e folhas com 2 estresses:** o rótulo é só o predominante. Cercosporiose é a classe mais fraca (recall 0,86 e só 22 folhas no teste). Mitigações: o top-2 com probabilidades, o Grad-CAM e o aviso para confirmar com o agrônomo antes de aplicar defensivo.
3. **Severidade subestimada:** "baixa" vira "muito baixa" em 38% dos casos no teste, o que pode atrasar o controle. "Muito alta" tem só 8 folhas no teste, então essa métrica é instável.
4. **Incerteza estatística:** com 252 fotos por split, diferenças abaixo de ~0,02 de F1 entre modelos não são confiáveis.
5. **Equidade entre celulares:** o dataset não informa o aparelho, então a meta de "desempenho parecido entre celulares simples e bons" ainda não foi medida.

## Monitoramento recomendado

Seguindo o canvas: F1-macro mensal na amostra revisada pelo agrônomo, taxa de inconclusivos (hoje 3,2% no teste), distribuição das classes previstas e da confiança, e % de diagnósticos corrigidos no app (`historico.py`). Re-treinar a cada ~200 novos rótulos validados ou quando o F1 cair.

## Como reproduzir

```
python baixar_dados.py
python treino.py --experimento E3 --perda comum --backbone convnext_tiny --semente 1
python treino.py --escolher
python avaliacao.py --modelo cnn
python robustez.py --modelo cnn
python gradcam.py
python inferencia.py
```

Mesmo com a semente fixa, os aumentos do Albumentations e o cuDNN não são determinísticos. Por isso, um novo treino dá números próximos aos da tabela, mas não idênticos.

## Referência

Esgario, J. G. M.; Krohling, R. A.; Ventura, J. A. *Deep learning for classification and severity estimation of coffee leaf biotic stress*. Computers and Electronics in Agriculture, 2020. [arXiv:1907.11561](https://arxiv.org/abs/1907.11561)
