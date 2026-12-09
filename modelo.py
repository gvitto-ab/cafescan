"""CNN multitarefa: backbone pré-treinado do timm com 2 cabeças (estresse e severidade).

    from modelo import CafeScanNet
    modelo = CafeScanNet("efficientnetv2_s")
    logits_estresse, logits_severidade = modelo(imagens)   # imagens: (N, 3, H, W) de dados.transformacoes
"""
import timm
from torch import nn

from dados import ESTRESSES, SEVERIDADES

# Pesos do ImageNet que esperam a mesma normalização do A.Normalize() de dados.py (média e desvio do ImageNet).
# A EfficientNetV2-S oficial (tf_efficientnetv2_s) espera média 0,5 e desvio 0,5, por isso usamos a versão do timm.
BACKBONES = {
    "efficientnetv2_s": "efficientnetv2_rw_s.ra2_in1k",
    "convnext_tiny": "convnext_tiny.fb_in22k_ft_in1k",
}


class CafeScanNet(nn.Module):
    """Backbone compartilhado -> pooling global -> cabeça de estresse (5) e cabeça de severidade (5)."""

    def __init__(self, backbone="efficientnetv2_s", pretrained=True, dropout=0.2):
        super().__init__()
        self.backbone = timm.create_model(BACKBONES[backbone], pretrained=pretrained, num_classes=0)
        atributos = self.backbone.num_features
        self.cabeca_estresse = nn.Sequential(nn.Dropout(dropout), nn.Linear(atributos, len(ESTRESSES)))
        self.cabeca_severidade = nn.Sequential(nn.Dropout(dropout), nn.Linear(atributos, len(SEVERIDADES)))

    def forward(self, imagens):
        return self.cabecas(self.mapa(imagens))

    def mapa(self, imagens):
        """Mapa de atributos da última camada convolucional, (N, C, h, w). É dele que sai o Grad-CAM."""
        return self.backbone.forward_features(imagens)

    def cabecas(self, mapa):
        vetor = self.backbone.forward_head(mapa, pre_logits=True)  # pooling global (+ norma, na ConvNeXt)
        return self.cabeca_estresse(vetor), self.cabeca_severidade(vetor)

    def congelar_backbone(self, congelar=True):
        self.backbone.requires_grad_(not congelar)
