import torch.nn as nn
import torchvision.models as models


class Model2(nn.Module):
    def __init__(self, pretrained: bool = True):
        super(Model2, self).__init__()
        # parto da pesi ImageNet per far convergere più velocemente su poche epoche
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.model = models.resnet18(weights=weights)

        # rete inizializzata da zero per vedere l'effetto del fine-tuning completo

        # sostituisco la testa finale per adattare l'output a 2 classi con dropout
        num_features = self.model.fc.in_features  # 512
        self.model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 2)
        )

    def forward(self, x):
        return self.model(x)