import torch.nn as nn
import torchvision.models as models


class Model1(nn.Module):
    def __init__(self, pretrained=True):
        super(Model1, self).__init__()

        if pretrained:
            # parto da pesi ImageNet per far convergere più velocemente su poche epoche
            self.model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        else:
            # rete inizializzata da zero per vedere l'effetto del fine-tuning completo
            self.model = models.efficientnet_b0(weights=None)


        # sostituisco la testa finale per adattare l'output a 2 classi con dropout
        num_features = self.model.classifier[1].in_features 
        self.model.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 2)
        )

    def forward(self, x):
        return self.model(x)