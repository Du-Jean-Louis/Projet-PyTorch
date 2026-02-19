# Modèles simples pouvant être utilisés
import torch
from torch import nn

class TinyVGG(nn.Module):
    """
    Modèle TinyVGG : Modèle simple de classification d'image
    Entrées : 
    input_shape : nombre de canaux de couleurs (3 pour RGB)
    hidden_units : nombre de neuronnes par couche
    output_shape : nombre de classes possibles
    image_height_reduc : nombre de pixels en hauteur / 4 (2 fois maxpool)
    image_width_reduc : nombre de pixels en largeur / 4 
    """
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int, image_height_reduc: int, image_width_reduc: int) -> None:
        super().__init__()
        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(input_shape, hidden_units, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2) 
        )
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=hidden_units*image_height_reduc*image_width_reduc,
                      out_features=output_shape)
        )

    def forward(self, x: torch.Tensor):
        x = self.conv_block_1(x)
        # print(x.shape)
        x = self.conv_block_2(x)
        # print(x.shape)
        x = self.classifier(x)
        # print(x.shape)
        return x
