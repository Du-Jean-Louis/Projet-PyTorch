import torch
import torchvision
from torch import nn
import matplotlib.pyplot as plt
from torchmetrics import ConfusionMatrix
import random

def plot_images(dataset, n, classes : list[str] = [], model: nn.Module = None):
    """Affiche un dataset composé d'images au format ColorxHeightxWidth"""

    with torch.inference_mode():
        if n > 10:
            n = 10
            print(f"Pour des raisons d'affichages, on se fixe 10 images maximum")

        try :
            # Tirage de n images aléatoires
            random_samples_idx = random.sample(range(len(dataset)), k=n)
        except :
            raise ValueError("Pas assez d'images disponibles")

        plt.figure(figsize=(20, 8))

        # 6. Loop through samples and display random samples 
        for i, targ_sample in enumerate(random_samples_idx):
            targ_image, targ_label = dataset[targ_sample][0], dataset[targ_sample][1]
            if model is not None:
                pred_label = torch.argmax(model(targ_image.unsqueeze(dim=0)),dim=1)

            # Inversion pour affichage
            targ_image_adjust = targ_image.permute(1, 2, 0)

            plt.subplot(1, n, i+1)
            plt.imshow(targ_image_adjust)
            plt.axis("off")
            title = ""
            if classes:
                title = f"class: {classes[targ_label]}"
                if model is not None:
                    title += f"\nPred class: {classes[pred_label]}"
            plt.title(title)           

def plot_confusion_matrix(model: torch.nn.Module,
                          dataset: torchvision.datasets):
  """
  Affiche la matrice de confusion
  Entrées : 
  model : modèle utilisé pour la prédiction
  dataset : données sur lesquelles on effectue la prédiction
  """
  y_preds = []
  model.eval()
  with torch.inference_mode():
    for X, y in dataset:
      y_logit = model(X.unsqueeze(dim=0))
      y_pred = torch.softmax(y_logit, dim=1).argmax(dim=1)
      y_preds.append(y_pred)
  y_pred_tensor = torch.cat(y_preds)
  confmat = ConfusionMatrix(num_classes=len(dataset.classes), task='multiclass')
  confmat_tensor = confmat(preds=y_pred_tensor,
                          target=torch.Tensor(dataset.targets))

  confmat.plot()

def plot_results(results):
    """Tracer les courbes de loss et d'accuracy"""
    fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(10,6))
    axs[0].plot(results["train_loss"],color="r",label="train_loss")
    axs[0].plot(results["test_loss"],color="b",label="test_loss")
    axs[0].legend()
    axs[0].set_xlabel("Epochs")
    axs[0].set_ylabel("Loss")

    axs[1].plot(results["train_acc"],color="r",label="train_accuracy")
    axs[1].plot(results["test_acc"],color="b",label="test_accuracy")
    axs[1].legend()
    axs[1].set_xlabel("Epochs")
    axs[1].set_ylabel("Accuracy")

    plt.show()