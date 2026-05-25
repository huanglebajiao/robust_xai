import torch
import torch.nn as nn
from torchvision import models, transforms
from robustbench import load_model
from captum.attr import LayerGradCam
import numpy as np
from art.estimators.classification import PyTorchClassifier
from art.attacks.evasion import FastGradientMethod, ProjectedGradientDescent, AutoProjectedGradientDescent, SquareAttack
from PIL import Image
import cv2

class RobustXAIBuilder:
    def __init__(self, model_type='standard'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_type = model_type

        self.norm_mean = torch.tensor([0.485, 0.456, 0.406]).to(self.device).view(1, 3, 1, 1)
        self.norm_std = torch.tensor([0.229, 0.224, 0.225]).to(self.device).view(1, 3, 1, 1)

        if model_type == 'standard':
            self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1).to(self.device)
        else:
            self.model = load_model(model_name='Wong2020Fast', dataset='imagenet', threat_model='Linf').to(self.device)

        self.model.eval()

        class WrappedModel(nn.Module):
            def __init__(self, base_model, mean, std, apply_norm):
                super().__init__()
                self.base_model = base_model
                self.mean = mean
                self.std = std
                self.apply_norm = apply_norm
            def forward(self, x):
                if self.apply_norm:
                    x = (x - self.mean) / self.std
                return self.base_model(x)

        self.wrapped_model = WrappedModel(self.model, self.norm_mean, self.norm_std, model_type == 'standard')

        self.art_classifier = PyTorchClassifier(
            model=self.wrapped_model, loss=nn.CrossEntropyLoss(),
            input_shape=(3, 224, 224), nb_classes=1000,
            preprocessing=None, clip_values=(0.0, 1.0),
            device_type=self.device.type
        )
        self.lgc = LayerGradCam(self.model, self._get_last_conv(self.model))

    def _get_last_conv(self, model):
        last_conv = None
        for m in model.modules():
            if isinstance(m, nn.Conv2d): last_conv = m
        return last_conv

    def process_image(self, img_input):
        if isinstance(img_input, (Image.Image, np.ndarray)):
            img = img_input if isinstance(img_input, Image.Image) else Image.fromarray(img_input)
            img = img.convert('RGB')
        else:
            img = Image.open(img_input).convert('RGB')
        transform = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()
        ])
        return transform(img).unsqueeze(0).to(self.device), img

    def attack(self, method, inputs, eps):
        x_np = inputs.cpu().detach().numpy()
        if method == "FGSM (基础白盒)":
            attacker = FastGradientMethod(estimator=self.art_classifier, eps=eps)
        elif method == "PGD (多步白盒)":
            attacker = ProjectedGradientDescent(estimator=self.art_classifier, eps=eps, eps_step=max(eps/10, 0.001), max_iter=50)
        elif method == "APGD (自适应白盒)":
            attacker = AutoProjectedGradientDescent(estimator=self.art_classifier, eps=eps, max_iter=100)
        elif method == "Square Attack (黑盒盲打)":
            attacker = SquareAttack(estimator=self.art_classifier, eps=eps, max_iter=100)
            with torch.no_grad():
                y = np.argmax(self.art_classifier.predict(x_np), axis=1)
            return torch.from_numpy(attacker.generate(x=x_np, y=y)).to(self.device)
        else:
            return inputs
        return torch.from_numpy(attacker.generate(x=x_np)).to(self.device)

    def get_diagnosis(self, input_tensor, target_idx):
        with torch.no_grad():
            logits = self.wrapped_model(input_tensor)
            probs = torch.softmax(logits, dim=1)
            conf = probs[0, target_idx].item()
            pred_idx = torch.argmax(probs, dim=1).item()
            diag_input = (input_tensor - self.norm_mean) / self.norm_std if self.model_type == 'standard' else input_tensor

        attr = self.lgc.attribute(diag_input, target=target_idx)
        hm = LayerGradCam.interpolate(attr, (224, 224)).squeeze().cpu().detach().numpy()
        hm = (hm - hm.min()) / (hm.max() - hm.min() + 1e-8)
        return conf, hm, pred_idx

    def calculate_metrics(self, clean_hm, adv_hm, threshold=0.5):
        def get_centroid(hm):
            mask = hm > (hm.max() * threshold)
            coords = np.argwhere(mask)
            return coords.mean(axis=0) if len(coords) > 0 else np.array([0, 0])
        drift = np.linalg.norm(get_centroid(clean_hm) - get_centroid(adv_hm))
        m1, m2 = clean_hm > (clean_hm.max()*threshold), adv_hm > (adv_hm.max()*threshold)
        iou = np.logical_and(m1, m2).sum() / (np.logical_or(m1, m2).sum() + 1e-8)
        return float(drift), float(iou)

    def overlay_heatmap(self, img, hm):
        img_res = np.array(img.resize((224, 224)))
        heatmap_color = cv2.applyColorMap(np.uint8(255 * hm), cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
        return cv2.addWeighted(img_res, 0.5, heatmap_color, 0.5, 0)