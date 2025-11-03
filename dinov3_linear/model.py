"""
Model definitions for DINOv3-based linear classification.
"""

import torch
import torch.nn as nn
from transformers import AutoImageProcessor, AutoModel

from dataloader import BIGEARTHNET_LABELS


class DINOv3LinearClassifier(nn.Module):
    """
    Linear classifier on top of DINOv3 features for land type classification.
    """
    def __init__(self, feature_dim, num_classes):
        super(DINOv3LinearClassifier, self).__init__()
        self.classifier = nn.Linear(feature_dim, num_classes)
        
    def forward(self, x):
        return self.classifier(x)


def load_dinov3_model(model_name="facebook/dinov3-vits16-pretrain-lvd1689m", device='cuda'):
    """
    Load DINOv3 model and processor.
    
    Args:
        model_name: Hugging Face model name
        device: Device to load model on
    
    Returns:
        tuple: (processor, model)
    """
    print(f"Loading DINOv3 model: {model_name}")
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model = model.to(device)
    model.eval()
    print(f"Model loaded on {device}")
    return processor, model


def create_classifier(feature_dim=384, num_classes=None, device='cuda'):
    """
    Create linear classifier.
    
    Args:
        feature_dim: DINOv3 feature dimension (384 for dinov3-vits16)
        num_classes: Number of classes (default: len(BIGEARTHNET_LABELS))
        device: Device to create classifier on
    
    Returns:
        classifier: DINOv3LinearClassifier instance
    """
    if num_classes is None:
        num_classes = len(BIGEARTHNET_LABELS)
    
    classifier = DINOv3LinearClassifier(feature_dim, num_classes)
    classifier = classifier.to(device)
    return classifier

