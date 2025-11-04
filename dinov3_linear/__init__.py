"""
DINOv3 Linear Classification for BigEarthNet v2.0

A modular implementation for training and testing DINOv3-based
linear classifiers on BigEarthNet v2.0 using metadata-based splits.
"""

from dataloader import (
    BIGEARTHNET_LABELS,
    LABEL_TO_NAME,
    BigEarthNetDataset,
    BigEarthNetLMDBDataset,
    BigEarthNetMetadataLoader,
    create_dataloaders
)

from model import (
    DINOv3LinearClassifier,
    load_dinov3_model,
    create_classifier
)

from utils import (
    compute_multilabel_metrics,
    evaluate_classifier,
    find_best_threshold,
    print_metrics
)

__version__ = "1.0.0"

