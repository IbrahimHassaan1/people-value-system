"""
Models/value/cnn_model.py
CNN-based feature extraction and value classification for persons.
Extracts deep features from person crops and predicts value scores
using a lightweight CNN architecture.
"""

from __future__ import annotations
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from torchvision import models
from Models.detection.yolo_model import Detection
from PIL import Image

from Utils.logger import get_logger
from Utils.config_loader import config

log = get_logger("cnn_model")


# =============================================================================
# CNN Architecture Definitions
# =============================================================================

class PersonValueCNN(nn.Module):
    """
    Lightweight CNN for person feature extraction and value prediction.
    Uses a modified MobileNetV3 or EfficientNet backbone for efficiency.
    """

    def __init__(
            self,
            input_channels: int = 3,
            hidden_dim: int = 512,
            num_classes: int = 1,  # Value score regression
            backbone: str = "mobilenet_v3_small",
            pretrained: bool = True
    ):
        super(PersonValueCNN, self).__init__()

        self.backbone_name = backbone

        # Load pretrained backbone
        if backbone == "mobilenet_v3_small":
            self.backbone = models.mobilenet_v3_small(pretrained=pretrained)
            backbone_features = 576  # MobileNetV3 Small output features
        elif backbone == "mobilenet_v3_large":
            self.backbone = models.mobilenet_v3_large(pretrained=pretrained)
            backbone_features = 960
        elif backbone == "efficientnet_b0":
            self.backbone = models.efficientnet_b0(pretrained=pretrained)
            backbone_features = 1280
        elif backbone == "resnet18":
            self.backbone = models.resnet18(pretrained=pretrained)
            backbone_features = 512
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        # Remove the classifier head
        if hasattr(self.backbone, 'classifier'):
            self.backbone.classifier = nn.Identity()
        elif hasattr(self.backbone, 'fc'):
            self.backbone.fc = nn.Identity()
        elif hasattr(self.backbone, 'head'):
            self.backbone.head = nn.Identity()

        # Custom regression head
        self.regression_head = nn.Sequential(
            nn.Linear(backbone_features, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, num_classes),
            nn.Sigmoid()  # Output in [0, 1]
        )

        # Feature dimension for embeddings
        self.embedding_dim = hidden_dim

        log.info(f"Initialized {backbone} CNN with {hidden_dim} hidden dim")

    def forward(
            self,
            x: torch.Tensor,
            return_embeddings: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the network.

        Args:
            x: Input tensor (B, C, H, W)
            return_embeddings: Whether to return feature embeddings

        Returns:
            Dictionary with 'value_score' and optionally 'embeddings'
        """
        # Extract backbone features
        features = self.backbone(x)

        # Regression head
        value_score = self.regression_head(features)

        outputs = {
            'value_score': value_score.squeeze(-1)  # (B,)
        }

        if return_embeddings:
            # Use the first linear layer output as embeddings
            embeddings = self.regression_head[0](features)
            outputs['embeddings'] = embeddings

        return outputs


class PersonClassifierCNN(nn.Module):
    """
    CNN for classifying person attributes (age, gender, activity, etc.)
    """

    def __init__(
            self,
            num_age_classes: int = 5,
            num_gender_classes: int = 2,
            num_activity_classes: int = 4,
            num_value_tiers: int = 3,  # low, mid, high
            backbone: str = "mobilenet_v3_small",
            pretrained: bool = True
    ):
        super(PersonClassifierCNN, self).__init__()

        # Load backbone
        if backbone == "mobilenet_v3_small":
            self.backbone = models.mobilenet_v3_small(pretrained=pretrained)
            backbone_features = 576
        elif backbone == "mobilenet_v3_large":
            self.backbone = models.mobilenet_v3_large(pretrained=pretrained)
            backbone_features = 960
        else:
            self.backbone = models.resnet18(pretrained=pretrained)
            backbone_features = 512

        # Remove classifier
        if hasattr(self.backbone, 'classifier'):
            self.backbone.classifier = nn.Identity()
        elif hasattr(self.backbone, 'fc'):
            self.backbone.fc = nn.Identity()

        # Shared features
        self.shared = nn.Sequential(
            nn.Linear(backbone_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3)
        )

        # Multi-task heads
        self.age_head = nn.Linear(256, num_age_classes)
        self.gender_head = nn.Linear(256, num_gender_classes)
        self.activity_head = nn.Linear(256, num_activity_classes)
        self.value_tier_head = nn.Linear(256, num_value_tiers)

        # Value score regression (additional)
        self.value_regression = nn.Linear(256, 1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.backbone(x)
        shared = self.shared(features)

        return {
            'age_logits': self.age_head(shared),
            'gender_logits': self.gender_head(shared),
            'activity_logits': self.activity_head(shared),
            'value_tier_logits': self.value_tier_head(shared),
            'value_score': torch.sigmoid(self.value_regression(shared)).squeeze(-1)
        }


# =============================================================================
# CNN Model Wrapper for Pipeline Integration
# =============================================================================

@dataclass
class CNNPersonFeatures:
    """Features extracted from a person crop using CNN."""
    track_id: int
    embedding: np.ndarray  # Feature vector
    value_score: float  # 0-1 normalized
    value_tier: str  # "low", "mid", "high"
    confidence: float
    age_prediction: Optional[int] = None
    gender_prediction: Optional[str] = None
    activity_prediction: Optional[str] = None


class CNNValueModel:
    """
    CNN-based value estimation model that extracts features from person crops
    and predicts value scores using deep learning.

    Usage:
        model = CNNValueModel()
        features = model.extract_features(person_crop, track_id)
        value_score = model.predict_value(features)
    """

    def __init__(
            self,
            model_type: str = "regression",  # "regression" or "classification"
            backbone: str = "mobilenet_v3_small",
            weights_path: Optional[str] = None,
            device: Optional[str] = None,
            input_size: Tuple[int, int] = (224, 224)
    ):
        """
        Initialize CNN value model.

        Args:
            model_type: "regression" for value score, "classification" for multi-task
            backbone: CNN backbone architecture
            weights_path: Path to pretrained weights (optional)
            device: Device to run model on ('cpu', 'cuda', 'mps')
            input_size: Input image size (height, width)
        """
        self.device = self._get_device(device)
        self.input_size = input_size
        self.model_type = model_type

        # Load model
        if model_type == "regression":
            self.model = PersonValueCNN(backbone=backbone, pretrained=True)
        elif model_type == "classification":
            self.model = PersonClassifierCNN(backbone=backbone, pretrained=True)
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        # Load custom weights if provided
        if weights_path and os.path.exists(weights_path):
            self.load_weights(weights_path)

        self.model = self.model.to(self.device)
        self.model.eval()

        # Image preprocessing transforms
        self.transform = transforms.Compose([
            transforms.Resize(input_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        # Value tier mapping
        self.tier_map = {0: "low", 1: "mid", 2: "high"}

        # Cache for embeddings to track repeat visitors
        self.embedding_cache: Dict[int, np.ndarray] = {}
        self.embedding_similarity_threshold = 0.85

        log.info(f"CNNValueModel initialized on {self.device} with {model_type} model")

    def _get_device(self, device: Optional[str]) -> str:
        """Determine the best available device."""
        if device:
            return device

        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def load_weights(self, weights_path: str) -> None:
        """Load pretrained weights."""
        try:
            state_dict = torch.load(weights_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            log.info(f"Loaded weights from {weights_path}")
        except Exception as e:
            log.error(f"Failed to load weights: {e}")

    def _preprocess_crop(self, crop: np.ndarray) -> torch.Tensor:
        """
        Preprocess a person crop for CNN input.

        Args:
            crop: BGR image crop (H, W, 3) or (H, W)

        Returns:
            Preprocessed tensor (1, 3, H, W)
        """
        # Convert BGR to RGB
        if len(crop.shape) == 3 and crop.shape[2] == 3:
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        else:
            crop_rgb = crop

        # Convert to PIL Image
        if isinstance(crop_rgb, np.ndarray):
            crop_pil = Image.fromarray(crop_rgb)
        else:
            crop_pil = crop_rgb

        # Apply transforms
        tensor = self.transform(crop_pil).unsqueeze(0)
        return tensor.to(self.device)

    def extract_features(
            self,
            crop: np.ndarray,
            track_id: int,
            return_embedding: bool = True
    ) -> Optional[CNNPersonFeatures]:
        """
        Extract CNN features from a person crop.

        Args:
            crop: BGR image crop of person
            track_id: Track ID for caching
            return_embedding: Whether to return feature embeddings

        Returns:
            CNNPersonFeatures or None if extraction fails
        """
        if crop is None or crop.size == 0:
            return None

        try:
            # Preprocess
            tensor = self._preprocess_crop(crop)

            # Forward pass
            with torch.no_grad():
                outputs = self.model(tensor, return_embeddings=return_embedding)

            # Extract results
            value_score = float(outputs['value_score'].cpu().numpy()[0])

            # Get embedding
            embedding = None
            if return_embedding and 'embeddings' in outputs:
                embedding = outputs['embeddings'].cpu().numpy()[0]

                # Cache embedding for repeat visitor detection
                self.embedding_cache[track_id] = embedding

            # Determine tier
            value_tier = self._get_tier(value_score)

            # Extract additional predictions for classification model
            age_pred = None
            gender_pred = None
            activity_pred = None

            if self.model_type == "classification" and hasattr(outputs, 'age_logits'):
                age_pred = self._predict_age(outputs['age_logits'])
                gender_pred = self._predict_gender(outputs['gender_logits'])
                activity_pred = self._predict_activity(outputs['activity_logits'])

            return CNNPersonFeatures(
                track_id=track_id,
                embedding=embedding if embedding is not None else np.array([]),
                value_score=value_score,
                value_tier=value_tier,
                confidence=float(outputs.get('confidence', 0.85)),
                age_prediction=age_pred,
                gender_prediction=gender_pred,
                activity_prediction=activity_pred
            )

        except Exception as e:
            log.error(f"Feature extraction failed for track {track_id}: {e}")
            return None

    def _get_tier(self, score: float) -> str:
        """Convert score to tier."""
        if score >= 0.7:
            return "high"
        elif score >= 0.4:
            return "mid"
        return "low"

    def _predict_age(self, logits: torch.Tensor) -> int:
        """Predict age from logits."""
        probs = F.softmax(logits, dim=-1)
        return int(torch.argmax(probs, dim=-1).cpu().numpy()[0])

    def _predict_gender(self, logits: torch.Tensor) -> str:
        """Predict gender from logits."""
        probs = F.softmax(logits, dim=-1)
        pred = int(torch.argmax(probs, dim=-1).cpu().numpy()[0])
        return "male" if pred == 0 else "female"

    def _predict_activity(self, logits: torch.Tensor) -> str:
        """Predict activity from logits."""
        activity_map = {0: "standing", 1: "walking", 2: "shopping", 3: "checking_out"}
        probs = F.softmax(logits, dim=-1)
        pred = int(torch.argmax(probs, dim=-1).cpu().numpy()[0])
        return activity_map.get(pred, "unknown")

    def is_return_visitor(
            self,
            embedding: np.ndarray,
            threshold: Optional[float] = None
    ) -> Tuple[bool, int]:
        """
        Check if a person is a return visitor by comparing embeddings.

        Args:
            embedding: Feature embedding to compare
            threshold: Similarity threshold (default: 0.85)

        Returns:
            (is_return, matched_track_id)
        """
        if threshold is None:
            threshold = self.embedding_similarity_threshold

        if len(self.embedding_cache) == 0:
            return False, -1

        best_similarity = 0.0
        best_match = -1

        for track_id, cached_embedding in self.embedding_cache.items():
            # Cosine similarity
            similarity = np.dot(embedding, cached_embedding) / (
                    np.linalg.norm(embedding) * np.linalg.norm(cached_embedding) + 1e-8
            )

            if similarity > best_similarity:
                best_similarity = similarity
                best_match = track_id

        return best_similarity >= threshold, best_match

    def batch_extract(
            self,
            crops: List[np.ndarray],
            track_ids: List[int]
    ) -> List[Optional[CNNPersonFeatures]]:
        """
        Batch extract features from multiple crops.

        Args:
            crops: List of person crops
            track_ids: List of track IDs

        Returns:
            List of CNNPersonFeatures (None for failed extractions)
        """
        results = []
        for crop, tid in zip(crops, track_ids):
            features = self.extract_features(crop, tid)
            results.append(features)
        return results

    def reset_cache(self) -> None:
        """Reset the embedding cache."""
        self.embedding_cache.clear()
        log.info("CNN embedding cache cleared")


# =============================================================================
# Integration with existing ValueModel
# =============================================================================

class CNNEnhancedValueModel:
    """
    Enhanced value model that combines CNN-based predictions with
    traditional rule-based scoring from ValueModel.
    """

    def __init__(
            self,
            cnn_model: Optional[CNNValueModel] = None,
            cnn_weight: float = 0.5,  # Weight for CNN vs rule-based
            **kwargs
    ):
        """
        Initialize enhanced value model.

        Args:
            cnn_model: Existing CNN model instance
            cnn_weight: Weight for CNN predictions (0-1)
            **kwargs: Passed to CNNValueModel if no cnn_model provided
        """
        self.cnn_model = cnn_model or CNNValueModel(**kwargs)
        self.cnn_weight = cnn_weight

        # Import rule-based model (avoid circular import)
        from Models.value.value_model import ValueModel
        self.rule_model = ValueModel()

        log.info(f"CNNEnhancedValueModel initialized with CNN weight {cnn_weight}")

    def predict_value(
            self,
            track_id: int,
            crop: Optional[np.ndarray] = None,
            dwell_seconds: float = 0.0,
            current_zone: str = "unknown",
            return_visitor: bool = False
    ) -> Dict[str, any]:
        """
        Combined prediction using both CNN and rule-based approaches.

        Returns:
            Dictionary with value_score, tier, confidence, features
        """
        # Rule-based score
        rule_result = self.rule_model.score(
            track_id=track_id,
            dwell_seconds=dwell_seconds,
            current_zone=current_zone,
            return_visitor=return_visitor
        )

        # CNN score (if crop provided)
        cnn_score = None
        cnn_features = None
        is_return = False
        matched_id = -1

        if crop is not None:
            features = self.cnn_model.extract_features(crop, track_id)
            if features:
                cnn_score = features.value_score * 100  # Scale to 0-100
                cnn_features = features

                # Check for return visitor using CNN embeddings
                if features.embedding is not None and len(features.embedding) > 0:
                    is_return, matched_id = self.cnn_model.is_return_visitor(
                        features.embedding
                    )

        # Combine scores
        if cnn_score is not None:
            # Weighted average
            combined_score = (
                    (1 - self.cnn_weight) * rule_result.value_score +
                    self.cnn_weight * cnn_score
            )
            confidence = 0.5 + 0.5 * self.cnn_weight  # Higher confidence with CNN
        else:
            combined_score = rule_result.value_score
            confidence = 0.5

        # Determine tier
        tier = self._get_tier_from_score(combined_score)

        return {
            'track_id': track_id,
            'value_score': round(combined_score, 1),
            'tier': tier,
            'confidence': confidence,
            'rule_score': rule_result.value_score,
            'cnn_score': cnn_score,
            'return_visitor': is_return,
            'matched_track_id': matched_id,
            'cnn_features': cnn_features
        }

    def _get_tier_from_score(self, score: float) -> str:
        if score >= 70:
            return "high"
        elif score >= 40:
            return "mid"
        return "low"


# =============================================================================
# Utility Functions
# =============================================================================

import cv2  # Import here to avoid circular imports


def crop_person(frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
    """
    Extract person crop from frame with some padding.

    Args:
        frame: BGR image
        bbox: (x1, y1, x2, y2) bounding box

    Returns:
        Cropped person image
    """
    x1, y1, x2, y2 = bbox

    # Add padding (10%)
    pad_w = int((x2 - x1) * 0.1)
    pad_h = int((y2 - y1) * 0.1)

    x1 = max(0, x1 - pad_w)
    y1 = max(0, y1 - pad_h)
    x2 = min(frame.shape[1], x2 + pad_w)
    y2 = min(frame.shape[0], y2 + pad_h)

    crop = frame[y1:y2, x1:x2]
    return crop

def detect(self, frame: np.ndarray) -> List[Detection]:
    """Run inference on *frame* and return a list of person detections."""
    results = self._model.predict(
        frame,conf=self._conf,iou=self._iou,device=self._device,classes=self._classes,verbose=False,
        )
    detections: List[Detection] = []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            conf = float(box.conf[0].cpu().numpy())
            cls  = int(box.cls[0].cpu().numpy())
            detections.append(Detection(
                bbox=(x1, y1, x2, y2),
                confidence=conf,
                class_id=cls,
                ))


    return detections

def warmup(self, frame: np.ndarray | None = None) -> None:
    """Optional warm-up pass so the first real frame is not slow."""
    dummy = frame if frame is not None else np.zeros((640, 640, 3), dtype=np.uint8)
    self.detect(dummy)
    log.debug("CNN warmup complete")


def save_model_checkpoint(
        model: nn.Module,
        path: str,
        optimizer_state: Optional[Dict] = None
) -> None:
    """Save model checkpoint."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        'model_state_dict': model.state_dict(),
        'model_type': model.__class__.__name__
    }
    if optimizer_state:
        checkpoint['optimizer_state'] = optimizer_state

    torch.save(checkpoint, path)
    log.info(f"Model checkpoint saved to {path}")


def load_model_checkpoint(
        model: nn.Module,
        path: str,
        device: str = "cpu"
) -> nn.Module:
    """Load model checkpoint."""
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    log.info(f"Model checkpoint loaded from {path}")
    return model