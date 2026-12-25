"""
Models/value/hybrid_model.py
Hybrid model combining CNN backbone with Transformer attention for
person value estimation. Uses visual features and temporal context.
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
from Models.detection.cnn_model import CNNEnhancedValueModel, CNNValueModel, Detection

from Utils.logger import get_logger
from Utils.config_loader import config

log = get_logger("hybrid_model")


# =============================================================================
# Transformer Components
# =============================================================================

class PositionalEncoding(nn.Module):
    """
    Positional encoding for transformer attention.
    """

    def __init__(self, d_model: int, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() *
            (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)

        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:x.size(0), :]


class TemporalTransformer(nn.Module):
    """
    Transformer encoder for processing temporal sequences of person features.
    """

    def __init__(
            self,
            d_model: int = 512,
            nhead: int = 8,
            num_layers: int = 4,
            dim_feedforward: int = 2048,
            dropout: float = 0.1
    ):
        super(TemporalTransformer, self).__init__()

        self.d_model = d_model

        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model)

        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)

        # Layer norm
        self.norm = nn.LayerNorm(d_model)

        log.info(f"TemporalTransformer initialized: d_model={d_model}, layers={num_layers}")

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: Input tensor (B, T, D)
            mask: Attention mask (T, T)

        Returns:
            Transformed features (B, T, D)
        """
        # Add positional encoding
        x = self.pos_encoder(x)

        # Apply transformer
        x = self.transformer(x, mask=mask)
        x = self.norm(x)

        return x


class CrossModalAttention(nn.Module):
    """
    Cross-modal attention between visual features and temporal features.
    """

    def __init__(self, d_model: int = 512, nhead: int = 8):
        super(CrossModalAttention, self).__init__()

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            batch_first=True
        )

        self.visual_proj = nn.Linear(d_model, d_model)
        self.temporal_proj = nn.Linear(d_model, d_model)

    def forward(
            self,
            visual_features: torch.Tensor,
            temporal_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Cross-modal attention.

        Args:
            visual_features: (B, D) or (B, T, D)
            temporal_features: (B, T, D)

        Returns:
            Fused features (B, D)
        """
        # Project features
        visual_proj = self.visual_proj(visual_features)
        temporal_proj = self.temporal_proj(temporal_features)

        # Cross-attention: use temporal as query, visual as key/value
        fused, _ = self.cross_attn(
            query=visual_proj.unsqueeze(1),  # (B, 1, D)
            key=temporal_proj,
            value=temporal_proj
        )

        return fused.squeeze(1)  # (B, D)


# =============================================================================
# Hybrid Model Architecture
# =============================================================================

class HybridPersonValueModel(nn.Module):
    """
    Hybrid model combining CNN visual features with Transformer temporal context.

    Architecture:
        1. CNN backbone extracts visual features from person crops
        2. Temporal transformer processes sequence of features over time
        3. Cross-modal attention fuses visual and temporal representations
        4. Regression head predicts value score
    """

    def __init__(
            self,
            visual_backbone: str = "mobilenet_v3_small",
            temporal_dim: int = 512,
            num_transformer_layers: int = 3,
            num_heads: int = 8,
            max_sequence_length: int = 100,
            dropout: float = 0.1,
            pretrained: bool = True
    ):
        super(HybridPersonValueModel, self).__init__()

        self.max_sequence_length = max_sequence_length

        # ===== Visual Backbone (CNN) =====
        if visual_backbone == "mobilenet_v3_small":
            backbone = models.mobilenet_v3_small(pretrained=pretrained)
            visual_dim = 576
        elif visual_backbone == "mobilenet_v3_large":
            backbone = models.mobilenet_v3_large(pretrained=pretrained)
            visual_dim = 960
        elif visual_backbone == "efficientnet_b0":
            backbone = models.efficientnet_b0(pretrained=pretrained)
            visual_dim = 1280
        elif visual_backbone == "resnet18":
            backbone = models.resnet18(pretrained=pretrained)
            visual_dim = 512
        else:
            raise ValueError(f"Unsupported backbone: {visual_backbone}")

        # Remove classifier head
        if hasattr(backbone, 'classifier'):
            backbone.classifier = nn.Identity()
        elif hasattr(backbone, 'fc'):
            backbone.fc = nn.Identity()
        elif hasattr(backbone, 'head'):
            backbone.head = nn.Identity()

        self.visual_backbone = backbone

        # Projection to temporal dimension
        self.visual_projection = nn.Linear(visual_dim, temporal_dim)

        # ===== Temporal Transformer =====
        self.temporal_transformer = TemporalTransformer(
            d_model=temporal_dim,
            nhead=num_heads,
            num_layers=num_transformer_layers,
            dim_feedforward=temporal_dim * 2,
            dropout=dropout
        )

        # ===== Cross-Modal Fusion =====
        self.cross_modal = CrossModalAttention(
            d_model=temporal_dim,
            nhead=num_heads
        )

        # ===== Regression Head =====
        self.regression_head = nn.Sequential(
            nn.Linear(temporal_dim, temporal_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(temporal_dim // 2, temporal_dim // 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(temporal_dim // 4, 1),
            nn.Sigmoid()
        )

        # ===== Activity/Behavior Classification Heads =====
        self.activity_head = nn.Sequential(
            nn.Linear(temporal_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, 6)  # 6 activity classes
        )

        self.engagement_head = nn.Sequential(
            nn.Linear(temporal_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Sigmoid()  # Engagement score 0-1
        )

        log.info(f"HybridPersonValueModel initialized with {visual_backbone} backbone")

    def forward(
            self,
            visual_inputs: torch.Tensor,  # (B, C, H, W)
            temporal_features: torch.Tensor,  # (B, T, D) - historical features
            attention_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through hybrid model.

        Args:
            visual_inputs: Current person crop
            temporal_features: Sequence of historical features (B, T, D)
            attention_mask: Mask for temporal sequence

        Returns:
            Dictionary with predictions
        """
        # ===== Extract visual features =====
        visual_features = self.visual_backbone(visual_inputs)
        visual_features = self.visual_projection(visual_features)

        # ===== Process temporal sequence =====
        if temporal_features is not None:
            temporal_out = self.temporal_transformer(temporal_features, attention_mask)

            # Use last timestep or average pooling
            temporal_pooled = temporal_out.mean(dim=1)  # (B, D)
        else:
            temporal_pooled = visual_features

        # ===== Cross-modal fusion =====
        fused_features = self.cross_modal(
            visual_features=visual_features,
            temporal_features=temporal_out if temporal_features is not None else temporal_pooled.unsqueeze(1)
        )

        # ===== Predictions =====
        value_score = self.regression_head(fused_features)
        activity_logits = self.activity_head(fused_features)
        engagement_score = self.engagement_head(fused_features)

        return {
            'value_score': value_score.squeeze(-1),  # (B,)
            'activity_logits': activity_logits,  # (B, 6)
            'engagement_score': engagement_score.squeeze(-1),  # (B,)
            'fused_features': fused_features,  # (B, D)
            'visual_features': visual_features,  # (B, D)
            'temporal_features': temporal_pooled,  # (B, D)
        }


# =============================================================================
# Hybrid Model Wrapper for Pipeline Integration
# =============================================================================

@dataclass
class PersonTrajectory:
    """Temporal trajectory for a tracked person."""
    track_id: int
    features: List[np.ndarray]  # Feature history
    timestamps: List[float]
    bboxes: List[Tuple[int, int, int, int]]
    zones: List[str]

    def add_frame(
            self,
            feature: np.ndarray,
            timestamp: float,
            bbox: Tuple[int, int, int, int],
            zone: str
    ) -> None:
        self.features.append(feature)
        self.timestamps.append(timestamp)
        self.bboxes.append(bbox)
        self.zones.append(zone)

    def get_sequence(self, max_len: int = 100) -> np.ndarray:
        """Get feature sequence padded/truncated to max_len."""
        seq = np.array(self.features[-max_len:])
        if len(seq) < max_len:
            pad = np.zeros((max_len - len(seq), seq.shape[1]))
            seq = np.vstack([pad, seq])
        return seq

    @property
    def length(self) -> int:
        return len(self.features)


@dataclass
class HybridPrediction:
    """Prediction result from hybrid model."""
    track_id: int
    value_score: float
    value_tier: str
    activity: str
    engagement_score: float
    confidence: float
    trajectory_length: int


class HybridValueModel:
    """
    Hybrid model wrapper for the pipeline that uses CNN + Transformer
    to predict person value based on visual appearance and temporal behavior.
    """

    def __init__(
            self,
            model_path: Optional[str] = None,
            device: Optional[str] = None,
            input_size: Tuple[int, int] = (224, 224),
            max_trajectory_length: int = 100,
            feature_dim: int = 512,
    ):
        """
        Initialize hybrid value model.

        Args:
            model_path: Path to pretrained model weights
            device: Device to run model on
            input_size: Input image size
            max_trajectory_length: Maximum history to keep
            feature_dim: Feature dimension
        """
        self.device = self._get_device(device)
        self.input_size = input_size
        self.max_trajectory_length = max_trajectory_length
        self.feature_dim = feature_dim

        # Initialize model
        self.model = HybridPersonValueModel(
            visual_backbone="mobilenet_v3_small",
            temporal_dim=feature_dim,
            num_transformer_layers=3,
            num_heads=8,
            max_sequence_length=max_trajectory_length
        )

        # Load weights
        if model_path and os.path.exists(model_path):
            self.load_weights(model_path)

        self.model = self.model.to(self.device)
        self.model.eval()

        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize(input_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        # Trajectory cache
        self.trajectories: Dict[int, PersonTrajectory] = {}

        # Activity mapping
        self.activity_map = {
            0: "entering",
            1: "walking",
            2: "browsing",
            3: "examining",
            4: "checkout",
            5: "exiting"
        }

        log.info(f"HybridValueModel initialized on {self.device}")

    def _get_device(self, device: Optional[str]) -> str:
        """Determine best available device."""
        if device:
            return device

        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def load_weights(self, model_path: str) -> None:
        """Load pretrained weights."""
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            log.info(f"Loaded hybrid model weights from {model_path}")
        except Exception as e:
            log.error(f"Failed to load hybrid model weights: {e}")

    def _preprocess_crop(self, crop: np.ndarray) -> torch.Tensor:
        """Preprocess crop for model input."""
        if len(crop.shape) == 3 and crop.shape[2] == 3:
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        else:
            crop_rgb = crop

        if isinstance(crop_rgb, np.ndarray):
            crop_pil = Image.fromarray(crop_rgb)
        else:
            crop_pil = crop_rgb

        tensor = self.transform(crop_pil).unsqueeze(0)
        return tensor.to(self.device)

    def update_trajectory(
            self,
            track_id: int,
            crop: np.ndarray,
            bbox: Tuple[int, int, int, int],
            zone: str,
            timestamp: float
    ) -> np.ndarray:
        """
        Update trajectory with new observation and extract features.

        Args:
            track_id: Person track ID
            crop: Person crop image
            bbox: Bounding box
            zone: Current zone
            timestamp: Current timestamp

        Returns:
            Feature vector for the current observation
        """
        # Extract feature
        tensor = self._preprocess_crop(crop)
        with torch.no_grad():
            visual_feat = self.model.visual_backbone(tensor)
            visual_feat = self.model.visual_projection(visual_feat)
            feature = visual_feat.cpu().numpy()[0]

        # Update or create trajectory
        if track_id not in self.trajectories:
            self.trajectories[track_id] = PersonTrajectory(
                track_id=track_id,
                features=[],
                timestamps=[],
                bboxes=[],
                zones=[]
            )

        trajectory = self.trajectories[track_id]
        trajectory.add_frame(feature, timestamp, bbox, zone)

        # Trim if too long
        if len(trajectory.features) > self.max_trajectory_length:
            trajectory.features = trajectory.features[-self.max_trajectory_length:]
            trajectory.timestamps = trajectory.timestamps[-self.max_trajectory_length:]
            trajectory.bboxes = trajectory.bboxes[-self.max_trajectory_length:]
            trajectory.zones = trajectory.zones[-self.max_trajectory_length:]

        return feature

    def predict(
            self,
            track_id: int,
            crop: np.ndarray,
            bbox: Tuple[int, int, int, int],
            zone: str,
            timestamp: float
    ) -> Optional[HybridPrediction]:
        """
        Predict value and behavior for a person.

        Args:
            track_id: Person track ID
            crop: Current person crop
            bbox: Bounding box
            zone: Current zone
            timestamp: Current timestamp

        Returns:
            HybridPrediction or None if prediction fails
        """
        try:
            # Update trajectory and get current feature
            feature = self.update_trajectory(track_id, crop, bbox, zone, timestamp)

            # Get trajectory sequence
            trajectory = self.trajectories[track_id]
            seq = trajectory.get_sequence(self.max_trajectory_length)

            # Prepare inputs for model
            visual_tensor = self._preprocess_crop(crop)
            temporal_tensor = torch.tensor(seq, dtype=torch.float32).unsqueeze(0).to(self.device)  # (1, T, D)

            # Forward pass
            with torch.no_grad():
                outputs = self.model(
                    visual_inputs=visual_tensor,
                    temporal_features=temporal_tensor
                )

            # Extract predictions
            value_score = float(outputs['value_score'].cpu().numpy()[0]) * 100  # Scale to 0-100
            engagement = float(outputs['engagement_score'].cpu().numpy()[0])
            activity_probs = F.softmax(outputs['activity_logits'], dim=-1)
            activity_idx = int(torch.argmax(activity_probs, dim=-1).cpu().numpy()[0])
            confidence = float(torch.max(activity_probs).cpu().numpy()[0])

            # Map to tier
            tier = self._get_tier(value_score)

            # Get activity label
            activity = self.activity_map.get(activity_idx, "unknown")

            return HybridPrediction(
                track_id=track_id,
                value_score=round(value_score, 1),
                value_tier=tier,
                activity=activity,
                engagement_score=round(engagement, 3),
                confidence=round(confidence, 3),
                trajectory_length=trajectory.length
            )

        except Exception as e:
            log.error(f"Hybrid prediction failed for track {track_id}: {e}")
            return None

    def _get_tier(self, score: float) -> str:
        if score >= 70:
            return "high"
        elif score >= 40:
            return "mid"
        return "low"

    def clear_trajectory(self, track_id: int) -> None:
        """Remove trajectory for a person."""
        if track_id in self.trajectories:
            del self.trajectories[track_id]

    def clear_all_trajectories(self) -> None:
        """Clear all trajectories."""
        self.trajectories.clear()
        log.info("Cleared all trajectories")


# =============================================================================
# Ensemble Model - Combines CNN, Hybrid, and Rule-Based Predictions
# =============================================================================

@dataclass
class EnsemblePrediction:
    """Ensemble prediction result."""
    track_id: int
    value_score: float
    value_tier: str
    activity: str
    engagement_score: float
    confidence: float
    model_weights: Dict[str, float]
    individual_scores: Dict[str, float]


class EnsembleValueModel:
    """
    Ensemble model that combines multiple prediction approaches:
        1. Rule-based (dwell time, zone, return visitor)
        2. CNN-based (visual features)
        3. Hybrid CNN-Transformer (visual + temporal)
    """

    def __init__(
            self,
            weights: Dict[str, float] = None,
            cnn_model: Optional[CNNValueModel] = None,
            hybrid_model: Optional[HybridValueModel] = None,
    ):
        """
        Initialize ensemble model.

        Args:
            weights: Dictionary of model weights {'rule': x, 'cnn': y, 'hybrid': z}
            cnn_model: CNNValueModel instance
            hybrid_model: HybridValueModel instance
        """
        # Set default weights if not provided
        if weights is None:
            weights = {
                'rule': 0.2,
                'cnn': 0.35,
                'hybrid': 0.45
            }
        self.weights = weights

        # Initialize individual models
        self.cnn_model = cnn_model or CNNValueModel()
        self.hybrid_model = hybrid_model or HybridValueModel()

        # Rule-based model (import to avoid circular)
        from Models.value.value_model import ValueModel
        self.rule_model = ValueModel()

        log.info(f"EnsembleValueModel initialized with weights: {weights}")

    def predict(
            self,
            track_id: int,
            crop: np.ndarray,
            bbox: Tuple[int, int, int, int],
            zone: str,
            dwell_seconds: float,
            return_visitor: bool = False,
            timestamp: float = None
    ) -> EnsemblePrediction:
        """
        Ensemble prediction combining all models.

        Returns:
            EnsemblePrediction with combined results
        """
        individual_scores = {}

        # 1. Rule-based prediction
        rule_result = self.rule_model.score(
            track_id=track_id,
            dwell_seconds=dwell_seconds,
            current_zone=zone,
            return_visitor=return_visitor
        )
        individual_scores['rule'] = rule_result.value_score

        # 2. CNN prediction
        cnn_features = self.cnn_model.extract_features(crop, track_id)
        if cnn_features:
            individual_scores['cnn'] = cnn_features.value_score * 100  # Scale to 0-100
            cnn_activity = cnn_features.activity_prediction
        else:
            individual_scores['cnn'] = 50.0  # Default
            cnn_activity = "unknown"

        # 3. Hybrid model prediction
        hybrid_pred = self.hybrid_model.predict(
            track_id=track_id,
            crop=crop,
            bbox=bbox,
            zone=zone,
            timestamp=timestamp or 0
        )
        if hybrid_pred:
            individual_scores['hybrid'] = hybrid_pred.value_score
            hybrid_activity = hybrid_pred.activity
            engagement = hybrid_pred.engagement_score
            hybrid_conf = hybrid_pred.confidence
        else:
            individual_scores['hybrid'] = 50.0
            hybrid_activity = "unknown"
            engagement = 0.5
            hybrid_conf = 0.5

        # 4. Weighted ensemble
        total_weight = sum(self.weights.values())
        normalized_weights = {
            k: v / total_weight for k, v in self.weights.items()
        }

        ensemble_score = sum(
            individual_scores[k] * normalized_weights.get(k, 0.0)
            for k in individual_scores
        )

        # Determine confidence
        confidence = 0.3 + 0.7 * (hybrid_conf if hybrid_conf else 0.5)

        # Tier
        tier = self._get_tier(ensemble_score)

        # Activity (prefer hybrid, fallback to CNN)
        activity = hybrid_activity if hybrid_activity != "unknown" else cnn_activity

        return EnsemblePrediction(
            track_id=track_id,
            value_score=round(ensemble_score, 1),
            value_tier=tier,
            activity=activity,
            engagement_score=engagement,
            confidence=round(confidence, 3),
            model_weights=normalized_weights,
            individual_scores=individual_scores
        )

    def _get_tier(self, score: float) -> str:
        if score >= 70:
            return "high"
        elif score >= 40:
            return "mid"
        return "low"


# =============================================================================
# Integration with Pipeline
# =============================================================================

import os
import cv2  # Import here


def create_hybrid_pipeline(
        model_type: str = "hybrid",  # "cnn", "hybrid", "ensemble"
        weights_path: Optional[str] = None,
        device: Optional[str] = None
) -> HybridValueModel:
    """
    Factory function to create a value model for the pipeline.

    Args:
        model_type: "cnn", "hybrid", or "ensemble"
        weights_path: Path to model weights
        device: Device to run on

    Returns:
        Value model instance
    """
    if model_type == "cnn":
        return CNNEnhancedValueModel(
            cnn_weight=0.5,
            device=device
        )
    elif model_type == "hybrid":
        return HybridValueModel(
            model_path=weights_path,
            device=device
        )
    elif model_type == "ensemble":
        return EnsembleValueModel(
            weights={'rule': 0.2, 'cnn': 0.35, 'hybrid': 0.45},
            cnn_model=CNNValueModel(device=device),
            hybrid_model=HybridValueModel(model_path=weights_path, device=device)
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")