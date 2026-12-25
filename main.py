"""
main.py
Entry point for the People Value System.

Usage:
  python main.py                          # webcam (device 0)
  python main.py --source video.mp4       # video file
  python main.py --source rtsp://...      # RTSP stream
  python main.py --api                    # start FastAPI server only
  python main.py --source video.mp4 --save output.avi --no-display
  python main.py --model cnn              # use CNN model for value estimation
  python main.py --model hybrid           # use Hybrid CNN-Transformer model
  python main.py --model ensemble         # use ensemble of all models
"""
from __future__ import annotations
import argparse
import asyncio
import sys
from pathlib import Path
from typing import Optional, Dict, Any

import cv2
import numpy as np

from pipeline.pipeline import FrameResult, Pipeline
from visualization.draw_boxes import draw_frame
from visualization.heatmap import HeatmapAccumulator
from visualization.dashboard import Dashboard
from database.db_client import init_db, save_visit, save_snapshot
from Utils.config_loader import config
from Utils.logger import get_logger

log = get_logger("main")


# ---------------------------------------------------------------------------
# Model Factory - Creates the appropriate value model
# ---------------------------------------------------------------------------

def create_value_model(
    model_type: str = "rule",
    weights_path: Optional[str] = None,
    device: Optional[str] = None,
    **kwargs
) -> Any:
    """
    Factory function to create value estimation models.

    Args:
        model_type: One of "rule", "cnn", "hybrid", "ensemble"
        weights_path: Path to pretrained weights
        device: Device to run on ("cpu", "cuda", "mps")
        **kwargs: Additional model-specific arguments

    Returns:
        Value model instance
    """
    if model_type == "rule":
        # Original rule-based model
        from Models.value.value_model import ValueModel
        log.info("Using rule-based value model")
        return ValueModel()

    elif model_type == "cnn":
        # CNN-based model
        try:
            from Models.value.cnn_model import CNNEnhancedValueModel
            log.info("Using CNN-based value model")
            return CNNEnhancedValueModel(
                cnn_weight=kwargs.get("cnn_weight", 0.5),
                device=device,
                backbone=kwargs.get("backbone", "mobilenet_v3_small"),
                weights_path=weights_path
            )
        except ImportError as e:
            log.warning(f"CNN model not available: {e}. Falling back to rule-based.")
            from Models.value.value_model import ValueModel
            return ValueModel()

    elif model_type == "hybrid":
        # Hybrid CNN-Transformer model
        try:
            from Models.value.hybrid_model import HybridValueModel
            log.info("Using Hybrid CNN-Transformer model")
            return HybridValueModel(
                model_path=weights_path,
                device=device,
                max_trajectory_length=kwargs.get("max_trajectory_length", 100),
                feature_dim=kwargs.get("feature_dim", 512)
            )
        except ImportError as e:
            log.warning(f"Hybrid model not available: {e}. Falling back to rule-based.")
            from Models.value.value_model import ValueModel
            return ValueModel()

    elif model_type == "ensemble":
        # Ensemble of all models
        try:
            from Models.value.hybrid_model import EnsembleValueModel,HybridValueModel
            from Models.value.cnn_model import CNNValueModel
            log.info("Using Ensemble model (rule + CNN + Hybrid)")

            # Create individual models
            cnn_model = CNNValueModel(
                device=device,
                backbone=kwargs.get("backbone", "mobilenet_v3_small"),
                weights_path=weights_path
            )

            hybrid_model = HybridValueModel(
                model_path=weights_path,
                device=device,
                max_trajectory_length=kwargs.get("max_trajectory_length", 100),
                feature_dim=kwargs.get("feature_dim", 512)
            )

            return EnsembleValueModel(
                weights=kwargs.get("ensemble_weights", {
                    'rule': 0.2,
                    'cnn': 0.35,
                    'hybrid': 0.45
                }),
                cnn_model=cnn_model,
                hybrid_model=hybrid_model
            )
        except ImportError as e:
            log.warning(f"Ensemble model not available: {e}. Falling back to rule-based.")
            from Models.value.value_model import ValueModel
            return ValueModel()

    else:
        log.warning(f"Unknown model type '{model_type}'. Using rule-based.")
        from Models.value.value_model import ValueModel
        return ValueModel()


# ---------------------------------------------------------------------------
# Custom Pipeline with Enhanced Value Model (extends original Pipeline)
# ---------------------------------------------------------------------------

class EnhancedPipeline(Pipeline):
    """Pipeline with enhanced value estimation using CNN/Hybrid models."""

    def __init__(
        self,
        source: str | int | None = None,
        value_model_type: str = "rule",
        weights_path: Optional[str] = None,
        device: Optional[str] = None,
        **kwargs
    ):
        super().__init__(source)

        # Create enhanced value model
        self.value_model = create_value_model(
            model_type=value_model_type,
            weights_path=weights_path,
            device=device,
            **kwargs
        )

        # Store model type for logging
        self.model_type = value_model_type

        # Track if we're using CNN/Hybrid models (need person crops)
        self.uses_crops = value_model_type in ["cnn", "hybrid", "ensemble"]

        log.info(f"EnhancedPipeline initialized with {value_model_type} model")

    def process_frame(
        self,
        frame: np.ndarray,
        frame_index: int = 0
    ) -> FrameResult:
        """Override to use enhanced value model with crop extraction."""
        import time

        t0 = time.perf_counter()

        # 1. Detect
        detections = self._detector.run(frame)

        # 2. Track
        tracks = self._tracker.run(detections, frame)

        # 3. Time + zone
        active_records = self._time_tracker.update(tracks)
        exited = self._time_tracker.pop_exited()

        # 4. Value scoring (enhanced)
        record_map = {r.track_id: r for r in active_records}
        people = []

        for track in tracks:
            rec = record_map.get(track.track_id)
            if rec is None:
                continue

            # Extract person crop if using CNN/Hybrid models
            crop = None
            if self.uses_crops:
                crop = self._extract_person_crop(frame, track.bbox)

            # Score using enhanced model
            if self.model_type == "rule":
                # Original rule-based scoring
                pv = self.value_model.score(
                    track_id=track.track_id,
                    dwell_seconds=rec.dwell_seconds,
                    current_zone=rec.current_zone,
                )
            elif self.model_type == "cnn":
                # CNN-enhanced scoring
                result = self.value_model.predict_value(
                    track_id=track.track_id,
                    crop=crop,
                    dwell_seconds=rec.dwell_seconds,
                    current_zone=rec.current_zone,
                    return_visitor=False
                )
                pv = self._dict_to_person_value(result, track.track_id)

            elif self.model_type in ["hybrid", "ensemble"]:
                # Hybrid or ensemble scoring
                result = self.value_model.predict(
                    track_id=track.track_id,
                    crop=crop,
                    bbox=track.bbox,
                    zone=rec.current_zone,
                    dwell_seconds=rec.dwell_seconds,
                    timestamp=time.time()
                )
                pv = self._dict_to_person_value(result, track.track_id) if result else None

            else:
                # Fallback
                from Models.value.value_model import PersonValue
                pv = PersonValue(
                    track_id=track.track_id,
                    dwell_seconds=rec.dwell_seconds,
                    current_zone=rec.current_zone,
                    value_score=50.0,
                    tier="mid"
                )

            if pv:
                from pipeline.pipeline import PersonState
                people.append(PersonState(
                    track_id=track.track_id,
                    bbox=track.bbox,
                    dwell_seconds=rec.dwell_seconds,
                    current_zone=rec.current_zone,
                    value=pv,
                ))

        elapsed = time.perf_counter() - t0
        fps = 1.0 / elapsed if elapsed > 0 else 0.0

        return FrameResult(
            frame_index=frame_index,
            timestamp=time.time(),
            people=people,
            fps=round(fps, 1),
            exited_records=exited,
        )

    def _extract_person_crop(self, frame: np.ndarray, bbox: tuple) -> Optional[np.ndarray]:
        """Extract and preprocess person crop from frame."""
        try:
            from Models.value.cnn_model import crop_person
            return crop_person(frame, bbox)
        except ImportError:
            # Fallback manual crop
            x1, y1, x2, y2 = bbox
            pad = 10
            x1 = max(0, x1 - pad)
            y1 = max(0, y1 - pad)
            x2 = min(frame.shape[1], x2 + pad)
            y2 = min(frame.shape[0], y2 + pad)
            return frame[y1:y2, x1:x2]

    def _dict_to_person_value(self, result: Dict, track_id: int):
        """Convert prediction dict to PersonValue object."""
        from Models.value.value_model import PersonValue

        if result is None:
            return None

        if isinstance(result, dict):
            score = result.get('value_score', 50.0)
            tier = result.get('tier', 'mid')
        else:
            # HybridPrediction or EnsemblePrediction
            score = getattr(result, 'value_score', 50.0)
            tier = getattr(result, 'value_tier', 'mid')

        return PersonValue(
            track_id=track_id,
            dwell_seconds=0.0,  # Will be set by caller
            current_zone="",    # Will be set by caller
            value_score=score,
            tier=tier
        )


# ---------------------------------------------------------------------------
# Async DB writer (runs per exited person)
# ---------------------------------------------------------------------------

async def _write_exits(result: FrameResult) -> None:
    for rec in result.exited_records:
        await save_visit(rec)
    if result.frame_index % 30 == 0:
        await save_snapshot(
            frame_index=result.frame_index,
            timestamp=result.timestamp,
            occupancy=result.occupancy,
            avg_dwell=result.avg_dwell,
            avg_value=result.avg_value,
            fps=result.fps,
        )


# ---------------------------------------------------------------------------
# Main pipeline runner
# ---------------------------------------------------------------------------

def run_pipeline(
    source,
    display: bool = True,
    save_path: str | None = None,
    max_frames: int = 0,
    model_type: str = "rule",
    weights_path: Optional[str] = None,
    device: Optional[str] = None,
    **model_kwargs
) -> None:
    """Run the main pipeline with optional enhanced value models."""

    # Create enhanced pipeline
    pipe = EnhancedPipeline(
        source=source,
        value_model_type=model_type,
        weights_path=weights_path,
        device=device,
        **model_kwargs
    )

    heatmap = HeatmapAccumulator(decay=0.997)
    dashboard = Dashboard()
    frame_shape = (config.camera.height, config.camera.width)
    writer: cv2.VideoWriter | None = None
    loop = asyncio.new_event_loop()

    # Log model info
    log.info(f"Using model: {model_type}")
    if model_type != "rule":
        log.info(f"Model device: {device or 'auto'}")

    def on_frame(result: FrameResult, frame: np.ndarray) -> None:
        nonlocal writer, frame_shape

        frame_shape = frame.shape[:2]
        heatmap.update(result, frame_shape)
        dashboard.update(result)

        # DB writes (non-blocking)
        loop.run_until_complete(_write_exits(result))

        if not (display or save_path):
            return

        # Annotate
        annotated = draw_frame(frame, result)

        # Show heatmap blend every 150 frames
        if result.frame_index % 150 == 0 and result.frame_index > 0:
            annotated = heatmap.overlay_on(annotated, alpha=0.35)

        if save_path:
            if writer is None:
                h, w = annotated.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(save_path, fourcc, 25, (w, h))
            writer.write(annotated)

        if display:
            cv2.imshow("People Value System", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                pipe.stop()
            elif key == ord("h"):
                heat = heatmap.overlay_on(frame, alpha=0.5)
                cv2.imshow("Heatmap", heat)
            elif key == ord("m"):
                # Toggle model display info
                log.info(f"Current model: {model_type}")
                log.info(f"Active tracks: {len(result.people)}")
                if result.people:
                    avg_val = sum(p.value.value_score for p in result.people) / len(result.people)
                    log.info(f"Average value: {avg_val:.1f}")

    log.info(f"Starting pipeline — source: {source!r}  display: {display}  model: {model_type}")
    try:
        loop.run_until_complete(init_db())
        pipe.run(on_frame=on_frame, max_frames=max_frames)
    finally:
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        loop.close()
        # Save dashboard chart
        dashboard.render(output_path="data/logs/dashboard.png")
        log.info("Dashboard chart saved to data/logs/dashboard.png")


# ---------------------------------------------------------------------------
# API-only mode
# ---------------------------------------------------------------------------

def run_api() -> None:
    import uvicorn
    from api.app import app
    cfg = config.api
    uvicorn.run(app, host=cfg.host, port=cfg.port, reload=cfg.reload)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="People Value System with Enhanced Value Models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                              # Use rule-based model with webcam
  python main.py --model cnn                 # Use CNN model
  python main.py --model hybrid              # Use Hybrid CNN-Transformer
  python main.py --model ensemble            # Use ensemble of all models
  python main.py --source video.mp4 --model hybrid --save output.avi
  python main.py --model cnn --weights model_weights.pth
  python main.py --api                       # Start API server only
        """
    )

    # Basic options
    parser.add_argument("--source", default=None,
                       help="Video source (int index, file path, or RTSP URL)")
    parser.add_argument("--save", default=None,
                       help="Path to save annotated output video")
    parser.add_argument("--no-display", action="store_true",
                       help="Run headless (no OpenCV window)")
    parser.add_argument("--max-frames", type=int, default=0,
                       help="Stop after N frames (0 = unlimited)")
    parser.add_argument("--api", action="store_true",
                       help="Start FastAPI server instead of pipeline")

    # Model selection
    parser.add_argument("--model", choices=["rule", "cnn", "hybrid", "ensemble"],
                       default="rule", help="Value estimation model to use")
    parser.add_argument("--weights", default=None,
                       help="Path to pretrained model weights")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps", "auto"],
                       default="auto", help="Device to run model on")

    # CNN model options
    parser.add_argument("--backbone", default="mobilenet_v3_small",
                       choices=["mobilenet_v3_small", "mobilenet_v3_large", "resnet18", "efficientnet_b0"],
                       help="CNN backbone architecture")
    parser.add_argument("--cnn-weight", type=float, default=0.5,
                       help="Weight for CNN predictions (0-1)")

    # Hybrid model options
    parser.add_argument("--trajectory-length", type=int, default=100,
                       help="Max trajectory length for hybrid model")
    parser.add_argument("--feature-dim", type=int, default=512,
                       help="Feature dimension for hybrid model")

    # Ensemble options
    parser.add_argument("--ensemble-weights", type=str, default="0.2,0.35,0.45",
                       help="Comma-separated weights for rule,cnn,hybrid")

    args = parser.parse_args()

    if args.api:
        run_api()
        return

    # Parse ensemble weights if provided
    ensemble_weights = None
    if args.ensemble_weights:
        try:
            weights = [float(w) for w in args.ensemble_weights.split(",")]
            if len(weights) == 3:
                ensemble_weights = {
                    'rule': weights[0],
                    'cnn': weights[1],
                    'hybrid': weights[2]
                }
        except ValueError:
            log.warning("Invalid ensemble weights format. Using defaults.")

    # Determine device
    device = None if args.device == "auto" else args.device

    # Build model kwargs
    model_kwargs = {
        'backbone': args.backbone,
        'cnn_weight': args.cnn_weight,
        'max_trajectory_length': args.trajectory_length,
        'feature_dim': args.feature_dim,
        'ensemble_weights': ensemble_weights
    }

    source = args.source if args.source is not None else config.camera.source

    try:
        run_pipeline(
            source=source,
            display=not args.no_display,
            save_path=args.save,
            max_frames=args.max_frames,
            model_type=args.model,
            weights_path=args.weights,
            device=device,
            **model_kwargs
        )
    except KeyboardInterrupt:
        log.info("Shutting down...")
    except Exception as e:
        log.error(f"Error running pipeline: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()