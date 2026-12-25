#!/usr/bin/env python3
"""Quick test to verify system is working."""

import sys
from pathlib import Path

import cv2


def test_imports():
    """Test all critical imports."""
    print("Testing imports...")

    try:
        import cv2
        print("✓ OpenCV")
    except ImportError as e:
        print(f"✗ OpenCV: {e}")
        return False

    try:
        import numpy as np
        print("✓ NumPy")
    except ImportError as e:
        print(f"✗ NumPy: {e}")
        return False

    try:
        from ultralytics import YOLO
        print("✓ Ultralytics")
    except ImportError as e:
        print(f"✗ Ultralytics: {e}")
        return False

    try:
        from deep_sort_realtime.deepsort_tracker import DeepSort
        print("✓ Deep SORT")
    except ImportError as e:
        print(f"✗ Deep SORT: {e}")
        return False

    print("\nAll critical imports successful!")
    return True


def test_config():
    """Test configuration loading."""
    print("\nTesting configuration...")

    try:
        from Utils.config_loader import config
        print(f"✓ Config loaded")
        print(f"  - Camera source: {config.camera.source}")
        print(f"  - Detection device: {config.detection.device}")
        print(f"  - Database: {config.database.url}")
        return True
    except Exception as e:
        print(f"✗ Config error: {e}")
        return False


def test_webcam():
    """Test webcam access."""
    print("\nTesting webcam access...")

    cap = cv2.VideoCapture()
    if not cap.isOpened():
        print("✗ Cannot open webcam")
        return False

    ret, frame = cap.read()
    cap.release()

    if ret:
        print(f"✓ Webcam working: {frame.shape}")
        return True
    else:
        print("✗ Webcam read failed")
        return False


if __name__ == "__main__":
    print("=== People Value System Test Suite ===\n")

    tests = [
        test_imports(),
        test_config(),
    ]

    # Optional webcam test
    if "--test-webcam" in sys.argv:
        tests.append(test_webcam())

    if all(tests):
        print("\n✓ All tests passed!")
        sys.exit(0)
    else:
        print("\n✗ Some tests failed")
        sys.exit(1)