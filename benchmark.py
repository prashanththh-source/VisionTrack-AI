
import argparse
import time
from pathlib import Path

import torch
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to the test image")
    parser.add_argument("--runs", type=int, default=30)
    args = parser.parse_args()

    image_path = Path(args.image)

    if not image_path.is_file():
        print(f"Error: Image not found: {image_path}")
        return

    device = 0 if torch.cuda.is_available() else "cpu"

    print("Loading YOLO model...")
    model = YOLO("yolo26n.pt")

    print(f"Device: {'CUDA GPU' if device == 0 else 'CPU'}")

    # Warm-up runs
    for _ in range(5):
        model.predict(
            source=str(image_path),
            device=device,
            verbose=False
        )

    if device == 0:
        torch.cuda.synchronize()

    # Benchmark
    start = time.perf_counter()

    for _ in range(args.runs):
        results = model.predict(
            source=str(image_path),
            conf=0.35,
            device=device,
            verbose=False
        )

    if device == 0:
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    average_ms = (elapsed / args.runs) * 1000
    fps = 1000 / average_ms

    detections = len(results[0].boxes)

    print("\n--- VisionTrack AI Benchmark ---")
    print(f"Test runs: {args.runs}")
    print(f"Objects detected: {detections}")
    print(f"Average inference time: {average_ms:.2f} ms")
    print(f"Inference throughput: {fps:.2f} images/sec")


if __name__ == "__main__":
    main()
