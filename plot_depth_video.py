#!/usr/bin/env python3
"""
Convert depth_data.bin (produced by test_realsense) into two videos:
  - depth_gray.mp4  : grayscale depth
  - depth_color.mp4 : colored depth with INFERNO colormap

Usage:
    python3 plot_depth_video.py [depth_data.bin]
"""

import struct
import sys
import numpy as np
import cv2


def read_frames(path):
    frames = []
    with open(path, "rb") as f:
        w = struct.unpack("<i", f.read(4))[0]
        h = struct.unpack("<i", f.read(4))[0]
        frame_bytes = w * h * 4  # float32

        while True:
            ts_bin = f.read(8)
            if len(ts_bin) < 8:
                break
            ts = struct.unpack("<d", ts_bin)[0]

            data = f.read(frame_bytes)
            if len(data) < frame_bytes:
                break

            depth = np.frombuffer(data, dtype=np.float32).reshape((h, w))
            frames.append((ts, depth))

    return frames, w, h


def make_videos(frames, w, h, out_dir="."):
    SCALE = 20  # 32*20=640, 18*20=360
    out_w, out_h = w * SCALE, h * SCALE
    fps = 10          # playback speed — adjust if you want real-time

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    gray_path = f"{out_dir}/depth_gray.mp4"
    color_path = f"{out_dir}/depth_color.mp4"

    gray_wr = cv2.VideoWriter(gray_path, fourcc, fps, (out_w, out_h), isColor=False)
    color_wr = cv2.VideoWriter(color_path, fourcc, fps, (out_w, out_h), isColor=True)

    for _, depth in frames:
        up = cv2.resize(depth, (out_w, out_h), interpolation=cv2.INTER_NEAREST)

        # depth is already normalized [0, 1]; clamp for safety
        up = np.clip(up, 0.0, 1.0)

        gray = (up * 255).astype(np.uint8)
        gray_wr.write(gray)

        color = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
        color_wr.write(color)

    gray_wr.release()
    color_wr.release()
    print(f"Saved: {gray_path}")
    print(f"Saved: {color_path}")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "depth_data.bin"

    frames, w, h = read_frames(path)
    print(f"Read {len(frames)} frames, {w}x{h}")

    if len(frames) == 0:
        print("No frames found.")
        return

    durations = np.diff([f[0] for f in frames])
    print(f"Frame interval: mean={durations.mean():.3f}s, "
          f"min={durations.min():.3f}s, max={durations.max():.3f}s")
    print(f"Depth range: [{min(f[1].min() for f in frames):.4f}, "
          f"{max(f[1].max() for f in frames):.4f}]")

    make_videos(frames, w, h)


if __name__ == "__main__":
    main()
