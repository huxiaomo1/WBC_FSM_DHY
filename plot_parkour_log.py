#!/usr/bin/env python3
"""Visualize parkour controller network output logs."""

import sys
import glob
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


def find_latest_log():
    logs = sorted(glob.glob("parkour_log_*.csv"))
    if not logs:
        print("No log files found (parkour_log_*.csv)")
        sys.exit(1)
    return logs[-1]


def plot_log(filepath):
    df = pd.read_csv(filepath)
    steps = df["step"].values
    t = steps * 0.02  # 50Hz -> seconds

    # Parse columns
    raw_cols = [c for c in df.columns if c.startswith("raw_a")]
    tgt_cols = [c for c in df.columns if c.startswith("tgt")]
    raw = df[raw_cols].values   # (N, 29) raw network output
    tgt = df[tgt_cols].values   # (N, 29) processed joint targets

    # Joint names (policy order)
    joint_names = [
        "L_shoulder_pitch", "R_shoulder_pitch", "L_waist_pitch",
        "L_hip_pitch", "L_hip_roll", "L_hip_yaw",
        "R_hip_pitch", "R_hip_roll", "R_hip_yaw",
        "L_knee", "R_knee", "L_ankle_pitch", "R_ankle_pitch",
        "L_shoulder_roll", "L_shoulder_yaw", "L_shoulder_pitch2",
        "L_elbow", "L_wrist_roll", "L_wrist_pitch",
        "L_wrist_yaw", "R_wrist_roll", "R_wrist_pitch",
        "R_wrist_yaw", "R_shoulder_roll", "R_shoulder_yaw",
        "R_elbow", "R_wrist_roll2", "R_wrist_pitch2", "R_wrist_yaw2",
    ]

    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)

    # 1. Raw actions (all 29 joints)
    ax = axes[0]
    for i in range(29):
        ax.plot(t, raw[:, i], linewidth=0.6, label=f"j{i}")
    ax.set_ylabel("Raw Action")
    ax.set_title("Network Raw Output (29 joints)")
    ax.legend(ncol=6, fontsize=7, loc="upper right")
    ax.grid(True, alpha=0.3)

    # 2. Processed joint targets (all 29 joints)
    ax = axes[1]
    for i in range(29):
        ax.plot(t, tgt[:, i], linewidth=0.6, label=f"j{i}")
    ax.set_ylabel("Joint Target (rad)")
    ax.set_title("Processed Joint Targets (scale + offset)")
    ax.legend(ncol=6, fontsize=7, loc="upper right")
    ax.grid(True, alpha=0.3)

    # 3. IMU data
    ax = axes[2]
    gyro_x = df["gyro_x"].values
    gyro_y = df["gyro_y"].values
    gyro_z = df["gyro_z"].values
    grav_x = df["grav_x"].values
    grav_y = df["grav_y"].values
    grav_z = df["grav_z"].values
    ax.plot(t, gyro_x, label="gyro_x", linewidth=0.8)
    ax.plot(t, gyro_y, label="gyro_y", linewidth=0.8)
    ax.plot(t, gyro_z, label="gyro_z", linewidth=0.8)
    ax.plot(t, grav_x, label="grav_x", linewidth=0.8, linestyle="--")
    ax.plot(t, grav_y, label="grav_y", linewidth=0.8, linestyle="--")
    ax.plot(t, grav_z, label="grav_z", linewidth=0.8, linestyle="--")
    ax.set_ylabel("IMU")
    ax.set_title("Torso IMU (gyro solid, gravity dashed)")
    ax.legend(ncol=6, fontsize=8)
    ax.grid(True, alpha=0.3)

    # 4. Velocity commands
    ax = axes[3]
    cmd_vx = df["cmd_vx"].values
    cmd_vy = df["cmd_vy"].values
    cmd_vyaw = df["cmd_vyaw"].values
    ax.plot(t, cmd_vx, label="vx", linewidth=1.0)
    ax.plot(t, cmd_vy, label="vy", linewidth=1.0)
    ax.plot(t, cmd_vyaw, label="vyaw", linewidth=1.0)
    ax.set_ylabel("Command")
    ax.set_title("Velocity Commands")
    ax.set_xlabel("Time (s)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = filepath.replace(".csv", "_plot.png")
    plt.savefig(out_path, dpi=150)
    print(f"Saved: {out_path}")
    plt.show()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        filepath = sys.argv[1]
    else:
        filepath = find_latest_log()
    print(f"Plotting: {filepath}")
    plot_log(filepath)
