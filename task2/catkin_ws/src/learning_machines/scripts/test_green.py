#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt
import cv2
import sys

from robobo_interface import HardwareRobobo, SimulationRobobo

from learning_machines.env import RoboboIREnv
from robobo_interface import SimulationRobobo, HardwareRobobo
import os

# Global configuration
if len(sys.argv) < 2:
    raise ValueError("Pass --hardware or --simulation")
mode = sys.argv[1]
if mode == "--hardware":
    rob = HardwareRobobo(camera=True)
    INSTANCE = "hardware"
elif mode == "--simulation":
    rob = SimulationRobobo()
    INSTANCE = "simulation"
else:
    raise ValueError("Invalid mode")

env = RoboboIREnv(rob=rob)

obs, _ = env.reset()

rob.set_phone_tilt_blocking(110, 100)

# Rollout forward
n_steps = 20
images = []
green_bands = [[] for _ in range(env.num_image_detection_bands)]  # K green detection bands

for i in range(n_steps):
    obs, reward, _, _, _ = env.step(np.array([0.8, 1.0]))  # Forward
    # Collect all K green detection bands
    for j in range(env.num_image_detection_bands):
        green_bands[j].append(obs[8+j])
    img = rob.read_image_front()
    images.append(img)


# Create results directory next to repo results folder
results_dir = f"/root/results/test_green_{env.instance}"
os.makedirs(results_dir, exist_ok=True)

env.close()

# Keep only valid images
images = [img for img in images if img is not None]

if images:
    first_image_path = os.path.join(results_dir, 'first_image.png')
    cv2.imwrite(first_image_path, images[0])
    print(f"Saved first image to {first_image_path}")

if images:
    k = min(8, len(images))
    indices = np.linspace(0, len(images) - 1, k, dtype=int)
    selected_images = [images[i] for i in indices]
    stacked = np.hstack(selected_images)
    out_path = os.path.join(results_dir, 'images_stacked.png')
    cv2.imwrite(out_path, stacked)
    print(f"Saved {len(selected_images)} images to {out_path}")
else:
    print("No images captured; skipping image save.")

# Plot all K green bands
plt.figure(figsize=(12, 5))
# Plot each green detection band
for j in range(env.num_image_detection_bands):
    plt.plot(green_bands[j], label=f'Green Band {j+1}', linewidth=2, marker='o', markersize=3)
plt.xlabel('Step')
plt.ylabel('Value')
plt.title(f'Detection Values ({env.num_image_detection_bands} Green Bands)')
plt.legend()
plt.grid()
plt.tight_layout()
plot_path = os.path.join(results_dir, 'states.png')
plt.savefig(plot_path)
print(f"Saved plot to {plot_path}")




if len(sys.argv) < 2:
    raise ValueError("Pass --hardware or --simulation")
mode = sys.argv[1]

if mode == "--hardware":
    rob = HardwareRobobo(camera=True)
elif mode == "--simulation":
    rob = SimulationRobobo()
else:
    raise ValueError("Invalid mode")

print("Displaying robot camera feed. Press 'q' to quit...")

try:
    while True:
        image = rob.read_image_front()
        if image is not None:
            cv2.imshow('Robot Camera', image)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        else:
            print("No image received")
            break
except KeyboardInterrupt:
    print("\nStopped by user")
finally:
    cv2.destroyAllWindows()
