"""Парсинг и визуализация эпизода из .npz (Практика 3, Урок 3).

Запуск:
    python3 visualize_episode.py --episode dataset/demo/episode_0000.npz --out dataset/demo/episode_0000_frames.png
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description="Визуализация эпизода из .npz")
    parser.add_argument("--episode", type=str, default="dataset/demo/episode_0000.npz")
    parser.add_argument("--steps", type=int, nargs="+", default=[0, 10, 20, 30])
    parser.add_argument("--out", type=str, default="dataset/demo/episode_visualization.png")
    args = parser.parse_args()

    data = np.load(args.episode)
    print("Keys:", list(data.keys()))
    obs = data["obs"]
    actions = data["actions"]
    dones = data["dones"]
    success = int(data["success"])

    print("obs.shape:", obs.shape, "dtype:", obs.dtype)
    print("actions.shape:", actions.shape, "dtype:", actions.dtype)
    print("dones.shape:", dones.shape, "success:", success)

    T = len(obs)
    steps = sorted(set(min(s, T - 1) for s in args.steps))
    fig, axes = plt.subplots(1, len(steps), figsize=(4.5 * len(steps), 5.2))
    if len(steps) == 1:
        axes = [axes]

    for ax, t in zip(axes, steps):
        ax.imshow(obs[t])
        ax.set_title(f"Step {t}/{T - 1}")
        ax.axis("off")
        act_str = ", ".join(f"{v:+.2f}" for v in actions[t])
        print(f"Step {t:3d} | action (8,): [{act_str}]")
        ax.set_xlabel(f"action:\n[{act_str}]", fontsize=8)
        ax.text(
            0.5, -0.14,
            f"a=[{', '.join(f'{v:+.2f}' for v in actions[t][:4])},\n   {', '.join(f'{v:+.2f}' for v in actions[t][4:])}]",
            transform=ax.transAxes,
            ha="center", va="top", fontsize=8, family="monospace",
        )

    plt.tight_layout()
    plt.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"Saved visualization to {args.out}")


if __name__ == "__main__":
    main()
