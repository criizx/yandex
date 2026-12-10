"""Обучение BC-модели (CNN + MLP) на LeRobotDataset v3.0.

Запуск:
    python3 train_bc.py --train_dir dataset/train_1k --eval_dir dataset/eval --exp_name bc_1k --epochs 100 --batch_size 64 --lr 1e-4
    python3 train_bc.py --train_dir dataset/train_10k --eval_dir dataset/eval --exp_name bc_10k --epochs 100 --batch_size 64 --lr 1e-4
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

from model import BCPolicy


def train_step(
    model,
    optimizer,
    obs_batch,
    action_batch,
    proprio_batch=None,
):
    """Один шаг обучения BC (см. Урок 5)."""
    optimizer.zero_grad()
    if proprio_batch is None:
        pred = model(obs_batch)
    elif obs_batch is None:
        pred = model(proprio=proprio_batch)
    else:
        pred = model(obs=obs_batch, proprio=proprio_batch)
    loss = F.mse_loss(pred, action_batch)
    loss.backward()
    optimizer.step()
    return loss.item()


def parse_args():
    parser = argparse.ArgumentParser(description="Обучение BC-модели")
    parser.add_argument("--train_dir", type=str, required=True,
                        help="Корень тренировочного LeRobotDataset")
    parser.add_argument("--eval_dir", type=str, required=True,
                        help="Корень eval LeRobotDataset")
    parser.add_argument("--exp_name", type=str, required=True,
                        help="Название эксперимента (bc_1k, bc_10k)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--obs_mode",
        choices=["image", "both", "proprio"],
        default="image",
        help="Наблюдения BC-политики: image, both или proprio",
    )
    parser.add_argument(
        "--proprio_encoder_type",
        choices=["mlp", "identity"],
        default="mlp",
        help="Ablation proprio: MLP или прямая конкатенация после нормализации",
    )
    parser.add_argument(
        "--cache_ram",
        action="store_true",
        help="Предзагрузить декодированные кадры в RAM (uint8) для ускорения обучения",
    )
    return parser.parse_args()


class EpisodeDataset(Dataset):
    """Ленивая обёртка над LeRobotDataset.

    TODO (Практика 4):
      - примите obs_mode и проверьте одно из image/both/proprio;
      - читайте proprio только из sample["observation.proprio"];
      - возвращайте словарь с action и только нужными ключами image/proprio;
      - не ищите NPZ-файлы: источником остаётся LeRobotDataset v3.
    """

    def __init__(self, data_dir: str, obs_mode: str = "image", cache_ram: bool = False):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        if obs_mode not in {"image", "both", "proprio"}:
            raise ValueError(f"Неизвестный obs_mode: {obs_mode}")
        self.obs_mode = obs_mode
        self.dataset = LeRobotDataset(
            repo_id="local/practice4",
            root=data_dir,
            video_backend="torchcodec",
        )
        print(
            f"Loaded {self.dataset.meta.total_episodes} episodes, "
            f"{len(self)} steps from {data_dir}"
        )
        self._cached_images = None
        self._cached_proprio = None
        self._cached_actions = None

        if hasattr(self.dataset, "hf_dataset") and (cache_ram or obs_mode == "proprio"):
            t0 = time.time()
            hf = self.dataset.hf_dataset
            self._cached_actions = torch.as_tensor(
                np.asarray(hf["action"], dtype=np.float32), dtype=torch.float32
            )
            if obs_mode in ("proprio", "both"):
                self._cached_proprio = torch.as_tensor(
                    np.asarray(hf["observation.proprio"], dtype=np.float32), dtype=torch.float32
                )
            if cache_ram and obs_mode in ("image", "both"):
                import glob
                from torchcodec.decoders import VideoDecoder
                vid_files = sorted(
                    glob.glob(os.path.join(data_dir, "videos", "observation.images.front", "**", "*.mp4"), recursive=True)
                )
                n_total = len(self.dataset)
                imgs = None
                pos = 0
                ok_len = True
                for vf in vid_files:
                    dec = VideoDecoder(vf)
                    n_f = len(dec)
                    if pos + n_f > n_total:
                        ok_len = False
                        break
                    for start in range(0, n_f, 4096):
                        end = min(start + 4096, n_f)
                        batch_frames = dec.get_frames_in_range(start, end).data
                        if imgs is None:
                            imgs = torch.empty((n_total, *batch_frames.shape[1:]), dtype=torch.uint8)
                        cnt = end - start
                        imgs[pos : pos + cnt].copy_(batch_frames)
                        pos += cnt
                if not ok_len or imgs is None or pos != n_total:
                    print(f"[cache_ram] Warning: decoded {pos} frames != dataset len {n_total}; falling back to lazy decode")
                else:
                    ref0 = self.dataset[0]["observation.images.front"]
                    refl = self.dataset[n_total - 1]["observation.images.front"]
                    diff0 = float((imgs[0].to(torch.float32) / 255.0 - ref0).abs().max())
                    diffl = float((imgs[n_total - 1].to(torch.float32) / 255.0 - refl).abs().max())
                    print(
                        f"[cache_ram] Pre-decoded {n_total} frames ({imgs.nbytes/1e9:.2f} GB uint8) "
                        f"in {time.time()-t0:.1f}s | diff0={diff0:.6f}, diffl={diffl:.6f}"
                    )
                    if diff0 < 1e-3 and diffl < 1e-3:
                        self._cached_images = imgs
                    else:
                        print("[cache_ram] Frame alignment mismatch; falling back to lazy decode")
            elif obs_mode == "proprio":
                print(f"[proprio-cache] Loaded {len(self._cached_actions)} proprio/action rows directly from Arrow in {time.time()-t0:.1f}s")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        if self._cached_actions is not None and (
            self.obs_mode == "proprio" or self._cached_images is not None
        ):
            item = {"action": self._cached_actions[idx]}
            if self.obs_mode in ("image", "both"):
                item["image"] = self._cached_images[idx].to(torch.float32).div_(255.0)
            if self.obs_mode in ("proprio", "both"):
                item["proprio"] = self._cached_proprio[idx]
            return item
        sample = self.dataset[idx]
        item = {"action": sample["action"].to(torch.float32)}
        if self.obs_mode in ("image", "both"):
            item["image"] = sample["observation.images.front"].to(torch.float32)
        if self.obs_mode in ("proprio", "both"):
            item["proprio"] = sample["observation.proprio"].to(torch.float32)
        return item


def compute_proprio_stats(dataset):
    """Посчитать покомпонентные mean/std proprio только по train-датасету."""
    if hasattr(dataset, "dataset") and hasattr(dataset.dataset, "hf_dataset"):
        # Быстрое чтение прямо из Arrow-таблицы LeRobot без декодирования видеокадров
        col = dataset.dataset.hf_dataset["observation.proprio"]
        values = torch.as_tensor(np.asarray(col), dtype=torch.float32)
    else:
        values = torch.stack(
            [dataset[i]["proprio"].to(torch.float32) for i in range(len(dataset))]
        )
    return values.mean(dim=0).to(torch.float32), values.std(dim=0, unbiased=False).to(torch.float32)


def evaluate(model, eval_loader, criterion, device):
    """Посчитать eval loss для именованных мультимодальных batch."""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    with torch.no_grad():
        for batch in eval_loader:
            obs = batch["image"].to(device) if model.use_image else None
            proprio = batch["proprio"].to(device) if model.use_proprio else None
            actions = batch["action"].to(device)
            pred = model(obs=obs, proprio=proprio)
            loss = criterion(pred, actions)
            total_loss += loss.item()
            n_batches += 1
    return total_loss / max(n_batches, 1)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    train_dataset = EpisodeDataset(args.train_dir, obs_mode=args.obs_mode, cache_ram=args.cache_ram)
    eval_dataset = EpisodeDataset(args.eval_dir, obs_mode=args.obs_mode, cache_ram=args.cache_ram)

    use_image = args.obs_mode in ("image", "both")
    use_proprio = args.obs_mode in ("proprio", "both")
    proprio_mean, proprio_std = None, None
    if use_proprio:
        proprio_mean, proprio_std = compute_proprio_stats(train_dataset)

    pin = (device == "cuda")
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin, drop_last=True,
    )
    eval_loader = DataLoader(
        eval_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin,
    )

    model = BCPolicy(
        action_dim=8,
        use_image=use_image,
        use_proprio=use_proprio,
        proprio_mean=proprio_mean,
        proprio_std=proprio_std,
        proprio_encoder_type=args.proprio_encoder_type,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    log_dir = os.path.join("logs", args.exp_name)
    ckpt_dir = os.path.join("logs", args.exp_name, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)

    best_eval_loss = float("inf")
    best_epoch = 0

    print(f"\nОбучение: {args.exp_name}")
    print(f"  Train: {len(train_dataset)} steps | Eval: {len(eval_dataset)} steps")
    print(f"  Epochs: {args.epochs} | Batch: {args.batch_size} | LR: {args.lr}")
    print()

    use_fast_ram_train = (
        args.cache_ram
        and train_dataset._cached_actions is not None
        and (not use_image or train_dataset._cached_images is not None)
        and (not use_proprio or train_dataset._cached_proprio is not None)
    )
    use_fast_ram_eval = (
        args.cache_ram
        and eval_dataset._cached_actions is not None
        and (not use_image or eval_dataset._cached_images is not None)
        and (not use_proprio or eval_dataset._cached_proprio is not None)
    )
    if device == "cuda":
        torch.backends.cudnn.benchmark = True

    if use_fast_ram_train:
        print("  [cache_ram] Using vectorized uint8 batch transfer (FP32 exact)")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        model.train()
        train_loss_sum = 0.0
        n_batches = 0
        if use_fast_ram_train:
            n_train = len(train_dataset)
            perm = torch.randperm(n_train)
            n_full = (n_train // args.batch_size) * args.batch_size
            imgs_t = train_dataset._cached_images
            prop_t = train_dataset._cached_proprio
            act_t = train_dataset._cached_actions
            for start in range(0, n_full, args.batch_size):
                idx = perm[start : start + args.batch_size]
                obs = (
                    imgs_t[idx].to(device, non_blocking=True).to(torch.float32).div_(255.0)
                    if use_image
                    else None
                )
                proprio = prop_t[idx].to(device, non_blocking=True) if use_proprio else None
                actions = act_t[idx].to(device, non_blocking=True)
                loss_value = train_step(
                    model, optimizer, obs, actions, proprio_batch=proprio
                )
                train_loss_sum += loss_value
                n_batches += 1
        else:
            for batch in train_loader:
                obs = batch["image"].to(device) if use_image else None
                proprio = batch["proprio"].to(device) if use_proprio else None
                actions = batch["action"].to(device)
                loss_value = train_step(
                    model, optimizer, obs, actions, proprio_batch=proprio
                )
                train_loss_sum += loss_value
                n_batches += 1

        train_loss = train_loss_sum / max(n_batches, 1)
        if use_fast_ram_eval:
            model.eval()
            ev_loss_sum = 0.0
            ev_batches = 0
            n_eval = len(eval_dataset)
            e_imgs = eval_dataset._cached_images
            e_prop = eval_dataset._cached_proprio
            e_act = eval_dataset._cached_actions
            with torch.no_grad():
                for start in range(0, n_eval, args.batch_size):
                    end = min(start + args.batch_size, n_eval)
                    obs = (
                        e_imgs[start:end].to(device, non_blocking=True).to(torch.float32).div_(255.0)
                        if use_image
                        else None
                    )
                    proprio = e_prop[start:end].to(device, non_blocking=True) if use_proprio else None
                    actions = e_act[start:end].to(device, non_blocking=True)
                    pred = model(obs=obs, proprio=proprio)
                    ev_loss_sum += criterion(pred, actions).item()
                    ev_batches += 1
            eval_loss = ev_loss_sum / max(ev_batches, 1)
        else:
            eval_loss = evaluate(model, eval_loader, criterion, device)

        writer.add_scalar("train/loss", train_loss, epoch)
        writer.add_scalar("eval/loss", eval_loss, epoch)

        if eval_loss < best_eval_loss:
            best_eval_loss = eval_loss
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "eval_loss": eval_loss,
                "train_loss": train_loss,
                "obs_mode": args.obs_mode,
                "proprio_encoder_type": args.proprio_encoder_type,
            }, os.path.join(ckpt_dir, "best.pt"))

        elapsed = time.time() - t0
        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"train_loss: {train_loss:.4f} | eval_loss: {eval_loss:.4f} | "
              f"{elapsed:.0f}s")

    torch.save({
        "epoch": args.epochs,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "eval_loss": eval_loss,
        "train_loss": train_loss,
        "obs_mode": args.obs_mode,
        "proprio_encoder_type": args.proprio_encoder_type,
    }, os.path.join(ckpt_dir, "last.pt"))

    writer.close()

    print()
    print(f"Checkpoint saved: {ckpt_dir}/last.pt")
    print(f"Best checkpoint: {ckpt_dir}/best.pt (epoch {best_epoch}, eval_loss={best_eval_loss:.4f})")


if __name__ == "__main__":
    main()
