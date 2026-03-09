import argparse
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist   # ⭐ 改成官方分布式
from mmcv import Config

from mmdet3d.apis import train_model
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from mmdet3d.utils import get_root_logger, convert_sync_batchnorm, recursive_eval
from torchpack.environ import auto_set_run_dir, set_run_dir
from torchpack.utils.config import configs


# ===============================
# ⭐ 新增：官方 torchrun 初始化
# ===============================
def init_dist():
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)  # ✅ 先绑卡
    dist.init_process_group(backend="nccl", init_method="env://")  # ✅ 明确用 torchrun 的环境变量
    return local_rank


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("config", metavar="FILE", help="config file")
    parser.add_argument("--run-dir", metavar="DIR", help="run directory")
    args, opts = parser.parse_known_args()

    # ===============================
    # ⭐ 初始化分布式
    # ===============================
    local_rank = init_dist()
    world_size = dist.get_world_size()
    is_distributed = world_size > 1

    configs.load(args.config, recursive=True)
    configs.update(opts)

    cfg = Config(recursive_eval(configs), filename=args.config)

    torch.backends.cudnn.benchmark = cfg.cudnn_benchmark

    if args.run_dir is None:
        args.run_dir = auto_set_run_dir()
    else:
        set_run_dir(args.run_dir)
    cfg.run_dir = args.run_dir

    cfg.dump(os.path.join(cfg.run_dir, "configs.yaml"))

    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    log_file = os.path.join(cfg.run_dir, f"{timestamp}.log")

    logger = get_root_logger(log_file=log_file)

    if local_rank == 0:
        logger.info(f"Config:\n{cfg.pretty_text}")

    # ===============================
    # 随机种子
    # ===============================
    if cfg.seed is not None:
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)

    datasets = [build_dataset(cfg.data.train)]

    model = build_model(cfg.model)
    model.init_weights()

    if cfg.get("sync_bn", None):
        if not isinstance(cfg["sync_bn"], dict):
            cfg["sync_bn"] = dict(exclude=[])
        model = convert_sync_batchnorm(model, exclude=cfg["sync_bn"]["exclude"])

    if local_rank == 0:
        logger.info(f"Model:\n{model}")

    # ===============================
    # ⭐ 关键：distributed=True
    # ===============================
    train_model(
        model,
        datasets,
        cfg,
        distributed=is_distributed,   # ⭐ 改这里
        validate=False,
        timestamp=timestamp,
    )


if __name__ == "__main__":
    main()
