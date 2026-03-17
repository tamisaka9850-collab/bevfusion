import argparse
import copy
import os

import mmcv
import numpy as np
import torch
from mmcv import Config
from torchpack.utils.config import configs
from tqdm import tqdm

from mmdet3d.core import LiDARInstance3DBoxes
from mmdet3d.core.utils import visualize_lidar
from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmcv.runner import load_checkpoint


def recursive_eval(obj, globals=None):
    if globals is None:
        globals = copy.deepcopy(obj)

    if isinstance(obj, dict):
        for key in obj:
            obj[key] = recursive_eval(obj[key], globals)
    elif isinstance(obj, list):
        for k, val in enumerate(obj):
            obj[k] = recursive_eval(val, globals)
    elif isinstance(obj, str) and obj.startswith("${") and obj.endswith("}"):
        obj = eval(obj[2:-1], globals)
        obj = recursive_eval(obj, globals)

    return obj

def unwrap_datacontainer(x):
    if hasattr(x, "data"):
        return x.data[0]
    return x


def move_to_device(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device, non_blocking=True)
    elif isinstance(x, list):
        return [move_to_device(v, device) for v in x]
    elif isinstance(x, tuple):
        return tuple(move_to_device(v, device) for v in x)
    elif isinstance(x, dict):
        return {k: move_to_device(v, device) for k, v in x.items()}
    else:
        return x

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", metavar="FILE")
    parser.add_argument("--mode", type=str, default="gt", choices=["gt", "pred"])
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    parser.add_argument("--bbox-score", type=float, default=0.3)
    parser.add_argument("--out-dir", type=str, default="viz_lidar")
    args, opts = parser.parse_known_args()

    configs.load(args.config, recursive=True)
    configs.update(opts)
    cfg = Config(recursive_eval(configs), filename=args.config)

    torch.backends.cudnn.benchmark = getattr(cfg, "cudnn_benchmark", False)

    os.makedirs(args.out_dir, exist_ok=True)

    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        torch.cuda.set_device(0)
    else:
        device = torch.device("cpu")

    dataset = build_dataset(cfg.data[args.split])
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=0,
        dist=False,
        shuffle=False,
    )

    model = None
    if args.mode == "pred":
        if args.checkpoint is None:
            raise ValueError("pred 模式必须提供 --checkpoint")
        model = build_model(cfg.model)
        load_checkpoint(model, args.checkpoint, map_location="cpu")
        model.to(device)
        model.eval()

    for i, data in enumerate(tqdm(data_loader)):
        metas = data["metas"].data[0][0]
        name = f'{metas["timestamp"]}-{metas["token"]}'

        if args.mode == "gt":
            if "gt_bboxes_3d" not in data:
                continue

            bboxes = data["gt_bboxes_3d"].data[0][0].tensor.numpy()
            labels = data["gt_labels_3d"].data[0][0].numpy()

            bboxes[..., 2] -= bboxes[..., 5] / 2
            bboxes = LiDARInstance3DBoxes(bboxes, box_dim=9)

        else:
            with torch.inference_mode():
                model_inputs = {}
                for k, v in data.items():
                    model_inputs[k] = unwrap_datacontainer(v)

                # 单卡时手动搬到 GPU
                model_inputs = move_to_device(model_inputs, device)

                # 你的当前模型 forward 接口要求这些参数名必须存在
                required_keys = [
                    "img",
                    "points",
                    "camera2ego",
                    "lidar2ego",
                    "lidar2camera",
                    "lidar2image",
                    "camera_intrinsics",
                    "camera2lidar",
                    "img_aug_matrix",
                    "lidar_aug_matrix",
                    "metas",
                ]
                for k in required_keys:
                    if k not in model_inputs:
                        model_inputs[k] = None

                outputs = model(return_loss=False, rescale=True, **model_inputs)

            if "boxes_3d" not in outputs[0]:
                bboxes = None
                labels = None
            else:
                bboxes = outputs[0]["boxes_3d"].tensor.cpu().numpy()
                scores = outputs[0]["scores_3d"].cpu().numpy()
                labels = outputs[0]["labels_3d"].cpu().numpy()

                keep = scores >= args.bbox_score
                bboxes = bboxes[keep]
                labels = labels[keep]

                bboxes[..., 2] -= bboxes[..., 5] / 2
                bboxes = LiDARInstance3DBoxes(bboxes, box_dim=9)

        lidar = data["points"].data[0][0].numpy()

        visualize_lidar(
            os.path.join(args.out_dir, f"{name}.png"),
            lidar,
            bboxes=bboxes,
            labels=labels,
            xlim=[cfg.point_cloud_range[d] for d in [0, 3]],
            ylim=[cfg.point_cloud_range[d] for d in [1, 4]],
            classes=cfg.object_classes,
        )


if __name__ == "__main__":
    main()