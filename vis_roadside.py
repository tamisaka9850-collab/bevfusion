# Copyright (c) Phigent Robotics. All rights reserved.
import argparse
import json
import os
import mmcv
from mmcv import Config
from torchpack.utils.config import configs
import pickle
# from mmdet3d.datasets import build_dataloader, build_dataset
# from mmdet3d.core import (CameraInstance3DBoxes, bbox3d2result,
#                           show_multi_modality_result)
from mmdet3d.core import CameraInstance3DBoxes
import cv2
import numpy as np
from pyquaternion.quaternion import Quaternion
from mmdet3d.core.utils import visualize_camera, visualize_lidar_my, visualize_map
import copy

from mmdet3d.core.bbox.structures.lidar_box3d import LiDARInstance3DBoxes as LB
from mmdet3d.core.bbox import get_box_type

intrincs_dy = {
    'CAM_FRONT': 'P0',
    'CAM_FRONT_LEFT': 'P3',
    'CAM_FRONT_RIGHT': 'P1',
    'CAM_BACK': 'P5',
    'CAM_BACK_LEFT': 'P4',
    'CAM_BACK_RIGHT': 'P2'
}

Trv2c_dy = {
    'CAM_FRONT': 'Tr_velo_to_cam_0',
    'CAM_FRONT_LEFT': 'Tr_velo_to_cam_3',
    'CAM_FRONT_RIGHT': 'Tr_velo_to_cam_1',
    'CAM_BACK': 'Tr_velo_to_cam_5',
    'CAM_BACK_LEFT': 'Tr_velo_to_cam_4',
    'CAM_BACK_RIGHT': 'Tr_velo_to_cam_2'
}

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
# point_cloud_range = [-54.0, -54.0, -5.0, 54.0, 54.0, 3.0]
def check_point_in_img(points, height, width):
    valid = np.logical_and(points[:, 0] >= 0, points[:, 1] >= 0)
    valid = np.logical_and(
        valid, np.logical_and(points[:, 0] < width, points[:, 1] < height))
    return valid


def depth2color(depth):
    gray = max(0, min((depth + 2.5) / 3.0, 1.0))
    max_lumi = 200
    colors = np.array(
        [[max_lumi, 0, max_lumi], [max_lumi, 0, 0], [max_lumi, max_lumi, 0],
         [0, max_lumi, 0], [0, max_lumi, max_lumi], [0, 0, max_lumi]],
        dtype=np.float32)
    if gray == 1:
        return tuple(colors[-1].tolist())
    num_rank = len(colors) - 1
    rank = np.floor(gray * num_rank).astype(np.int)
    diff = (gray - rank / num_rank) * num_rank
    return tuple(
        (colors[rank] + (colors[rank + 1] - colors[rank]) * diff).tolist())


def lidar2img(points_lidar, calib, view):
    points_lidar_homogeneous = \
        np.concatenate([points_lidar,
                        np.ones((points_lidar.shape[0], 1),
                                dtype=points_lidar.dtype)], axis=1)
    # camera2lidar = np.eye(4, dtype=np.float32)
    # camera2lidar[:3, :3] = camrera_info['sensor2lidar_rotation']
    # camera2lidar[:3, 3] = camrera_info['sensor2lidar_translation']
    lidar2camera = calib[Trv2c_dy[view]]
    points_camera_homogeneous = points_lidar_homogeneous @ lidar2camera.T
    points_camera = points_camera_homogeneous[:, :3]
    valid = np.ones((points_camera.shape[0]),dtype=bool)
    valid = np.logical_and(points_camera[:, -1] > 0.5, valid)
    points_camera = points_camera / points_camera[:, 2:3]
    camera2img = calib[intrincs_dy[view]][:3, :3]
    points_img = points_camera @ camera2img.T
    points_img = points_img[:, :2]
    return points_img, valid

def get_lidar2global(infos):
    lidar2ego = np.eye(4, dtype=np.float32)
    lidar2ego[:3, :3] = Quaternion(infos['lidar2ego_rotation']).rotation_matrix
    lidar2ego[:3, 3] = infos['lidar2ego_translation']
    ego2global = np.eye(4, dtype=np.float32)
    ego2global[:3, :3] = Quaternion(
        infos['ego2global_rotation']).rotation_matrix
    ego2global[:3, 3] = infos['ego2global_translation']
    return ego2global @ lidar2ego

def get_ann_info(data_infos):
    """Get annotation info according to the given index.

    Args:
        index (int): Index of the annotation data to get.

    Returns:
        dict: annotation information consists of the following keys:

            - gt_bboxes_3d (:obj:`LiDARInstance3DBoxes`):
                3D ground truth bboxes.
            - gt_labels_3d (np.ndarray): Labels of ground truths.
            - gt_bboxes (np.ndarray): 2D ground truth bboxes.
            - gt_labels (np.ndarray): Labels of ground truths.
            - gt_names (list[str]): Class names of ground truths.
            - difficulty (int): Difficulty defined by KITTI.
                0, 1, 2 represent xxxxx respectively.
    """
    # Use index to get the annos, thus the evalhook could also use this api
    box_type_3d = 'LiDAR'
    box_type_3d, box_mode_3d = get_box_type(box_type_3d)
    info = data_infos
    rect = info['calib']['R0_rect'].astype(np.float32)
    Trv2c = info['calib']['Tr_velo_to_cam_0'].astype(np.float32)

    annos = info['annos']
    # we need other objects to avoid collision when sample
    loc = annos['location']
    dims = annos['dimensions']
    rots = annos['rotation_y']
    gt_names = annos['name']
    gt_bboxes_3d = np.concatenate([loc, dims, rots[..., np.newaxis]],
                                  axis=1).astype(np.float32)

    # convert gt_bboxes_3d to velodyne coordinates
    gt_bboxes_3d = CameraInstance3DBoxes(gt_bboxes_3d).convert_to(
        box_mode_3d, np.linalg.inv(rect @ Trv2c))

    anns_results = dict(
        gt_bboxes_3d=gt_bboxes_3d,
        gt_names=gt_names,
        )
    return anns_results




def parse_args():
    parser = argparse.ArgumentParser(description='Visualize the predicted '
                                     'result of nuScenes')
    parser.add_argument(
        'res', help='Path to the predicted result in json format')
    parser.add_argument('--config', help='test config file path')
    parser.add_argument(
        '--vis_gt',
        action='store_true',
        help='whether to vis gt-bboxes')
    parser.add_argument(
        '--show-range',
        type=int,
        default=50,
        help='Range of visualization in BEV')
    parser.add_argument(
        '--canva-size', type=int, default=1000, help='Size of canva in pixel')
    parser.add_argument(
        '--vis-frames',
        type=int,
        default=5500,
        help='Number of frames for visualization')
    parser.add_argument(
        '--scale-factor',
        type=int,
        default=5,
        help='Trade-off between image-view and bev in size of '
        'the visualized canvas')
    parser.add_argument(
        '--thred',
        type=float,
        default=0.1,
        help='Threshold the predicted results')
    parser.add_argument('--draw-gt', action='store_true')
    parser.add_argument(
        '--version',
        type=str,
        default='val',
        help='Version of nuScenes dataset')
    parser.add_argument(
        '--root_path',
        type=str,
        default='./data/roadside_11_13_campus/kitti_format/',
        help='Path to nuScenes dataset')
    parser.add_argument(
        '--save_path',
        type=str,
        default='./vis',
        help='Path to save visualization results')
    parser.add_argument(
        '--format',
        type=str,
        default='image',
        choices=['video', 'image'],
        help='The desired format of the visualization result')
    parser.add_argument(
        '--fps', type=int, default=10, help='Frame rate of video')
    parser.add_argument(
        '--video-prefix', type=str, default='vis', help='name of video')
    args = parser.parse_args()
    return args


color_map = {'Car': (255, 158, 0), 'Pedestrian': (0, 0, 230), 'Cyclist': (120, 0, 120)}


def main():
    load_interval = 1
    args = parse_args()
    # load predicted results
    res = json.load(open(args.res, 'r'))
    configs.load(args.config, recursive=True)
    # configs.update(opts)

    cfg = Config(recursive_eval(configs), filename=args.config)
    # load dataset information
    info_path = \
        args.root_path + '/roadside_infos_val.pkl'
    dataset = pickle.load(open(info_path, 'rb'))
    dataset = dataset[::load_interval]


    # prepare save path and medium
    vis_dir = args.save_path
    vis_dir_pre = vis_dir + '/pre'
    vis_dir_gt = vis_dir + '/gt'
    if args.vis_gt:
        vis_dir = vis_dir_gt
    else:
        vis_dir = vis_dir_pre
    if not os.path.exists(vis_dir):
        os.makedirs(vis_dir)
    print('saving visualized result to %s' % vis_dir)
    scale_factor = args.scale_factor
    canva_size = args.canva_size
    show_range = args.show_range

    if args.format == 'video':
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        vout = cv2.VideoWriter(
            os.path.join(vis_dir, '%s.mp4' % args.video_prefix), fourcc,
            args.fps, (1536+788, 648))

    draw_boxes_indexes_bev = [(0, 1), (1, 2), (2, 3), (3, 0)]
    draw_boxes_indexes_img_view = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5),
                                   (5, 6), (6, 7), (7, 4), (0, 4), (1, 5),
                                   (2, 6), (3, 7)]
    views = ['CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT',
             'CAM_BACK_LEFT','CAM_BACK','CAM_BACK_RIGHT']
    print('start visualizing results')
    for cnt, infos in enumerate(
            dataset[:min(args.vis_frames, len(dataset))]):
        print(cnt)
        if cnt % 10 == 0:
            print('%d/%d' % (cnt, min(args.vis_frames, len(dataset))))
        # collect instances

        image_idx = infos['cams']['image_idx']
        if args.vis_gt:
            gt_boxes = get_ann_info(dataset[cnt])
            if gt_boxes['gt_names'].shape[0] == 0:
                boxes = np.zeros((0, 9), dtype=np.float32)
                corners_lidar = np.zeros((0, 3), dtype=np.float32)
            else:
                boxes = gt_boxes['gt_bboxes_3d']
                corners_lidar = gt_boxes['gt_bboxes_3d'].corners.numpy().reshape(-1, 3)
        else:

            pred_res = res['results'][str(image_idx)]
            pred_scores = np.array(pred_res['scores_3d'])
            indices = pred_scores >= args.thred
            pred_boxes = np.array(pred_res['boxes'], dtype=np.float32)
            pred_laebl = np.array(pred_res['label_3d'])
            pred_scores = pred_scores[indices]
            pred_boxes = pred_boxes[indices]
            pred_laebl = pred_laebl[indices]
            if len(pred_boxes) == 0:
                boxes = np.zeros((0, 9), dtype=np.float32)
                corners_lidar = np.zeros((0, 3), dtype=np.float32)
            else:
                boxes = LB(pred_boxes, box_dim=pred_boxes.shape[-1], origin=(0.5, 0.5, 0))
                corners_lidar = boxes.corners.numpy().reshape(-1, 3)



        # image view
        imgs = []


        for view in views:
            img = cv2.imread(infos['cams'][view]['data_path'])
            # draw instances
            corners_img, valid = lidar2img(corners_lidar, infos['calib'], view)
            valid = np.logical_and(valid,
                                   check_point_in_img(corners_img,
                                                      img.shape[0],
                                                      img.shape[1]))
            valid = valid.reshape(-1, 8)
            corners_img = corners_img.reshape(-1, 8, 2).astype(np.int32)
            for aid in range(valid.shape[0]):
                if args.vis_gt:
                    color_choose = color_map[gt_boxes['gt_names'][aid]]
                else:
                    color_choose = color_map[pred_laebl[aid]]
                for index in draw_boxes_indexes_img_view:
                    if valid[aid, index[0]] or valid[aid, index[1]]:
                        cv2.line(img,
                                 corners_img[aid, index[0]],
                                 corners_img[aid, index[1]],
                                 color=color_choose,
                                 thickness=scale_factor)

            # mmcv.imwrite(img, '/home/cxt/BEVDet-dev2.0/vis/debug/ceshi.png')
            imgs.append(img)


        #bev_view'
        lidar_path = os.path.join(cfg.dataset_root, infos['point_cloud']['velodyne_path'])
        lidar_points = np.fromfile(lidar_path, dtype=np.float32)
        lidar_points = lidar_points.reshape(-1, 4)[:, :3]
        x_range = (-54, 54)
        y_range = (-54, 54)

        # 将点云数据限制在指定范围内
        filtered_points = lidar_points[
            (lidar_points[:, 0] >= x_range[0]) & (lidar_points[:, 0] <= x_range[1]) &
            (lidar_points[:, 1] >= y_range[0]) & (lidar_points[:, 1] <= y_range[1])
            ]
        bev_img = visualize_lidar_my(
            os.path.join(vis_dir,"lidar", f"{image_idx}.png"),
            filtered_points,
            bboxes=boxes,
            labels=gt_boxes['gt_names'] if args.vis_gt else pred_laebl,
            xlim=[cfg.point_cloud_range[d] for d in [0, 3]],
            ylim=[cfg.point_cloud_range[d] for d in [1, 4]],
            classes=cfg.object_classes,
        )
        rotated_bev_img = cv2.rotate(bev_img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        rotated_bev_img = cv2.resize(rotated_bev_img, (788,648))

        # fuse image-view and bev
        img_view = np.zeros((1080*2, 1920 * 3, 3),
                       dtype=np.uint8)
        img_view[:1080, :, :] = np.concatenate(imgs[:3], axis=1)
        img_view[1080:, :, :] = np.concatenate(imgs[3:], axis=1)

        img_view = cv2.resize(img_view, (int(1920 / scale_factor * 4),
                               int(1080 / scale_factor * 3 )))

        img = np.zeros((648, 1536+788,3), dtype=np.uint8)
        img[:648, :1536, :] = img_view
        img[:648, 1536:, :] = rotated_bev_img
        print('img.shape', img.shape)
        # w_begin = int((1600 * 3 / scale_factor - canva_size) // 2)
        # img[int(900 / scale_factor):int(900 / scale_factor) + canva_size,
        #     w_begin:w_begin + canva_size, :] = canvas

        if args.format == 'image':

            cv2.imwrite(os.path.join(vis_dir, '%s.jpg' % image_idx), img)
        elif args.format == 'video':
            vout.write(img)
    if args.format == 'video':
        vout.release()


if __name__ == '__main__':
    main()
