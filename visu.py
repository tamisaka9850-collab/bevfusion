import json
import cv2
import numpy as np
from tqdm import tqdm
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import Box
from pyquaternion import Quaternion
import argparse


# ===============================
# 3D box -> image 投影
# ===============================
def draw_box(img, box, intrinsic):
    corners = box.corners()

    pts = intrinsic @ corners
    pts = pts[:2] / pts[2:]

    pts = pts.T.astype(int)

    lines = [
        [0,1],[1,2],[2,3],[3,0],
        [4,5],[5,6],[6,7],[7,4],
        [0,4],[1,5],[2,6],[3,7]
    ]

    for i,j in lines:
        cv2.line(img, tuple(pts[i]), tuple(pts[j]), (0,255,0), 2)


# ===============================
# 主函数
# ===============================
def main():

    parser = argparse.ArgumentParser()
    parser.add_argument('--json', required=True)
    parser.add_argument('--dataroot', required=True)
    parser.add_argument('--version', default='v1.0-mini')
    parser.add_argument('--camera', default='CAM_FRONT')
    parser.add_argument('--out', default='output.mp4')
    parser.add_argument('--fps', type=int, default=10)
    parser.add_argument('--score_thr', type=float, default=0.1)

    args = parser.parse_args()


    print("Loading nuScenes...")
    nusc = NuScenes(
        version=args.version,
        dataroot=args.dataroot,
        verbose=False
    )

    print("Loading results json...")
    results = json.load(open(args.json))['results']


    # video writer
    first_token = list(results.keys())[0]
    sample = nusc.get('sample', first_token)
    cam_token = sample['data'][args.camera]
    sd = nusc.get('sample_data', cam_token)
    img = cv2.imread(nusc.get_sample_data_path(cam_token))

    h, w = img.shape[:2]

    writer = cv2.VideoWriter(
        args.out,
        cv2.VideoWriter_fourcc(*'mp4v'),
        args.fps,
        (w, h)
    )


    print("Rendering video...")

    for token in tqdm(results.keys()):

        sample = nusc.get('sample', token)
        cam_token = sample['data'][args.camera]

        img_path = nusc.get_sample_data_path(cam_token)
        img = cv2.imread(img_path)

        sd = nusc.get('sample_data', cam_token)
        cs = nusc.get('calibrated_sensor', sd['calibrated_sensor_token'])
        pose = nusc.get('ego_pose', sd['ego_pose_token'])

        intrinsic = np.array(cs['camera_intrinsic'])

        pred_list = results[token]

        for obj in pred_list:

            if obj['detection_score'] < args.score_thr:
                continue

            box = Box(
                obj['translation'],
                obj['size'],
                Quaternion(obj['rotation'])
            )

            box.translate(-np.array(pose['translation']))
            box.rotate(Quaternion(pose['rotation']).inverse)

            box.translate(-np.array(cs['translation']))
            box.rotate(Quaternion(cs['rotation']).inverse)

            draw_box(img, box, intrinsic)

            text = f"{obj['detection_name']} {obj['detection_score']:.2f}"
            cv2.putText(
                img,
                text,
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,0),
                2
            )

        writer.write(img)

    writer.release()

    print("Done!")
    print("Saved to:", args.out)


if __name__ == '__main__':
    main()
