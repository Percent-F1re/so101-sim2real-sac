"""Standalone camera port detector for SO-101 fixed vs wrist USB cameras.

Usage (place the 40 mm blue cube on the table with the arm near HOME):
  python -u -m tools.detect_cameras_v355
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path
import time

import cv2
import numpy as np

from src.real_pickplace_ctrl_v350 import blue_center_roi


def discover_capture_devices() -> list[str]:
    """Return V4L2 capture nodes (index == 0), skipping metadata nodes like video1/video3."""
    devs = []
    sys_nodes = sorted(glob.glob('/sys/class/video4linux/video*'), key=lambda p: int(Path(p).name.replace('video', '')))
    for node in sys_nodes:
        idx_file = Path(node, 'index')
        if idx_file.exists():
            try:
                if int(idx_file.read_text().strip()) != 0:
                    continue
            except ValueError:
                pass
        dev = '/dev/' + Path(node).name
        if Path(dev).exists():
            devs.append(dev)
    return devs


def read_camera_name(dev: str) -> str:
    name_file = Path('/sys/class/video4linux', Path(dev).name, 'name')
    if name_file.exists():
        return name_file.read_text(errors='ignore').strip()
    return ''


def probe_camera(dev: str, warmup_frames: int = 8, sample_frames: int = 5) -> dict:
    """Open one camera, sample frames, and measure the blue cube blob area."""
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        return dict(dev=dev, ok=False, error='cannot_open', name=read_camera_name(dev))

    areas = []
    uvs = []
    reasons = []
    last_frame = None
    try:
        for _ in range(warmup_frames):
            cap.read()
            time.sleep(0.02)
        for _ in range(sample_frames):
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            last_frame = frame
            uv, reason, area = blue_center_roi(frame, allow_border=True)
            areas.append(int(area))
            reasons.append(reason)
            if uv is not None:
                uvs.append(uv)
            time.sleep(0.02)
    finally:
        cap.release()

    if last_frame is None:
        return dict(dev=dev, ok=False, error='no_frames', name=read_camera_name(dev))

    med_area = int(np.median(areas)) if areas else 0
    med_uv = np.median(np.vstack(uvs), axis=0).round(1).tolist() if uvs else None
    bright = float(np.mean(cv2.cvtColor(last_frame, cv2.COLOR_BGR2GRAY)))
    return dict(
        dev=dev,
        ok=True,
        name=read_camera_name(dev),
        area_px=med_area,
        uv=med_uv,
        reasons=sorted(set(reasons)),
        brightness=round(bright, 1),
        frame=last_frame,
    )


def classify_cameras(results: list[dict]) -> tuple[str | None, str | None, str]:
    """Identify (fixed_dev, wrist_dev, note) from blue-cube area ratio at HOME."""
    valid = [r for r in results if r.get('ok')]
    if len(valid) < 2:
        return None, None, f'仅检测到 {len(valid)} 路可用相机，需要 2 路。'

    # Prefer the two cameras with largest detected blue area (or first two if none see blue)
    by_area = sorted(valid, key=lambda r: r['area_px'], reverse=True)
    cam_big, cam_small = by_area[0], by_area[1]
    a_big, a_small = cam_big['area_px'], cam_small['area_px']

    # Normal HOME pose: wrist camera sees 40 mm cube much closer (~10000..30000 px)
    # than fixed tabletop camera (~2500..6500 px), ratio >= 1.8x.
    if a_small >= 800 and a_big >= 1.8 * a_small:
        return (
            cam_small['dev'],
            cam_big['dev'],
            f'高置信度识别（腕部面积 {a_big} px / 固定面积 {a_small} px = {a_big / a_small:.1f}x）',
        )
    # Case where arm is lifted/away so wrist camera does not see the cube, while fixed camera clearly sees it
    if a_small < 300 and 1500 <= a_big <= 7500:
        return (
            cam_big['dev'],
            cam_small['dev'],
            f'仅 {cam_big["dev"]} 看到桌面蓝色方块（面积 {a_big} px，符合固定相机视角；机械臂可能不在方块正上方）',
        )
    return (
        None,
        None,
        f'无法明确区分（检测面积分别为 {cam_big["dev"]}={a_big} px, {cam_small["dev"]}={a_small} px）。'
        '请将 40 mm 蓝色方块放在桌面初始区、机械臂置于 HOME 姿态后再重试。',
    )


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--devices', nargs='*', default=None, help='Optional explicit device paths (default: auto-scan /dev/video*)')
    p.add_argument('--save-preview', default='', help='Optional path to save side-by-side annotated JPEG')
    return p


def main(args):
    devs = args.devices if args.devices else discover_capture_devices()
    if not devs:
        raise SystemExit('未检测到任何 /dev/video* 摄像头设备，请先在 Windows 执行 usbipd attach。')

    print(f'扫描到 {len(devs)} 路视频采集设备: {devs}\n', flush=True)
    results = []
    for dev in devs:
        r = probe_camera(dev)
        results.append(r)
        if r['ok']:
            print(
                f"  {r['dev']:12s} | {r['name']:18s} | 蓝色面积={r['area_px']:6d} px | "
                f"质心={str(r['uv']):16s} | 亮度={r['brightness']:5.1f} | 状态={r['reasons']}",
                flush=True,
            )
        else:
            print(f"  {r['dev']:12s} | 打开失败: {r.get('error')}", flush=True)

    fixed_dev, wrist_dev, note = classify_cameras(results)
    print(f'\n判定结果: {note}', flush=True)
    if fixed_dev and wrist_dev:
        print(f'  固定相机 (--fixed-camera): {fixed_dev}')
        print(f'  腕部相机 (--wrist-camera): {wrist_dev}')
        print('\n可直接复制使用：')
        print(f'  --fixed-camera {fixed_dev} --wrist-camera {wrist_dev}')
        print(f'  export FIXED_CAM={fixed_dev} WRIST_CAM={wrist_dev}')

    if args.save_preview:
        panels = []
        for r in results:
            if not r.get('ok'):
                continue
            img = r['frame'].copy()
            role = 'FIXED' if r['dev'] == fixed_dev else 'WRIST' if r['dev'] == wrist_dev else 'UNKNOWN'
            cv2.putText(
                img,
                f"{r['dev']} [{role}] area={r['area_px']}px",
                (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )
            if r['uv'] is not None:
                cv2.circle(img, (int(r['uv'][0]), int(r['uv'][1])), 8, (0, 0, 255), 2)
            panels.append(img)
        if panels:
            out_path = Path(args.save_preview)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_path), np.hstack(panels))
            print(f'\n已保存预览图: {out_path}')


if __name__ == '__main__':
    main(parser().parse_args())
