#!/usr/bin/env python3
"""
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
使用 4 张离线鱼眼图片生成全景鸟瞰图
（此脚本纯粹离线运行，不需要连接任何实体摄像头设备）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
"""
import argparse
import os
import numpy as np
import cv2
from PIL import Image
# 导入之前定义的鱼眼相机模型类和鸟瞰图拼接类
from surround_view import FisheyeCameraModel, BirdView
import surround_view.param_settings as settings


def generate_birdview(image_paths, yaml_dir="yaml", weights_path="weights.png",
                      masks_path="masks.png", output_path="birdview_result.png",
                      show_result=True):
    """
    核心业务函数：执行离线全景图合成流水线。
    """
    names = settings.camera_names  # ["front", "back", "left", "right"]

    # 1. 严格检查：确保输入的 4 张离线图片在硬盘中确实存在
    for i, name in enumerate(names):
        if not os.path.exists(image_paths[i]):
            raise FileNotFoundError(f"Image not found: {image_paths[i]}")

    # 2. 批量加载相机模型：
    # 根据 yaml 目录下的配置文件（如 front.yaml），恢复四台相机各自的镜头内参和外参矩阵
    yamls = [os.path.join(yaml_dir, name + ".yaml") for name in names]
    camera_models = [FisheyeCameraModel(yaml_file, name)
                     for yaml_file, name in zip(yamls, names)]

    # 3. 检查单应性投影矩阵（project_matrix）：
    # 投影矩阵代表如何把碗状的鱼眼画面拉平。如果该相机没做过投影标定，程序报错并提示先去跑标定脚本。
    for cam in camera_models:
        if cam.project_matrix is None:
            raise ValueError(
                f"Camera '{cam.camera_name}' missing project_matrix. "
                f"Run: python run_get_projection_maps.py -camera {cam.camera_name}"
            )

    # 4. 预处理阶段（前处理）：
    # 依次读取 4 张图，挨个进行：OpenCV读取 -> 鱼眼去畸变 -> 透视投影转换 -> 画面旋转/翻转
    projected = []
    for image_file, camera in zip(image_paths, camera_models):
        img = cv2.imread(image_file)
        if img is None:
            raise ValueError(f"Failed to read image: {image_file}")
        img = camera.undistort(img)  # 去畸变
        img = camera.project(img)  # 空间鸟瞰图投影
        img = camera.flip(img)  # 朝向翻转
        projected.append(img)  # 存入预处理完成的列表中
        print(f"Processed {camera.camera_name}: {img.shape}")

    # 5. 初始化全景大图拼接引擎
    birdview = BirdView()

    # 6. 加载或实时计算融合权重（Weights）和掩码（Masks）：
    # 如果硬盘里存在以前算好的权重图（weights.png）和掩码图（masks.png），就直接加载（节省时间）。
    if os.path.exists(weights_path) and os.path.exists(masks_path):
        print(f"Loading weights and masks from: {weights_path}, {masks_path}")
        birdview.load_weights_and_masks(weights_path, masks_path)
    else:
        # 如果是第一次运行或者文件丢了，则通过 4 张投影图的重叠区域现场计算出渐变融合权重
        print("Weights/masks not found, computing from images...")
        Gmat, Mmat = birdview.get_weights_and_masks(projected)
        # 将现场算出的权重和掩码矩阵保存为图片格式，方便下次免计算直接秒开
        Image.fromarray((Gmat * 255).astype(np.uint8)).save(weights_path)
        Image.fromarray(Mmat.astype(np.uint8)).save(masks_path)
        print(f"Saved weights to: {weights_path}")
        print(f"Saved masks to: {masks_path}")

    # 7. 核心拼接阶段（多图融合算法）：
    # 送入已经转为局部俯视的四路图像
    birdview.update_frames(projected)
    # 第一步：跨区域多摄像头亮度动态平衡调校（消除明暗差异分界线）
    # 第二步：将各个切片区域以及重叠边缘按照权重完美拼接成一个大矩阵
    birdview.make_luminance_balance().stitch_all_parts()
    # 第三步：对生成的大矩阵进行一次全局白平衡微调
    birdview.make_white_balance()

    # 8. 覆盖车辆图标：
    # 在全景图正中央的死角区域覆盖上漂亮的汽车正上方俯视图标
    if settings.car_image is not None:
        birdview.copy_car_image()
    else:
        print("Warning: images/car.png not found, skipping car overlay")

    # 9. 保存最终拼接结果图像到本地硬盘
    cv2.imwrite(output_path, birdview.image)
    print(f"Birdview saved to: {os.path.abspath(output_path)}")

    # 10. 展示拼接好的图像成果（带 GUI 容错机制）：
    if show_result:
        try:
            # 优先使用 OpenCV 窗口进行高性能的原生弹窗展示
            cv2.imshow("BirdView", birdview.image)
            print("Press any key to close window...")
            cv2.waitKey(0)  # 阻塞等待，按键盘任意键可以关闭窗口
            cv2.destroyAllWindows()
        except cv2.error as e:
            # 容错：如果是在没有安装图形界面的 Linux 服务器（SSH环境下）运行，OpenCV 弹窗会报错崩溃。
            # 此时代码会自动捕获异常，降级转为使用服务器更通用的 matplotlib 库将其绘制并存为预览静态图。
            print(f"OpenCV GUI not available: {e}")
            print("Trying matplotlib...")
            try:
                import matplotlib.pyplot as plt
                # OpenCV 的色彩空间是 BGR，matplotlib 要求 RGB，所以必须先做一次色彩通道转换
                rgb_image = cv2.cvtColor(birdview.image, cv2.COLOR_BGR2RGB)
                plt.figure(figsize=(10, 10))
                plt.imshow(rgb_image)
                plt.title("BirdView Result")
                plt.axis("off")  # 隐藏 XY 轴的像素坐标刻度
                plt.tight_layout()
                # 保存一份专用于网页或终端查看的预览图
                plt.savefig(output_path.replace(".png", "_preview.png"), dpi=150)
                plt.show()
                print(f"Preview saved to: {output_path.replace('.png', '_preview.png')}")
            except Exception as me:
                # 如果连 matplotlib 都没有，则彻底放弃弹窗，直接告诉用户看最终保存的图片即可
                print(f"matplotlib also failed: {me}")
                print(f"Result saved to: {os.path.abspath(output_path)}")

    return birdview.image


def main():
    """
    配置终端命令行解析参数（可以让用户在 Linux 终端中通过携带参数如 `--weights xxx.png` 灵活运行代码）
    """
    parser = argparse.ArgumentParser(
        description="Generate birdview from 4 fisheye images (no camera needed)")
    parser.add_argument("--front", default=os.path.join("images", "front.png"),
                        help="Front fisheye image path")
    parser.add_argument("--back", default=os.path.join("images", "back.png"),
                        help="Back fisheye image path")
    parser.add_argument("--left", default=os.path.join("images", "left.png"),
                        help="Left fisheye image path")
    parser.add_argument("--right", default=os.path.join("images", "right.png"),
                        help="Right fisheye image path")
    parser.add_argument("--yaml-dir", default="yaml",
                        help="Directory containing camera yaml files")
    parser.add_argument("--weights", default="weights.png",
                        help="Path to weights image")
    parser.add_argument("--masks", default="masks.png",
                        help="Path to masks image")
    parser.add_argument("-o", "--output", default="birdview_result.png",
                        help="Output birdview image path")
    parser.add_argument("--no-display", action="store_true",
                        help="Save result without displaying window")
    args = parser.parse_args()
    print(args.front, args.back, args.left, args.right, args.yaml_dir, args.weights, )

    # 【注意】：在源码的下方，原作者在这里写死了一个硬编码的绝对绝对路径数组 `image_paths`。
    # 即使你在命令行里指定了 `--front` 别的地方的图片，由于这行代码的存在，它依然会**强制读取**下面这个 C 盘路径下的图片。
    image_paths = [
        r"C:\pablo\05_self_code\surround-view-system-introduction\images\front.png",
        r"C:\pablo\05_self_code\surround-view-system-introduction\images\back.png",
        r"C:\pablo\05_self_code\surround-view-system-introduction\images\left.png",
        r"C:\pablo\05_self_code\surround-view-system-introduction\images\right.png"
    ]

    # 启动全景合成业务
    generate_birdview(
        image_paths,
        yaml_dir=args.yaml_dir,
        weights_path=args.weights,
        masks_path=args.masks,
        output_path=args.output,
        show_result=not args.no_display
    )


if __name__ == "__main__":
    main()