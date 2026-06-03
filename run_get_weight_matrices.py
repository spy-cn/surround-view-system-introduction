import os
import numpy as np
import cv2
from PIL import Image
# 导入环视系统的核心算法组件：相机模型类、显示辅助函数、全景鸟瞰图拼接类
from surround_view import FisheyeCameraModel, display_image, BirdView
import surround_view.param_settings as settings


def main():
    # 1. 基础资源路径初始化
    names = settings.camera_names  # 获取相机名称列表：["front", "back", "left", "right"]

    # 构建 4 张离线测试图片的完整路径列表 (images/front.png, images/back.png ...)
    images = [os.path.join(os.getcwd(), "images", name + ".png") for name in names]

    # 构建 4 个对应的 YAML 标定参数文件路径列表 (yaml/front.yaml, yaml/back.yaml ...)
    yamls = [os.path.join(os.getcwd(), "yaml", name + ".yaml") for name in names]

    # 批量实例化 4 个相机的鱼眼数学模型（自动加载内参、畸变系数及投影变换矩阵）
    camera_models = [FisheyeCameraModel(camera_file, camera_name)
                     for camera_file, camera_name in zip(yamls, names)]

    # 2. 图像前处理流水线
    projected = []  # 用于存储 4 路相机处理完毕后的局部鸟瞰图
    for image_file, camera in zip(images, camera_models):
        img = cv2.imread(image_file)  # 从硬盘读取原始鱼眼图片

        # 算法三部曲：
        img = camera.undistort(img)  # 步骤 A: 鱼眼去畸变校正
        img = camera.project(img)  # 步骤 B: 空间透视投影变换（拉平视角）
        img = camera.flip(img)  # 步骤 C: 图像朝向角度翻转

        projected.append(img)  # 将生成的准鸟瞰单片图存入列表

    # 3. 核心拼接与权重计算
    birdview = BirdView()  # 实例化全景鸟瞰图拼接引擎

    # 【最核心的一步】：计算重叠区域的动态融合权重（Gmat）与盲区掩码（Mmat）
    # Gmat (Gain Matrix): 存储各个像素点的融合权重（如 0.0~1.0 的渐变值），用于在缝隙重叠处进行羽化淡入淡出，消除硬接缝。
    # Mmat (Mask Matrix): 存储图像拼接的区域掩码，用于标定哪些像素属于纯色区，哪些属于融合区。
    Gmat, Mmat = birdview.get_weights_and_masks(projected)

    # 将处理好的 4 路局部俯视图送入拼接引擎中
    birdview.update_frames(projected)

    # 执行拼接算法链：
    # make_luminance_balance(): 跨摄像头明暗亮度动态平衡（防止拼接出来一块黑一块白）
    # stitch_all_parts(): 执行九宫格核心拼接，将 4 张图无缝融合成一张全景大图矩阵
    birdview.make_luminance_balance().stitch_all_parts()

    # 对无缝拼接后的大图进行全局白平衡微调，让整体色彩表现更自然一致
    birdview.make_white_balance()

    # 在全景大图正中央的车辆视觉死角（车身盲区），强行覆盖上等比例缩放好的汽车俯视图标
    birdview.copy_car_image()

    # 4. 结果展示与资源持久化保存
    # 弹窗展示最终合成的全景环视大图，并等待用户交互
    ret = display_image("BirdView Result", birdview.image)

    # 如果用户在窗口中看完了效果并按下“Enter (回车键)”确认保存 (ret 会大于 0)
    if ret > 0:
        print("Saving computed weights and masks to disk...")
        # 为什么 Gmat 要乘以 255？
        # 因为计算出来的原始权重 Gmat 矩阵内部是 0.0 到 1.0 之间的浮点数。
        # 为了能将其保存为可视化、人类可读的 8 位无符号单通道灰度图片（0~255），需要等比例放大。
        Image.fromarray((Gmat * 255).astype(np.uint8)).save("weights.png")

        # 掩码矩阵 Mmat 内部本身就是区域整型分类标识，直接保存为图片即可
        Image.fromarray(Mmat.astype(np.uint8)).save("masks.png")
        print("Successfully saved weights.png and masks.png.")


if __name__ == "__main__":
    main()