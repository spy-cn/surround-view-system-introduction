"""
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
手动选择关键点以获取并生成相机鸟瞰投影映射矩阵
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
"""
import argparse
import os
import numpy as np
import cv2
# 导入之前定义的鱼眼相机模型、图形化点选择器以及图像显示辅助函数
from surround_view import FisheyeCameraModel, PointSelector, display_image
import surround_view.param_settings as settings


def get_projection_map(camera_model, image):
    """
    核心业务函数：通过用户手动点击图像关键点，计算当前相机的透视投影变换矩阵。

    :param camera_model: 鱼眼相机模型实例（FisheyeCameraModel）
    :param image: 读入的原始鱼眼图像
    :return: 标定并保存成功返回 True，否则返回 False
    """
    # 步骤 1：利用相机的内参和畸变系数，对输入的鱼眼图像进行去畸变矫正，让弯曲的地面标定线变直
    und_image = camera_model.undistort(image)
    name = camera_model.camera_name # 获取当前相机名称 (例如 "front")

    # 步骤 2：创建一个图形化关键点选择器实例。
    # 传入去畸变后的图像，窗口标题设为相机名称
    gui = PointSelector(und_image, title=name)

    # 步骤 3：从 param_settings.py 配置文件中获取当前相机对应的理想目标鸟瞰点像素坐标（4个点的数组）
    dst_points = settings.project_keypoints[name]

    # 步骤 4：开启事件主循环，等待用户在界面上依次点击标定布的 4 个角点
    # 如果用户按下回车键确认，choice 会返回 True (>0)；如果按 q 或关闭窗口，则返回 False
    choice = gui.loop()

    if choice > 0:
        # 步骤 5：确保用户点击了足够的点后，提取坐标数据
        # src: 用户在屏幕上实际点击的 4 个点的 2D 像素坐标 (输入源点)
        src = np.float32(gui.keypoints)
        # dst: 最终鸟瞰图中这 4 个点应该处于的理想俯视像素坐标 (目标点)
        dst = np.float32(dst_points)

        # 步骤 6：利用 OpenCV 经典的四点透视变换函数，求解出 3x3 的单应性变换矩阵（Homography Matrix）。
        # 该矩阵建立起了“斜向视角像素”到“垂直俯视角像素”之间的一一映射关系。
        camera_model.project_matrix = cv2.getPerspectiveTransform(src, dst)

        # 步骤 7：立刻用刚刚算出来的矩阵对去畸变图像进行一次模拟投影拉伸，生成局部鸟瞰图
        proj_image = camera_model.project(und_image)

        # 步骤 8：将拉伸后的鸟瞰图弹窗展示给用户确认，看看画面有没有被完美拉平
        ret = display_image("Bird's View", proj_image)
        if ret > 0:
            return True # 用户满意，接受并准备保存
        if ret < 0:
            cv2.destroyAllWindows() # 用户关闭了窗口或不满意

    return False


def main():
    """
    主程序入口：解析命令行参数并调度标定业务。
    """
    parser = argparse.ArgumentParser()

    # -camera: 必须指定的参数，只能从四个固定的相机名称中选择一个进行外参标定
    parser.add_argument("-camera", required=True,
                        choices=["front", "back", "left", "right"],
                        help="The camera view to be projected")

    # -scale: 可选参数，用于对去畸变后的图像进行宽高的缩放微调
    parser.add_argument("-scale", nargs="+", default=None,
                        help="scale the undistorted image")

    # -shift: 可选参数，用于对去畸变后的图像进行整体像素平移（X轴, Y轴）
    parser.add_argument("-shift", nargs="+", default=None,
                        help="shift the undistorted image")
    args = parser.parse_args()

    # 解析缩放参数，默认不缩放（1.0, 1.0）
    if args.scale is not None:
        scale = [float(x) for x in args.scale]
    else:
        scale = (1.0, 1.0)

    # 解析平移参数，默认不平移（0, 0）
    if args.shift is not None:
        shift = [float(x) for x in args.shift]
    else:
        shift = (0, 0)

    camera_name = args.camera

    # 根据选择的相机名称，拼接自动拼装出其对应的配置文件路径以及图片路径
    # 例如：yaml/front.yaml 和 images/front.png
    camera_file = os.path.join(os.getcwd(), "yaml", camera_name + ".yaml")
    image_file = os.path.join(os.getcwd(), "images", camera_name + ".png")

    # 读取离线标定图片
    image = cv2.imread(image_file)

    # 实例化当前相机的鱼眼模型（此时该模型内部只有第一步算出来的内参 K 和畸变 D）
    camera = FisheyeCameraModel(camera_file, camera_name)

    # 设置可能存在的缩放和平移偏置
    camera.set_scale_and_shift(scale, shift)

    # 执行关键点手动选择与矩阵投影求解
    success = get_projection_map(camera, image)

    if success:
        # 如果标定成功，调用模型的 save_data() 方法。
        # 它会在原本只有内参的 YAML 文件中，追加写入新算出的 `project_matrix`（3x3矩阵）。
        print("saving projection matrix to yaml")
        camera.save_data()
    else:
        print("failed to compute the projection map")


if __name__ == "__main__":
    main()