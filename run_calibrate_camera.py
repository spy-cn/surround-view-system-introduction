#!/usr/bin/env python3
"""
~~~~~~~~~~~~~~~~~~~~~~~~~~
鱼眼/普通 相机内参标定脚本
~~~~~~~~~~~~~~~~~~~~~~~~~~

使用示例：
    python calibrate_camera.py \
        -i 0 \
        -grid 9x6 \
        -out yaml/front.yaml \
        -framestep 20 \
        --resolution 640x480 \
        -fisheye
"""
import argparse
import os
import numpy as np
import cv2
# 导入之前定义的数据采集线程和多路缓冲区管理器，用于实时获取相机流画面
from surround_view import CaptureThread, MultiBufferManager
import surround_view.utils as utils


# 配置标定参数参数输出的目标根目录（当前工作目录下的 yaml 文件夹）
TARGET_DIR = os.path.join(os.getcwd(), "yaml")

# 默认生成的标定参数配置文件名
DEFAULT_PARAM_FILE = os.path.join(TARGET_DIR, "camera_params.yaml")


def main():
    # --------------------------------------------------------------------
    # 命令行参数解析
    # --------------------------------------------------------------------
    parser = argparse.ArgumentParser()

    # -i: 相机设备号，例如 0, 1, 2, 3 分别代表前、后、左、右
    parser.add_argument("-i", "--input", type=int, default=0,
                        help="input camera device")

    # -grid: 棋盘格内部角点的数量（行数x列数）。注意：是内部交叉点的个数，不是黑色方块的个数
    parser.add_argument("-grid", "--grid", default="9x6",
                        help="size of the calibrate grid pattern")

    # -r: 设置采集画面的分辨率（宽x高）
    parser.add_argument("-r", "--resolution", default="640x480",
                        help="resolution of the camera image")

    # -framestep: 帧步长。每隔 n 帧处理一次，避免连续帧画面高度相似导致计算多余，加快标定速度
    parser.add_argument("-framestep", type=int, default=20,
                        help="use every nth frame in the video")

    # -o: 输出的 YAML 参数文件路径
    parser.add_argument("-o", "--output", default=DEFAULT_PARAM_FILE,
                        help="path to output yaml file")

    # -fisheye: 如果你用的是超广角鱼眼相机，必须指定此参数，算法会切换到大畸变专用模型
    parser.add_argument("-fisheye", "--fisheye", action="store_true",
                        help="set true if this is a fisheye camera")

    # -flip: 图像旋转翻转标志（0表示不翻转，2表示180度倒转）
    parser.add_argument("-flip", "--flip", default=0, type=int,
                        help="flip method of the camera")

    # --no_gst: 强制不使用 gstreamer 管道打开（适用于普通 Windows/Linux 下的 USB 摄像头）
    parser.add_argument("--no_gst", action="store_true",
                        help="set true if not use gstreamer for the camera capture")

    args = parser.parse_args()

    # 创建用于存放 YAML 参数文件的文件夹
    if not os.path.exists(TARGET_DIR):
        os.mkdir(TARGET_DIR)

    # 预设在交互式标定窗口中打印的 UI 提示文字
    text1 = "press c to calibrate"    # 按 C 开始执行数学标定计算
    text2 = "press q to quit"         # 按 Q 退出
    text3 = "device: {}".format(args.input)
    font = cv2.FONT_HERSHEY_SIMPLEX   # 字体类型
    fontscale = 0.6                  # 字体大小

    # 解析分辨率字符串 (例如 "640x480" -> W=640, H=480)
    resolution_str = args.resolution.split("x")
    W = int(resolution_str[0])
    H = int(resolution_str[1])
    
    # 解析棋盘格内部角点尺寸 (例如 "9x6" -> (9, 6))
    grid_size = tuple(int(x) for x in args.grid.split("x"))
    
    # 构造标定板在三维世界坐标系（Real World Space）中的理想三维点阵
    # 默认每个格子的物理尺寸为 1.0（不影响畸变校正结果，只影响绝对尺度）
    grid_points = np.zeros((1, np.prod(grid_size), 3), np.float32)
    grid_points[0, :, :2] = np.indices(grid_size).T.reshape(-1, 2)

    objpoints = []  # 存储所有成功抓取帧中的【世界坐标系 3D 关键点】
    imgpoints = []  # 存储所有成功抓取帧中的【图像像素坐标系 2D 关键点】

    # --------------------------------------------------------------------
    # 初始化并启动相机硬件采集线程
    # --------------------------------------------------------------------
    device = args.input
    cap_thread = CaptureThread(device_id=device,
                               flip_method=args.flip,
                               resolution=(W, H),
                               use_gst=not args.no_gst)
    buffer_manager = MultiBufferManager()
    buffer_manager.bind_thread(cap_thread, buffer_size=8)
    
    if cap_thread.connect_camera():
        cap_thread.start() # 启动多线程后台采集图像
    else:
        print("cannot open device")
        return

    quit = False
    do_calib = False
    i = -1
    
    # --------------------------------------------------------------------
    # 实时图像循环：寻找并追踪棋盘格角点
    # --------------------------------------------------------------------
    while True:
        i += 1
        # 从采集缓冲区中取出最新的一帧原始图像
        img = buffer_manager.get_device(device).get().image
        
        # 根据设定的帧步长节流，跳过中间大部分帧，减轻 CPU 寻找角点的负担
        if i % args.framestep != 0:
            continue

        print("searching for chessboard corners in frame " + str(i) + "...")
        # 转换为灰度图（色彩信息对寻找角点没有帮助）
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 尝试在灰度图中寻找棋盘格的内部角点位置
        found, corners = cv2.findChessboardCorners(
            gray,
            grid_size,
            cv2.CALIB_CB_ADAPTIVE_THRESH +   # 自适应阈值二值化
            cv2.CALIB_CB_NORMALIZE_IMAGE +   # 自动做直方图均衡化归一化
            cv2.CALIB_CB_FILTER_QUADS        # 利用四边形几何特征过滤假特征点
        )
        
        # 如果标定板完全进入视野，并成功找到了所有的内部交点
        if found:
            # 设定亚像素精确化迭代终止条件（最大迭代30次，或精度达到 0.01 像素）
            term = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 0.01)
            # 在初始角点坐标周围进行数学逼近，获取【亚像素级】高精度 2D 像素坐标
            cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), term)
            print("OK")
            
            # 将该帧的 2D 像素点和对应的 3D 物理点加入全局列表中
            imgpoints.append(corners)
            objpoints.append(grid_points)
            
            # 在当前的彩色图像上绘制出彩色的角点连接线和顺序编号，便于用户直观查看
            cv2.drawChessboardCorners(img, grid_size, corners, found)

        # 在窗口左上角渲染 UI 提示字符串和当前相机ID
        cv2.putText(img, text1, (20, 70), font, fontscale, (255, 200, 0), 2)
        cv2.putText(img, text2, (20, 110), font, fontscale, (255, 200, 0), 2)
        cv2.putText(img, text3, (20, 30), font, fontscale, (255, 200, 0), 2)
        
        cv2.imshow("corners", img)
        
        # 监听键盘事件 1 毫秒
        key = cv2.waitKey(1) & 0xFF
        # 用户按下 'c'：准备终止画面追踪，开始执行最后的标定矩阵计算
        if key == ord("c"):
            print("\nPerforming calibration...\n")
            N_OK = len(objpoints)
            # 经验之谈：标定算法需要足够的几何约束。如果搜集到的有效画面少于 12 张，很难算准，甚至报错。
            if N_OK < 12:
                print("Less than 12 corners (%d) detected, calibration failed" %(N_OK))
                continue
            else:
                do_calib = True
                break # 跳出循环，去下方执行核心矩阵计算

        # 用户按下 'q'：放弃标定，直接退出
        elif key == ord("q"):
            quit = True
            break

    # --------------------------------------------------------------------
    # 清理并关闭相机
    # --------------------------------------------------------------------
    if quit:
        cap_thread.stop()
        cap_thread.disconnect_camera()
        cv2.destroyAllWindows()

    # --------------------------------------------------------------------
    # 核心数学计算阶段：求解内参和畸变矩阵
    # --------------------------------------------------------------------
    if do_calib:
        N_OK = len(objpoints)
        K = np.zeros((3, 3))  # 准备承接输出的 3x3 相机内参矩阵
        D = np.zeros((4, 1))  # 准备承接输出的 4x1 鱼眼畸变系数 (k1, k2, k3, k4)
        
        # 初始化旋转和平移外参向量矩阵的占位符
        rvecs = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(N_OK)]
        tvecs = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(N_OK)]
        
        # 鱼眼标定标志位配置
        calibration_flags = (cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC + # 重新计算外参
                             cv2.fisheye.CALIB_CHECK_COND +          # 检查雅可比矩阵条件数防止奇异值
                             cv2.fisheye.CALIB_FIX_SKEW)             # 强制令倾斜系数为 0 (像素垂直)

        # 情况 A：如果命令行里带了 `--fisheye` 参数，使用 OpenCV 专用的大角度鱼眼镜头相机模型进行非线性求解
        if args.fisheye:
            ret, mtx, dist, rvecs, tvecs = cv2.fisheye.calibrate(
                objpoints,
                imgpoints,
                (W, H),
                K,              # 输入并返回更新后的内参矩阵
                D,              # 输入并返回更新后的畸变系数
                rvecs,
                tvecs,
                calibration_flags,
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-6) # 优化求解终止条件
            )
        # 情况 B：普通窄角或小畸变镜头，采用经典的张正友标定法求解模型
        else:
            ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
                objpoints,
                imgpoints,
                (W, H),
                None,
                None)

        # --------------------------------------------------------------------
        # 保存标定参数数据
        # --------------------------------------------------------------------
        if ret: # 如果重投影重构误差收敛，标定成功
            # 开启 OpenCV 文件存储引擎，准备写入 YAML 文件
            fs = cv2.FileStorage(args.output, cv2.FILE_STORAGE_WRITE)
            fs.write("resolution", np.int32([W, H])) # 写入对应的标定分辨率
            fs.write("camera_matrix", K)             # 写入 3x3 内参
            fs.write("dist_coeffs", D)               # 写入畸变参数
            fs.release()                             # 写入硬盘并释放文件流锁
            print("successfully saved camera data")
            
            # 在画面上用粗红字写上“Success!”通知用户
            cv2.putText(img, "Success!", (220, 240), font, 2, (0, 0, 255), 2)
        else:
            cv2.putText(img, "Failed!", (220, 240), font, 2, (0, 0, 255), 2)

        # 最终在界面上定格展示结果画面，等待用户按任意键完全退出程序
        cv2.imshow("corners", img)
        cv2.waitKey(0)


if __name__ == "__main__":
    main()