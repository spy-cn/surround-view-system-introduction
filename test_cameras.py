#!/usr/bin/env python3

import cv2
import time


def get_cam_lst(cam_lst=range(0, 24)):
    """
    自动扫描并获取系统当前真正挂载且可用的摄像头设备 ID 列表。

    :param cam_lst: 需要轮询测试的设备 ID 范围，默认扫描 0 到 23 号通道
    :return: 包含所有检测通过、能正常读取画面的可用相机 ID 列表（例如 [3, 4, 5, 6]）
    """
    arr = []
    for iCam in cam_lst:
        # 尝试使用当前索引号初始化 OpenCV 视频捕获对象
        cap = cv2.VideoCapture(iCam)

        # 核心检测：尝试抓取并解码该相机的一帧图像。
        # cap.read() 返回一个元组 (bool, frame)。如果 bool 为 False，说明该通道没有相机或硬件报错
        if not cap.read()[0]:
            continue  # 检测失败，直接跳过，测试下一个
        else:
            arr.append(iCam)  # 检测成功，说明此物理摄像头完好且在线，记录它的 ID

        # 及时释放底层硬件驱动锁，避免因占用过多摄像头导致系统崩溃或内存泄露
        cap.release()
    return arr


def show_cam_img(caps, cam_list):
    """
    核心交互式窗口控制函数：在一个窗口里循环渲染相机画面，并监听键盘事件实现切换和抓拍。

    :param caps: 已经打开并初始化好的 OpenCV VideoCapture 对象列表
    :param cam_list: 与 caps 一一对应的相机物理 ID 列表
    """
    print("INFO: Press 'q' to quit! Press 's' to save a picture, 'n' to change to next camera device!")
    idx = 0  # 当前正在窗口中显示的相机在 caps 列表中的索引位置

    while True:
        # 取出当前选中的摄像头对象
        cap_device = caps[idx]
        # 读取一帧实时画面
        ret, frame = cap_device.read()

        if ret:
            # 在名为 'video' 的大窗口中刷新并显示当前相机的视频流
            cv2.imshow('video', frame)
        else:
            print("ERROR: failed read frame!")

        # 监听键盘输入，等待时间为 1 毫秒
        c = cv2.waitKey(1)

        # 【快捷键 Q】：退出测试，准备关闭程序
        if c == ord('q'):
            break

        # 【快捷键 N】：切歌！无缝切换到系统中的下一个摄像头画面
        if c == ord('n'):
            idx += 1
            # 如果已经切到了最后一个相机的尽头，则重置指针，重新回到第 0 个相机（形成循环滚动）
            if idx >= len(caps):
                idx = 0
            continue  # 跳过本次循环剩余代码，立刻去读取新相机的一帧

        # 【快捷键 S】：抓拍！将当前相机的实时画面冷冻并保存为一张本地高清 PNG 图片
        if c == ord('s'):
            if ret:
                # 动态构建文件名，格式为：video[相机真实ID]_[当前精确系统时间].png
                # 例如：video4_2026-06-03_15:30:00.png
                name = 'video{0}_{1}.png'.format(cam_list[idx],
                                                 time.strftime("%Y-%m-%d_%H:%M:%S", time.localtime()))
                # 调用 OpenCV 的图像写入函数保存文件
                cv2.imwrite(name, frame)
                print("saved file: %s!" % name)

    # 当用户按下 'q' 退出后，安全销毁并关闭所有创建的图像窗口
    cv2.destroyAllWindows()


def init_caps(cam_list, resolution=(1280, 720)):
    """
    高性能批量初始化函数：一次性打开并高规格配置所有可用摄像头的底层通道。

    :param cam_list: 需要打开的相机 ID 列表
    :param resolution: 期望配置的物理分辨率，默认拉取 720P (1280x720) 高清流
    :return: 包含所有初始化完毕的 VideoCapture 对象的数组
    """
    caps = []
    for iCam in cam_list:
        cap = cv2.VideoCapture(iCam)

        # 【性能调优核心】：强制告诉摄像头硬件采用 MJPEG 压缩编码格式输出视频流。
        # 如果不加这行，很多 USB 摄像头会默认采用 YUYV 未压缩格式，导致多路摄像头并行时
        # 瞬间挤爆 USB 总线带宽，造成严重的画面卡顿、卡死或报错。
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

        # 强制设置相机的输出分辨率宽度
        cap.set(3, resolution[0])
        # 强制设置相机的输出分辨率高度
        cap.set(4, resolution[1])

        caps.append(cap)

    return caps


def deinit_caps(cap_list):
    """
    释放回收资源：批量关闭所有打开的相机设备锁，防止程序退出后底层驱动被死锁。
    """
    for cap in cap_list:
        cap.release()


def show_cameras(video_list=None):
    """
    主控业务调度函数。
    """
    if video_list == None:
        # 模式一：如果用户没指定名单，开启全盘盲扫模式
        print("Start to search all available camera devices, please wait... ")
        cam_list = get_cam_lst()
        err_msg = "cannot find any video device!"
    else:
        # 模式二：用户指定了特定的通道名单，只在这个名单里做可用性复核
        cam_list = get_cam_lst(video_list)
        err_msg = "cannot find available video device in list: {0}!".format(video_list) + \
                  "\nPlease check the video devices in /dev/v4l/by-path/ folder!"

    # 容错：如果全盘扫描下来一个活着的相机都没看到，直接报错终止
    if len(cam_list) < 1:
        print("ERROR: " + err_msg)
        return

    # 打印最终成功上线的相机列表（例如：Available video device list is [0, 4, 5, 12]）
    print("Available video device list is {}".format(cam_list))

    # 批量初始化打开这些相机并配置 720P MJPEG 流
    caps = init_caps(cam_list)
    # 启动交互式预览和抓拍主循环
    show_cam_img(caps, cam_list)
    # 善后工作：安全释放所有相机资源
    deinit_caps(caps)


if __name__ == "__main__":
    # 【使用技巧 1】 如果你已经明确知道了自己相机的 ID 名单（例如 2, 6, 10, 14），
    # 那么你可以取消下方这行代码的注释，并把上面的 `show_cameras()` 注释掉，这样可以实现秒开指定相机。
    # show_cameras([2, 6, 10, 14])

    # 【使用技巧 2】 默认保持这行开启，系统会自动帮你去探测、寻找你插在电脑上的所有可用摄像头。
    show_cameras()