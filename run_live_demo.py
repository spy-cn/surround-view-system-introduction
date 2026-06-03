import os
import cv2
# 导入环视系统各级核心的多线程组件
from surround_view import CaptureThread, CameraProcessingThread
from surround_view import FisheyeCameraModel, BirdView
from surround_view import MultiBufferManager, ProjectedImageBuffer
import surround_view.param_settings as settings

# 1. 全局资源与硬件参数配置
yamls_dir = os.path.join(os.getcwd(), "yaml")  # 标定参数文件夹路径

# 【关键配置】四个摄像头在当前系统中的真实物理硬件设备号/索引号
# 对应顺序：[前, 后, 左, 右]。这里分别连接的是系统的第 4, 3, 5, 6 号摄像头
camera_ids = [4, 3, 5, 6]

# 四个摄像头画面硬件层面的翻转方式（0:不翻转, 2:旋转180度倒转）
# 后置(3)和右置(6)相机由于是倒着安装的，所以这里设为 2 进行初始正向化
flip_methods = [0, 2, 0, 2]

names = settings.camera_names  # ["front", "back", "left", "right"]

# 自动生成 4 个相机的 YAML 配置文件路径列表
cameras_files = [os.path.join(yamls_dir, name + ".yaml") for name in names]

# 批量实例化 4 个相机的鱼眼数学模型（内部自动加载好了去畸变内参和透视投影矩阵）
camera_models = [FisheyeCameraModel(camera_file, name) for camera_file, name in zip(cameras_files, names)]


def main():
    # --------------------------------------------------------------------
    # 第一级流水线：初始化并启动【4路视频采集线程 (CaptureThread)】
    # --------------------------------------------------------------------
    capture_tds = [CaptureThread(camera_id, flip_method)
                   for camera_id, flip_method in zip(camera_ids, flip_methods)]

    # 实例化第一级多路缓存管理器（负责协调4个相机硬件捕获帧的时间对齐，防止画面时间差）
    capture_buffer_manager = MultiBufferManager()

    for td in capture_tds:
        # 将采集线程绑定到管理器中，为其开辟大小为 8 帧的独立安全队列
        capture_buffer_manager.bind_thread(td, buffer_size=8)
        # 尝试打开并连接摄像头硬件设备
        if (td.connect_camera()):
            td.start()  # 连接成功后，启动后台独立线程开始疯狂抓取原始鱼眼视频流

    # --------------------------------------------------------------------
    # 第二级流水线：初始化并启动【4路单图算法处理线程 (CameraProcessingThread)】
    # --------------------------------------------------------------------
    # 实例化第二级缓存管理器（专门用来同步和存放 4 路处理完、拉平后的局部鸟瞰图）
    proc_buffer_manager = ProjectedImageBuffer()

    # 批量创建处理线程，它们会反向去 capture_buffer_manager 里源源不断地取原图
    process_tds = [CameraProcessingThread(capture_buffer_manager,
                                          camera_id,
                                          camera_model)
                   for camera_id, camera_model in zip(camera_ids, camera_models)]

    for td in process_tds:
        # 将处理线程绑定到第二级管理器中，并开启后台独立线程
        proc_buffer_manager.bind_thread(td)
        td.start()  # 启动后台独立线程，疯狂执行：去畸变 -> 投影拉伸 -> 局部旋转

    # --------------------------------------------------------------------
    # 第三级流水线：初始化并启动【全景大图拼接引擎线程 (BirdView)】
    # --------------------------------------------------------------------
    # 实例化拼接线程，将第二级投影图同步缓冲区传给它作为数据源
    birdview = BirdView(proc_buffer_manager)

    # 预先免计算直接秒加载之前已经静态生成好的重叠区融合权重和盲区掩码图片，大幅提升运行时 FPS
    birdview.load_weights_and_masks("./weights.png", "./masks.png")

    # 启动全景拼接后台线程，疯狂执行：明暗亮度平衡 -> 九宫格缝合 -> 全局白平衡 -> 中央车标覆盖
    birdview.start()

    # --------------------------------------------------------------------
    # 第四级终端：主线程实时视频渲染窗口与性能指标（FPS）监控
    # --------------------------------------------------------------------
    while True:
        # 阻塞式地从 BirdView 队列中获取最新合成好的一帧高清晰度 360° 全景大图
        # 并将其等比例缩放为 300x400 的小分辨率用于流畅预览显示
        img = cv2.resize(birdview.get(), (300, 400))

        # 弹出 OpenCV 视频渲染窗口
        cv2.imshow("birdview", img)

        # 监听键盘，每帧等待 1 毫秒
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):  # 如果用户在窗口上按下了 'q' 键，退出主循环，准备关闭程序
            break

        # --------------------------------------------------------------------
        # 实时性能监控：终端打印各级多线程流水线的实时平均帧率（FPS）
        # --------------------------------------------------------------------
        # 打印第一级：4 个相机的原始硬件捕获帧率
        for td in capture_tds:
            print("camera {} fps: {}\n".format(td.device_id, td.stat_data.average_fps), end="\r")

        # 打印第二级：4 个算法线程对图像执行去畸变和投影的单路处理帧率
        for td in process_tds:
            print("process {} fps: {}\n".format(td.device_id, td.stat_data.average_fps), end="\r")

        # 打印第三级：系统最终输出的鸟瞰全景视频流大图的综合合成帧率
        print("birdview fps: {}".format(birdview.stat_data.average_fps))

    # --------------------------------------------------------------------
    # 系统的安全退出与资源回收机制（析构善后）
    # --------------------------------------------------------------------
    print("\nShutting down system safely...")

    # 1. 优先通知并停止第二级图像处理线程
    for td in process_tds:
        td.stop()

    # 2. 通知并停止第一级图像采集线程，并安全断开与摄像头底层硬件驱动的连接
    for td in capture_tds:
        td.stop()
        td.disconnect_camera()

    print("System terminated successfully.")


if __name__ == "__main__":
    main()