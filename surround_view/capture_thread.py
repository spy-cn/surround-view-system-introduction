import cv2
from PyQt5.QtCore import qDebug  # Qt 调试日志输出函数，类似于 print 但更适合 Qt 框架

from .base_thread import BaseThread
from .structures import ImageFrame
from .utils import gstreamer_pipeline


class CaptureThread(BaseThread):
    """
    视频采集线程类。
    继承自 BaseThread，用于在后台独立线程中对单个摄像头进行视频帧的初始化、打开、同步采集与缓存。
    """

    def __init__(self,
                 device_id,
                 flip_method=2,
                 drop_if_full=True,
                 api_preference=cv2.CAP_GSTREAMER,
                 resolution=None,
                 use_gst=True,
                 parent=None):
        """
        初始化采集线程参数。

        :param device_id: 摄像头的设备号/索引号（例如 0, 1, 2, 3）。
        :param flip_method: 画面翻转方式。0 表示不翻转，2 表示旋转 180 度（常用于摄像头倒装的情况）。
        :param drop_if_full: 如果缓冲区满了，是否丢弃新帧（用于保证实时性，防止画面滞后）。
        :param api_preference: OpenCV 读取视频的后端组件，默认 cv2.CAP_GSTREAMER 用于 CSI 硬件加速。
        :param resolution: 摄像头分辨率，格式为 (宽, 高)。
        :param use_gst: 是否使用 GStreamer 管道打开相机。
        """
        super(CaptureThread, self).__init__(parent)
        self.device_id = device_id
        self.flip_method = flip_method
        self.use_gst = use_gst
        self.drop_if_full = drop_if_full
        self.api_preference = api_preference
        self.resolution = resolution

        # 初始化 OpenCV 的视频捕获对象
        self.cap = cv2.VideoCapture()

        # 多路缓冲区管理器实例（MultiBufferManager）。
        # 该变量会在外部被赋值，用于协调和同步当前线程与其他相机线程的步调。
        self.buffer_manager = None

    def run(self):
        """
        线程主循环体。当在外部调用 .start() 后，此函数将在独立的后台线程中无限循环运行。
        """
        if self.buffer_manager is None:
            raise ValueError("This thread has not been binded to any buffer manager yet")

        while True:
            # 1. 线程安全检测：检查外部是否发出了停止信号
            self.stop_mutex.lock()
            if self.stopped:
                self.stopped = False
                self.stop_mutex.unlock()
                break  # 跳出死循环，结束线程
            self.stop_mutex.unlock()

            # 2. 测速计时：计算距离上一帧采集过去了多少毫秒（Delta Time）
            self.processing_time = self.clock.elapsed()
            # 重新启动时钟，为计算下一帧的耗时做准备
            self.clock.start()

            # 3. 核心多路同步：调用屏障机制（Barrier）。
            # 只有当所有绑定的相机线程都执行到这一句时，大家才会被同时唤醒，继续向下采集，确保多路画面时间对齐。
            self.buffer_manager.sync(self.device_id)

            # 4. 视频帧抓取：
            # cap.grab() 仅将视频流数据缓存到硬件/驱动，不进行耗时的解码。
            # 这在多相机同步中非常高效，能最大程度减少多镜头间的时间差。
            if not self.cap.grab():
                continue  # 如果抓取失败，跳过本轮循环，等待下一帧

            # 5. 视频帧解码获取：
            # 只有抓取成功后，才调用 retrieve() 进行实际的图像解码，获取真正在内存中的 numpy 图像。
            _, frame = self.cap.retrieve()

            # 6. 数据封装与分发：
            # 创建带有当天毫秒级时间戳的 ImageFrame 对象
            img_frame = ImageFrame(self.clock.msecsSinceStartOfDay(), frame)
            # 获取该相机专属的子缓冲区，并将采集到的图像帧压入队列
            self.buffer_manager.get_device(self.device_id).add(img_frame, self.drop_if_full)

            # 7. 更新性能统计数据（FPS），并通过 PyQt 信号将最新状态发送给主界面 GUI
            self.update_fps(self.processing_time)
            self.stat_data.frames_processed_count += 1
            self.update_statistics_gui.emit(self.stat_data)

        # 当退出死循环后，打印 Qt 调试信息，表明线程已安全终止
        qDebug("Stopping capture thread...")

    def connect_camera(self):
        """
        连接并打开摄像头，同时配置其分辨率和格式。
        """
        # 1. 根据配置选择打开相机的方式
        if self.use_gst:
            # 使用前面代码编写的 GStreamer 管道字符串打开摄像头（通常用于嵌入式板卡加速）
            options = gstreamer_pipeline(cam_id=self.device_id, flip_method=self.flip_method)
            self.cap.open(options, self.api_preference)
        else:
            # 使用标准的设备索引号直接打开相机（通常用于普通 USB 摄像头）
            self.cap.open(self.device_id)

        # 2. 检查摄像头是否成功打开
        if not self.cap.isOpened():
            qDebug("Cannot open camera {}".format(self.device_id))
            return False
        else:
            # 3. 尝试配置相机的编码格式和分辨率
            if self.resolution is not None:
                width, height = self.resolution
                # 强制指定相机的像素格式为 MJPG（能大大提升许多高分辨率 USB 相机的帧率）
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

                # 有些相机如果不支持该分辨率，配置后可能会发生异常关闭，这里做一次复检
                if not self.cap.isOpened():
                    qDebug("Resolution not supported by camera device: {}".format(self.resolution))
                    return False
            else:
                # 如果没有预设分辨率，则采用相机默认的属性，并反向更新 self.resolution 变量
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                self.resolution = (width, height)

        return True

    def disconnect_camera(self):
        """
        关闭并断开摄像头释放硬件资源。
        """
        if self.cap.isOpened():
            self.cap.release()  # 释放 OpenCV 相机资源
            return True
        else:
            return False

    def is_camera_connected(self):
        """
        查询当前摄像头是否处于连接/打开状态。
        """
        return self.cap.isOpened()