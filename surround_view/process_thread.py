import cv2
from PyQt5.QtCore import qDebug, QMutex

from .base_thread import BaseThread


class CameraProcessingThread(BaseThread):
    """
    单路相机图像处理线程类。
    继承自 BaseThread，负责在后台独立线程中对单个摄像头的原始图像进行
    去畸变（Undistort）、鸟瞰图投影变换（Project）和方向翻转（Flip）等耗时的图像算法处理。
    """

    def __init__(self,
                 capture_buffer_manager,
                 device_id,
                 camera_model,
                 drop_if_full=True,
                 parent=None):
        """
        初始化单路图像处理线程。

        :param capture_buffer_manager: 上级采集缓存管理器实例（MultiBufferManager）。
        :param device_id: 当前需要处理的摄像头设备号/ID（例如 0, 1, 2, 3）。
        :param camera_model: 鱼眼相机标定模型实例（FisheyeCameraModel），内含该相机的内参、外参及标定矩阵。
        :param drop_if_full: 如果下级缓冲区满了，是否直接丢弃当前帧以保证实时性。
        """
        super(CameraProcessingThread, self).__init__(parent)
        self.capture_buffer_manager = capture_buffer_manager  # 采集队列管理器（从中拿原图）
        self.device_id = device_id  # 设备ID
        self.camera_model = camera_model  # 当前相机的数学模型
        self.drop_if_full = drop_if_full  # 是否丢帧标志

        # 下级投影图像同步缓存管理器实例（ProjectedImageBuffer）。
        # 该变量会在外部被绑定赋值，用于将当前线程处理好的单路鸟瞰图与其他相机进行时间对齐。
        self.proc_buffer_manager = None

    def run(self):
        """
        线程主循环体。当在外部调用 .start() 后，此函数将在独立的后台线程中无限循环运行。
        """
        if self.proc_buffer_manager is None:
            raise ValueError("This thread has not been binded to any processing thread yet")

        while True:
            # 1. 线程安全检测：检查外部是否发出了停止信号（如用户关闭程序）
            self.stop_mutex.lock()
            if self.stopped:
                self.stopped = False
                self.stop_mutex.unlock()
                break  # 跳出死循环，安全退出线程
            self.stop_mutex.unlock()

            # 2. 测速计时：计算距离上一帧处理完毕过去了多少毫秒（Delta Time）
            self.processing_time = self.clock.elapsed()
            self.clock.start()  # 重新启动时钟，为下一帧计数做准备

            # 3. 核心图像算法处理流水线（上锁保护）
            self.processing_mutex.lock()

            # 步骤 A：从上级对应的采集缓冲区中，阻塞式地获取一帧由 CaptureThread 存入的原始图像帧（ImageFrame）
            raw_frame = self.capture_buffer_manager.get_device(self.device_id).get()

            # 步骤 B：调用相机模型，对原始鱼眼画面进行“去畸变”矫正，将弯曲的线条变直
            und_frame = self.camera_model.undistort(raw_frame.image)

            # 步骤 C：根据标定好的单应性矩阵（Homography），对去畸变后的画面进行“透视变换投影”，
            # 把原本斜着向前看的视角，转换为从正上方垂直向下看的“局部鸟瞰俯视图”
            pro_frame = self.camera_model.project(und_frame)

            # 步骤 D：根据相机的安装朝向（例如后置或左置摄像头可能需要颠倒），对投影后的局部鸟瞰图进行翻转校正
            flip_frame = self.camera_model.flip(pro_frame)

            self.processing_mutex.unlock()

            # 4. 启下同步与分发：
            # 首先调用处理级同步锁，当前相机线程在此报到。只有当前、后、左、右四个相机的这一帧全部处理完毕，
            # 并且都执行到了 sync()，它们才会被集体唤醒，从而保证四路画面的时间戳在逻辑上是严格并行的。
            self.proc_buffer_manager.sync(self.device_id)

            # 被同步唤醒后，将自己这一路新鲜出炉的、已经转为鸟瞰图的 flip_frame 塞入下级的合并缓存区
            self.proc_buffer_manager.set_frame_for_device(self.device_id, flip_frame)

            # 5. 更新运行性能统计数据（FPS 等），并通过 PyQt 信号机制实时通知前端 GUI 界面刷新显示
            self.update_fps(self.processing_time)
            self.stat_data.frames_processed_count += 1
            self.update_statistics_gui.emit(self.stat_data)
