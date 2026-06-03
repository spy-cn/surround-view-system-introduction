from queue import Queue
import cv2
# QThread: Qt线程类, QTime: Qt时间类, QMutex: 互斥锁(防止多线程数据冲突), pyqtSignal: 信号(用于跨线程通信)
from PyQt5.QtCore import (QThread, QTime, QMutex, pyqtSignal, QMutexLocker)

from .structures import ThreadStatisticsData


class BaseThread(QThread):
    """
    所有具体功能线程（如：图像采集线程、图像处理线程、拼接线程等）的基类（父类）。
    主要用于统一收集、计算和管理各个子线程的运行状态和性能统计数据（如帧率 FPS）。
    """

    # 常量：用于计算平均 FPS 的样本队列长度。这里保留最近 32 帧的数据来计算平均值
    FPS_STAT_QUEUE_LENGTH = 32

    # PyQt 信号：用于将统计好的性能数据（ThreadStatisticsData 对象）发送给主界面 GUI 进行刷新
    update_statistics_gui = pyqtSignal(ThreadStatisticsData)

    def __init__(self, parent=None):
        """构造函数"""
        super(BaseThread, self).__init__(parent)
        self.init_commons()  # 调用初始化通用变量的函数

    def init_commons(self):
        """初始化该线程所需的公共公共变量和锁"""
        self.stopped = False  # 线程停止标志。True 表示通知线程退出
        self.stop_mutex = QMutex()  # 用于控制 stopped 标志位的互斥锁，确保线程安全停止

        self.clock = QTime()  # Qt 时钟对象，用来测量每帧图像处理消耗的时间（毫秒）
        self.fps = Queue()  # 队列：用来存放最近 32 帧计算出的即时 FPS 值
        self.fps_sum = 0  # 辅助变量：用于累加 FPS 队列中的值

        self.processing_time = 0  # 当前单帧图像的实际处理耗时（毫秒）
        self.processing_mutex = QMutex()  # 耗时统计的互斥锁

        self.stat_data = ThreadStatisticsData()  # 实例化你在上一步定义的统计数据类

    def stop(self):
        """
        外部调用的停止线程函数。
        使用 QMutexLocker 自动上锁和解锁，安全地将 stopped 设为 True。
        """
        with QMutexLocker(self.stop_mutex):
            self.stopped = True

    def update_fps(self, dt):
        """
        更新并计算线程的平均帧率（FPS）。

        :param dt: 距离上一帧过去的时间（毫秒数，Delta Time）
        """
        # 1. 如果时间间隔大于0，计算即时帧率并放入队列。
        # 例如：dt = 16.67ms，则 1000 / 16.67 = 60 帧/秒
        if dt > 0:
            self.fps.put(1000 / dt)

        # 2. 如果队列长度超过了设定的最大长度(32)，则弹出一个最旧的数据，保持队列只有32个样本
        if self.fps.qsize() > self.FPS_STAT_QUEUE_LENGTH:
            self.fps.get()

        # 3. 当队列正好赞满 32 个即时帧率样本时，开始计算平均值
        if self.fps.qsize() == self.FPS_STAT_QUEUE_LENGTH:
            # 清空队列并将这 32 次的即时帧率全部累加起来
            while not self.fps.empty():
                self.fps_sum += self.fps.get()

            # 计算平均帧率，并保留两位小数，赋值给统计结构体
            self.stat_data.average_fps = round(self.fps_sum / self.FPS_STAT_QUEUE_LENGTH, 2)

            # 将累加器清零，为下一次计算做准备
            self.fps_sum = 0

            # 注意：实际使用时，通常在这里会加上一句：
            # self.update_statistics_gui.emit(self.stat_data)
            # 作用是把算好的数据通过信号发射给前端 GUI 界面。