from PyQt5.QtCore import QSemaphore, QMutex
from PyQt5.QtCore import QMutexLocker, QWaitCondition
from queue import Queue


class Buffer(object):
    """
    线程安全的单路图像帧缓冲区类。
    使用 PyQt 的信号量和互斥锁来实现高效的生产者-消费者（Producer-Consumer）模型。
    支持在缓冲区满时选择阻塞等待或直接丢弃新帧（用于保证视频的实时性）。
    """

    def __init__(self, buffer_size=5):
        """
        初始化缓冲区
        :param buffer_size: 缓冲区允许存储的最大图像帧数（最大容量）
        """
        self.buffer_size = buffer_size

        # 信号量：代表缓冲区中“空闲槽位”的数量（初始化为缓冲区最大容量）
        self.free_slots = QSemaphore(self.buffer_size)
        # 信号量：代表缓冲区中“已占槽位/可用数据”的数量（初始化为0）
        self.used_slots = QSemaphore(0)

        # 保护锁信号量：用于防止在清理缓存（clear）的同时，有其他线程在写入或读取
        self.clear_buffer_add = QSemaphore(1)
        self.clear_buffer_get = QSemaphore(1)

        # 互斥锁：用于保护底层的 Python 原生队列
        self.queue_mutex = QMutex()
        self.queue = Queue(self.buffer_size)

    def add(self, data, drop_if_full=False):
        """
        向缓冲区添加一帧数据（生产者调用）。

        :param data: 待添加的图像帧（ImageFrame对象）
        :param drop_if_full: 如果缓冲区满了，是否直接丢弃当前帧而不阻塞
        """
        # 检查是否允许执行添加操作（没有处于 clear 清理状态中）
        self.clear_buffer_add.acquire()

        if drop_if_full:
            # 实时策略：尝试获取一个空闲槽位。如果缓冲区满了（没槽位了），tryAcquire 会立即返回 False 并不阻塞。
            if self.free_slots.tryAcquire():
                self.queue_mutex.lock()  # 上锁，保护底层队列
                self.queue.put(data)  # 数据入队
                self.queue_mutex.unlock()  # 解锁
                self.used_slots.release()  # 已用槽位加 1，通知消费者可以来拿数据了
            # 如果缓冲区满了，代码会直接走到这里，相当于当前这一帧被“无情丢弃”了
        else:
            # 阻塞策略：如果满了就一直在这里死等，直到有消费者取走数据释放出空闲槽位
            self.free_slots.acquire()
            self.queue_mutex.lock()
            self.queue.put(data)
            self.queue_mutex.unlock()
            self.used_slots.release()

        self.clear_buffer_add.release()  # 释放添加操作的保护锁

    def get(self):
        """
        从缓冲区读取一帧数据（消费者调用）。如果当前缓冲区没数据，线程会在这里阻塞等待。
        """
        # 1. 获取读取操作锁并等待有效数据
        self.clear_buffer_get.acquire()
        self.used_slots.acquire()  # 等待已用槽位大于 0（有数据），否则在此阻塞

        # 2. 线程安全地从底层队列取出数据
        self.queue_mutex.lock()
        data = self.queue.get()
        self.queue_mutex.unlock()

        # 3. 释放对应的信号量和保护锁
        self.free_slots.release()  # 空闲槽位加 1，通知生产者可以继续生产了
        self.clear_buffer_get.release()

        return data  # 将数据返回给调用者（例如图像拼接线程）

    def clear(self):
        """
        清空当前缓冲区中的所有数据。
        这个过程极为严谨，需要锁定 add 和 get，重新初始化所有的信号量。
        """
        if self.queue.qsize() > 0:
            # 1. 尝试锁定添加操作，成功说明此时没有人在往里面写入数据
            if self.clear_buffer_add.tryAcquire():
                # 2. 尝试锁定读取操作，成功说明此时没有人在里面读取数据
                if self.clear_buffer_get.tryAcquire():

                    # 3. 重新校准和重置信号量计数
                    self.free_slots.release(self.queue.qsize())
                    self.free_slots.acquire(self.buffer_size)
                    self.used_slots.acquire(self.queue.qsize())

                    # 4. 彻底清空底层队列里的所有残余帧
                    for _ in range(self.queue.qsize()):
                        self.queue.get()

                    # 5. 恢复整个缓冲区到最初始的空状态（空闲槽位 = 最大容量）
                    self.free_slots.release(self.buffer_size)
                    self.clear_buffer_get.release()  # 允许 get 恢复运行
                else:
                    return False  # 锁定 get 失败，放弃清理
                self.clear_buffer_add.release()  # 允许 add 恢复运行
                return True
            else:
                return False  # 锁定 add 失败，放弃清理
        else:
            return False  # 队列本来就是空的

    def size(self):
        """返回当前缓冲区中已经存放的帧数"""
        return self.queue.qsize()

    def maxsize(self):
        """返回缓冲区的最大允许容量"""
        return self.buffer_size

    def isfull(self):
        """检查缓冲区是否已满"""
        return self.queue.qsize() == self.buffer_size

    def isempty(self):
        """检查缓冲区是否为空"""
        return self.queue.qsize() == 0


class MultiBufferManager(object):
    """
    多路缓冲区管理器类。
    专门负责管理和同步来自不同摄像头（前、后、左、右）的多个 Buffer。
    通过 Qt 的条件变量（QWaitCondition）实现典型的栅栏同步（Barrier）逻辑。
    """

    def __init__(self, do_sync=True):
        """
        :param do_sync: 是否启用摄像头间的强时钟同步。
        """
        self.sync_devices = set()  # 存储所有需要参与时间同步的设备ID（如 {0, 1, 2, 3}）
        self.do_sync = do_sync  # 全局同步使能开关
        self.wc = QWaitCondition()  # Qt 条件变量，用于多线程挂起和集体唤醒
        self.mutex = QMutex()  # 互斥锁，用来保护多线程竞争的 arrived 计数
        self.arrived = 0  # 计数器：记录当前时间片里，有多少个相机已经完成了帧采集
        self.buffer_maps = dict()  # 字典：存储设备ID与对应 Buffer 对象的映射关系 {device_id: Buffer}

    def bind_thread(self, thread, buffer_size, sync=True):
        """将摄像头线程绑定到当前管理器中，为其分配独立的数据通道"""
        self.create_buffer_for_device(thread.device_id, buffer_size, sync)
        thread.buffer_manager = self  # 让该摄像头线程反向持有管理器的引用

    def create_buffer_for_device(self, device_id, buffer_size, sync=True):
        """为指定的设备ID创建一个独立的 Buffer 缓冲区"""
        if sync:
            with QMutexLocker(self.mutex):
                self.sync_devices.add(device_id)  # 将其加入同步常驻名单

        self.buffer_maps[device_id] = Buffer(buffer_size)

    def get_device(self, device_id):
        """获取指定设备（相机）的专属 Buffer 缓冲区"""
        return self.buffer_maps[device_id]

    def remove_device(self, device_id):
        """从管理器中移除某个设备（例如相机断开连接时）"""
        self.buffer_maps.pop(device_id)
        with QMutexLocker(self.mutex):
            if device_id in self.sync_devices:
                self.sync_devices.remove(device_id)
                self.wc.wakeAll()  # 移除时强行唤醒一次，防止其他等待该镜头的线程死锁

    def sync(self, device_id):
        """
        核心同步栅栏函数。
        每个 CaptureThread 在采集图像前，必须调用此函数报到。
        """
        self.mutex.lock()
        if device_id in self.sync_devices:
            self.arrived += 1  # 报到相机数加 1

            # 如果启用了同步，并且我是最后一个赶到报到处的相机线程
            if self.do_sync and self.arrived == len(self.sync_devices):
                # 四路画面的采集节奏完全对齐了！唤醒之前所有在旁边苦苦等待的兄弟线程
                self.wc.wakeAll()
            else:
                # 还有其他相机的速度慢了没赶到，当前相机线程释放锁并进入睡眠状态，直到被最后那个相机唤醒
                self.wc.wait(self.mutex)

            self.arrived -= 1  # 离开报到处，计数器减 1
        self.mutex.unlock()

    def wake_all(self):
        """强行唤醒所有正在同步等待中的相机线程"""
        with QMutexLocker(self.mutex):
            self.wc.wakeAll()

    def set_sync(self, enable):
        """动态开启或关闭多相机的同步机制"""
        self.do_sync = enable

    def sync_enabled(self):
        return self.do_sync

    def sync_enabled_for_device(self, device_id):
        return device_id in self.sync_devices

    def __contains__(self, device_id):
        return device_id in self.buffer_maps

    def __str__(self):
        return (self.__class__.__name__ + ":\n" + \
                "sync: {}\n".format(self.do_sync) + \
                "devices: {}\n".format(tuple(self.buffer_maps.keys())) + \
                "sync enabled devices: {}".format(self.sync_devices))
