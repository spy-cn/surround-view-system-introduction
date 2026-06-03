import os
import numpy as np
import cv2
from PIL import Image
# QMutex: 互斥锁, QWaitCondition: 条件变量(用于多线程间的同步唤醒), QMutexLocker: 智能锁
from PyQt5.QtCore import QMutex, QWaitCondition, QMutexLocker
from .base_thread import BaseThread
from .imagebuffer import Buffer
from . import param_settings as settings
from .param_settings import xl, xr, yt, yb  # 导入用于图像切割的边界线坐标（左、右、上、下边界）
from . import utils


class ProjectedImageBuffer(object):
    """
    投影图像同步缓存类
    用于同步来自不同摄像头（前、后、左、右）的处理线程。
    确保所有摄像头的当前帧都到达后，才将这一组图像打包送入下一步拼接。
    """

    def __init__(self, drop_if_full=True, buffer_size=8):
        self.drop_if_full = drop_if_full  # 如果缓冲区满了，是否丢弃新帧（保证实时性）
        self.buffer = Buffer(buffer_size)  # 最终存放同步好的四路图像的缓冲区
        self.sync_devices = set()  # 存储需要同步的设备ID集合（例如 {0, 1, 2, 3}）
        self.wc = QWaitCondition()  # Qt 条件变量，用于让未到齐的线程等待
        self.mutex = QMutex()  # 互斥锁，保护同步状态数据
        self.arrived = 0  # 当前已到达的摄像头线程数量
        self.current_frames = dict()  # 存放当前时刻各摄像头传过来的图像

    def bind_thread(self, thread):
        """将摄像头线程绑定到该同步缓存器上"""
        with QMutexLocker(self.mutex):
            self.sync_devices.add(thread.device_id)

        # 根据摄像头型号获取预设的投影后图像大小，并初始化一个空的黑图
        name = thread.camera_model.camera_name
        shape = settings.project_shapes[name]
        self.current_frames[thread.device_id] = np.zeros(shape[::-1] + (3,), np.uint8)
        # 反向建立引用，让摄像头线程知道把数据送往哪里
        thread.proc_buffer_manager = self

    def get(self):
        """从缓冲区获取一组同步好的四路图像数据"""
        return self.buffer.get()

    def set_frame_for_device(self, device_id, frame):
        """某个摄像头线程采集并处理完一帧后，将图像更新到当前缓存中"""
        if device_id not in self.sync_devices:
            raise ValueError("Device not held by the buffer: {}".format(device_id))
        self.current_frames[device_id] = frame

    def sync(self, device_id):
        """
        核心同步函数（类似多线程栅栏/Barrier机制）。
        每个摄像头线程处理完后都会调用此函数。
        """
        self.mutex.lock()
        if device_id in self.sync_devices:
            self.arrived += 1  # 到达的线程数加 1

            # 如果我是最后一个到达的线程（四路全部到齐）
            if self.arrived == len(self.sync_devices):
                # 将当前这一组完整的四路画面放入最终缓冲区
                self.buffer.add(self.current_frames, self.drop_if_full)
                # 唤醒其他所有正在等待的摄像头线程，大家可以一起开始处理下一帧了
                self.wc.wakeAll()
            else:
                # 还有其他线程没到齐，当前线程释放锁并进入等待状态，直到被最后一个到的线程唤醒
                self.wc.wait(self.mutex)

            self.arrived -= 1  # 线程被唤醒并离开，将计数器恢复
        self.mutex.unlock()

    def wake_all(self):
        """强行唤醒所有等待中的线程（通常在程序关闭时调用）"""
        with QMutexLocker(self.mutex):
            self.wc.wakeAll()

    def __contains__(self, device_id):
        return device_id in self.sync_devices

    def __str__(self):
        return (self.__class__.__name__ + ":\n" + \
                "devices: {}\n".format(self.sync_devices))


# =====================================================================
# 图像切片辅助函数
# 这里的 xl, xr, yt, yb 将画面分割成 9 宫格。
# 前后左右四张图各自有“独立显示区”以及与相邻镜头重叠的“盲区/融合区”。
# =====================================================================

# 前方图像切片：FI(左重叠区), FII(右重叠区), FM(纯前方独立区)
def FI(front_image):   return front_image[:, :xl]


def FII(front_image):  return front_image[:, xr:]


def FM(front_image):   return front_image[:, xl:xr]


# 后方图像切片：BIII(左重叠区), BIV(右重叠区), BM(纯后方独立区)
def BIII(back_image):  return back_image[:, :xl]


def BIV(back_image):   return back_image[:, xr:]


def BM(back_image):    return back_image[:, xl:xr]


# 左边图像切片：LI(前重叠区), LIII(后重叠区), LM(纯左边独立区)
def LI(left_image):    return left_image[:yt, :]


def LIII(left_image):  return left_image[yb:, :]


def LM(left_image):    return left_image[yt:yb, :]


# 右边图像切片：RII(前重叠区), RIV(后重叠区), RM(纯右边独立区)
def RII(right_image):  return right_image[:yt, :]


def RIV(right_image):  return right_image[yb:, :]


def RM(right_image):   return right_image[yt:yb, :]


class BirdView(BaseThread):
    """
    全景鸟瞰图拼接线程类。
    继承自 BaseThread，负责将同步好的四路画面融合成最终的 360 度俯视图。
    """

    def __init__(self,
                 proc_buffer_manager=None,
                 drop_if_full=True,
                 buffer_size=8,
                 parent=None):
        super(BirdView, self).__init__(parent)
        self.proc_buffer_manager = proc_buffer_manager  # 绑定的同步缓冲区管理器
        self.drop_if_full = drop_if_full
        self.buffer = Buffer(buffer_size)  # 拼接好的全景图输出缓冲区
        # 初始化最终的全景图大矩阵（全黑）
        self.image = np.zeros((settings.total_h, settings.total_w, 3), np.uint8)
        self.weights = None  # 四个角落重叠区的融合权重矩阵矩阵列表
        self.masks = None  # 四个角落重叠区的二值掩码列表
        self.car_image = settings.car_image  # 车辆自身的图标（位于全景图正中央）
        self.frames = None  # 当前拿到的前、后、慢、右四路图像

    def get(self):
        """获取拼接完成的全景图"""
        return self.buffer.get()

    def update_frames(self, images):
        """更新输入的四路图像数据"""
        self.frames = images

    def load_weights_and_masks(self, weights_image, masks_image):
        """
        从预先保存的图片中加载融合权重（Feathering 矩阵）和掩码（Mask）。
        通常由离线标定阶段生成，避免运行时重复计算，提升性能。
        """
        # 加载权重图并归一化到 0.0 ~ 1.0。用 4 个通道（RGBA）分别存储 4 个角落的融合权重
        GMat = np.asarray(Image.open(weights_image).convert("RGBA"), dtype=np.float64) / 255.0
        # 将每个角落的单通道权重复制扩展成 3 通道(BGR)，方便后续与彩色图像直接相乘
        self.weights = [np.stack((GMat[:, :, k], GMat[:, :, k], GMat[:, :, k]), axis=2)
                        for k in range(4)]

        # 加载掩码图（指示重叠区域的精确范围）
        Mmat = np.asarray(Image.open(masks_image).convert("RGBA"), dtype=np.float64)
        Mmat = utils.convert_binary_to_bool(Mmat)  # 转换为 0 或 1 的矩阵
        self.masks = [Mmat[:, :, k] for k in range(4)]

    def merge(self, imA, imB, k):
        """使用特定的权重矩阵平滑混合两张重叠的图像（羽化渐变融合）"""
        G = self.weights[k]
        return (imA * G + imB * (1 - G)).astype(np.uint8)

    # =====================================================================
    # 使用 Python 属性属性（@property）定义全景大图各个切片区域的引用视图。
    # 这样对这些属性赋值（如 copyto）会自动修改大图 `self.image` 的对应局部。
    # =====================================================================
    @property
    def FL(self):
        return self.image[:yt, :xl]  # 左前角

    @property
    def F(self):
        return self.image[:yt, xl:xr]  # 正前方

    @property
    def FR(self):
        return self.image[:yt, xr:]  # 右前角

    @property
    def BL(self):
        return self.image[yb:, :xl]  # 左后角

    @property
    def B(self):
        return self.image[yb:, xl:xr]  # 正后方

    @property
    def BR(self):
        return self.image[yb:, xr:]  # 右后角

    @property
    def L(self):
        return self.image[yt:yb, :xl]  # 正左边

    @property
    def R(self):
        return self.image[yt:yb, xr:]  # 正右边

    @property
    def C(self):
        return self.image[yt:yb, xl:xr]  # 正中央（放车图像）

    def stitch_all_parts(self):
        """将前、后、左、右四张图的各部分切片，分别复制或融合到全景大图的对应位置上"""
        front, back, left, right = self.frames

        # 1. 复制无重叠的纯色独立区域
        np.copyto(self.F, FM(front))
        np.copyto(self.B, BM(back))
        np.copyto(self.L, LM(left))
        np.copyto(self.R, RM(right))

        # 2. 对四个角落的重叠区域进行多图平滑融合
        np.copyto(self.FL, self.merge(FI(front), LI(left), 0))  # 前左 = 前图左侧 + 左图前侧
        np.copyto(self.FR, self.merge(FII(front), RII(right), 1))  # 前右 = 前图右侧 + 右图前侧
        np.copyto(self.BL, self.merge(BIII(back), LIII(left), 2))  # 后左 = 后图左侧 + 左图后侧
        np.copyto(self.BR, self.merge(BIV(back), RIV(right), 3))  # 后右 = 后图右侧 + 右图后侧

    def copy_car_image(self):
        """在全景图正中央贴上汽车的俯视精美图标"""
        np.copyto(self.C, self.car_image)

    def make_luminance_balance(self):
        """
        核心算法：多摄像头跨区域亮度色彩平衡。
        由于各镜头朝向不同，太阳光直射和阴影会导致四张图亮度差异巨大（拼接处明显一侧亮一侧暗）。
        该算法通过计算相邻摄像头在重叠区（Mask）内的平均亮度比值，建立闭环反馈，动态计算出各镜头的亮度调整系数。
        """

        def tune(x):
            """非线性增益微调函数，防止校正过度导致图像失真"""
            if x >= 1:
                return x * np.exp((1 - x) * 0.5)
            else:
                return x * np.exp((1 - x) * 0.8)

        front, back, left, right = self.frames
        m1, m2, m3, m4 = self.masks

        # 将四张输入图分别拆分为 B, G, R 三通道进行独立校正
        Fb, Fg, Fr = cv2.split(front)
        Bb, Bg, Br = cv2.split(back)
        Lb, Lg, Lr = cv2.split(left)
        Rb, Rg, Rr = cv2.split(right)

        # 1. 计算各个重叠交界处，两两镜头之间的原始亮度比例
        # a: 右图前侧 vs 前图右侧 (前右角)
        a1 = utils.mean_luminance_ratio(RII(Rb), FII(Fb), m2)
        a2 = utils.mean_luminance_ratio(RII(Rg), FII(Fg), m2)
        a3 = utils.mean_luminance_ratio(RII(Rr), FII(Fr), m2)

        # b: 后图右侧 vs 右图后侧 (后右角)
        b1 = utils.mean_luminance_ratio(BIV(Bb), RIV(Rb), m4)
        b2 = utils.mean_luminance_ratio(BIV(Bg), RIV(Rg), m4)
        b3 = utils.mean_luminance_ratio(BIV(Br), RIV(Rr), m4)

        # c: 左图后侧 vs 后图左侧 (后左角)
        c1 = utils.mean_luminance_ratio(LIII(Lb), BIII(Bb), m3)
        c2 = utils.mean_luminance_ratio(LIII(Lg), BIII(Bg), m3)
        c3 = utils.mean_luminance_ratio(LIII(Lr), BIII(Br), m3)

        # d: 前图左侧 vs 左图前侧 (前左角)
        d1 = utils.mean_luminance_ratio(FI(Fb), LI(Lb), m1)
        d2 = utils.mean_luminance_ratio(FI(Fg), LI(Lg), m1)
        d3 = utils.mean_luminance_ratio(FI(Fr), LI(Lr), m1)

        # 2. 环路全局误差均值（理论上四个比例相乘应等于 1.0）
        t1 = (a1 * b1 * c1 * d1) ** 0.25
        t2 = (a2 * b2 * c2 * d2) ** 0.25
        t3 = (a3 * b3 * c3 * d3) ** 0.25

        # 3. 为【前摄像头 (Front)】计算最平衡的校正系数，并应用微调和亮度调整
        x1 = tune(t1 / (d1 / a1) ** 0.5)
        x2 = tune(t2 / (d2 / a2) ** 0.5)
        x3 = tune(t3 / (d3 / a3) ** 0.5)
        Fb = utils.adjust_luminance(Fb, x1)
        Fg = utils.adjust_luminance(Fg, x2)
        Fr = utils.adjust_luminance(Fr, x3)

        # 4. 为【后摄像头 (Back)】计算并应用校正
        y1 = tune(t1 / (b1 / c1) ** 0.5)
        y2 = tune(t2 / (b2 / c2) ** 0.5)
        y3 = tune(t3 / (b3 / c3) ** 0.5)
        Bb = utils.adjust_luminance(Bb, y1)
        Bg = utils.adjust_luminance(Bg, y2)
        Br = utils.adjust_luminance(Br, y3)

        # 5. 为【左摄像头 (Left)】计算并应用校正
        z1 = tune(t1 / (c1 / d1) ** 0.5)
        z2 = tune(t2 / (c2 / d2) ** 0.5)
        z3 = tune(t3 / (c3 / d3) ** 0.5)
        Lb = utils.adjust_luminance(Lb, z1)
        Lg = utils.adjust_luminance(Lg, z2)
        Lr = utils.adjust_luminance(Lr, z3)

        # 6. 为【右摄像头 (Right)】计算并应用校正
        w1 = tune(t1 / (a1 / b1) ** 0.5)
        w2 = tune(t2 / (a2 / b2) ** 0.5)
        w3 = tune(t3 / (a3 / b3) ** 0.5)
        Rb = utils.adjust_luminance(Rb, w1)
        Rg = utils.adjust_luminance(Rg, w2)
        Rr = utils.adjust_luminance(Rr, w3)

        # 重新合并调整后的通道，更新帧数据
        self.frames = [cv2.merge((Fb, Fg, Fr)),
                       cv2.merge((Bb, Bg, Br)),
                       cv2.merge((Lb, Lg, Lr)),
                       cv2.merge((Rb, Rg, Rr))]
        return self

    def get_weights_and_masks(self, images):
        """（在线标定用）直接根据输入的四路图像，实时计算出四个角落重叠区的融合权重及掩码"""
        front, back, left, right = images
        G0, M0 = utils.get_weight_mask_matrix(FI(front), LI(left))
        G1, M1 = utils.get_weight_mask_matrix(FII(front), RII(right))
        G2, M2 = utils.get_weight_mask_matrix(BIII(back), LIII(left))
        G3, M3 = utils.get_weight_mask_matrix(BIV(back), RIV(right))

        self.weights = [np.stack((G, G, G), axis=2) for G in (G0, G1, G2, G3)]
        self.masks = [(M / 255.0).astype(int) for M in (M0, M1, M2, M3)]
        return np.stack((G0, G1, G2, G3), axis=2), np.stack((M0, M1, M2, M3), axis=2)

    def make_white_balance(self):
        """对最终生成的大图进行一次整体白平衡，让色彩表现更自然统一"""
        self.image = utils.make_white_balance(self.image)

    def run(self):
        """
        线程主循环（当在外部调用 .start() 时，此函数在后台独立线程运行）。
        """
        if self.proc_buffer_manager is None:
            raise ValueError("This thread requires a buffer of projected images to run")

        while True:
            # 线程安全退出检测
            self.stop_mutex.lock()
            if self.stopped:
                self.stopped = False
                self.stop_mutex.unlock()
                break
            self.stop_mutex.unlock()

            # 性能测速开始
            self.processing_time = self.clock.elapsed()
            self.clock.start()

            self.processing_mutex.lock()

            # ----------------- 核心流水线步骤 -----------------
            # 1. 从同步管理器获取前、后、左、右四路刚到齐的、最新时间戳一致的画面
            self.update_frames(self.proc_buffer_manager.get().values())
            # 2. 进行跨相机亮度均衡校正
            # 3. 将四张图按照对应的多边形权重融合、拼接成一张环视图
            self.make_luminance_balance().stitch_all_parts()
            # 4. 对整张环视图进行全局白平衡处理
            self.make_white_balance()
            # 5. 在全景图正中央覆盖上自己车辆的图标
            self.copy_car_image()

            # 将最终渲染好的无缝全景图放入输出缓冲区，供前端界面显示
            self.buffer.add(self.image.copy(), self.drop_if_full)
            self.processing_mutex.unlock()

            # 更新性能统计数据（FPS 等），并通过信号发送回 PyQt GUI 界面
            self.update_fps(self.processing_time)
            self.stat_data.frames_processed_count += 1
            self.update_statistics_gui.emit(self.stat_data)