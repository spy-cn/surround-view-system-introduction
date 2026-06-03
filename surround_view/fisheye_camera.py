import os
import numpy as np
import cv2

# 从当前包中导入全局参数配置文件，获取 project_shapes（各路投影大图的尺寸规格）
from . import param_settings as settings


class FisheyeCameraModel(object):
    """
    鱼眼相机模型类：专门负责单路相机的参数加载、鱼眼去畸变、空间透视鸟瞰投影以及画面的朝向翻转对齐。
    """

    def __init__(self, camera_param_file, camera_name):
        """
        初始化相机模型并加载相关标定参数。

        :param camera_param_file: YAML 标定参数文件的绝对或相对路径
        :param camera_name: 相机方位名称，必须是 "front", "back", "left", "right" 之一
        """
        # 严格检查：如果传进来的 YAML 配置文件路径在硬盘里不存在，直接抛出错误
        if not os.path.isfile(camera_param_file):
            raise ValueError("Cannot find camera param file")

        # 严格检查：防止传入非法的相机名称
        if camera_name not in settings.camera_names:
            raise ValueError("Unknown camera name: {}".format(camera_name))

        self.camera_file = camera_param_file
        self.camera_name = camera_name

        # 默认画面缩放比（X轴, Y轴），1.0 代表不缩放
        self.scale_xy = (1.0, 1.0)
        # 默认画面像素平移量（X方向像素, Y方向像素），0 代表不位移
        self.shift_xy = (0, 0)

        # 预留去畸变映射表的占位符（由 remap 算子使用，包含 X 映射和 Y 映射）
        self.undistort_maps = None
        # 预留透视变换矩阵的占位符（3x3 单应性矩阵）
        self.project_matrix = None

        # 从全局配置中读取当前相机投影后应该输出的画布尺寸 (宽, 高)
        self.project_shape = settings.project_shapes[self.camera_name]

        # 触发参数加载：将 YAML 文件里的数据灌入当前实例中
        self.load_camera_params()

    def load_camera_params(self):
        """
        利用 OpenCV 的 FileStorage 引擎读取并反序列化 YAML 参数文件。
        """
        fs = cv2.FileStorage(self.camera_file, cv2.FILE_STORAGE_READ)

        # 读取 3x3 相机内参矩阵 (K) 和 4x1 鱼眼畸变系数 (D)
        self.camera_matrix = fs.getNode("camera_matrix").mat()
        self.dist_coeffs = fs.getNode("dist_coeffs").mat()

        # 读取分辨率并将矩阵展平为一维数组 [宽, 高]
        self.resolution = fs.getNode("resolution").mat().flatten()

        # 以下参数带有容错读取机制（如果是纯新相机，YAML 里还没有外参或微调值，读出来会是 None）
        # 读取手动缩放系数
        scale_xy = fs.getNode("scale_xy").mat()
        if scale_xy is not None:
            self.scale_xy = scale_xy.flatten()

        # 读取手动平移像素值
        shift_xy = fs.getNode("shift_xy").mat()
        if shift_xy is not None:
            self.shift_xy = shift_xy.flatten()

        # 读取 3x3 投影单应性矩阵
        project_matrix = fs.getNode("project_matrix").mat()
        if project_matrix is not None:
            self.project_matrix = project_matrix

        # 必须安全释放文件流指针，否则会导致文件被锁死
        fs.release()

        # 参数更新后，立刻去预先计算并刷新“去畸变查表映射网格（Maps）”
        self.update_undistort_maps()

    def update_undistort_maps(self):
        """
        核心数学转换：利用相机内参和畸变系数，预先生成一张像素级别的去畸变查找表（Map），实现运行时的查表加速。
        """
        # 深拷贝一份原始内参矩阵，用于融入人工手动设置的平移和缩放偏置
        new_matrix = self.camera_matrix.copy()

        # 融入缩放偏置：直接调整内参中的焦距 fx 和 fy
        new_matrix[0, 0] *= self.scale_xy[0]
        new_matrix[1, 1] *= self.scale_xy[1]

        # 融入平移偏置：直接调整内参中的光心坐标 cx 和 cy
        new_matrix[0, 2] += self.shift_xy[0]
        new_matrix[1, 2] += self.shift_xy[1]

        width, height = self.resolution

        # 【全景系统运行流畅的核心】：调用 OpenCV 鱼眼模型专用函数。
        # 传入老内参、畸变系数、新微调内参。它会把“原始弯曲图像”和“理想拉直图像”之间每一个像素点的
        # 坐标映射关系提前全部算好，生成前向查找表存入 `self.undistort_maps`。
        # CV_16SC2 格式代表生成高精度的固定点定点数映射表，运算速度远超浮点数映射。
        self.undistort_maps = cv2.fisheye.initUndistortRectifyMap(
            self.camera_matrix,
            self.dist_coeffs,
            np.eye(3),  # 旋转矩阵旋转，传入单位阵代表不执行相机三维空间旋转
            new_matrix,
            (width, height),
            cv2.CV_16SC2
        )
        return self

    def set_scale_and_shift(self, scale_xy=(1.0, 1.0), shift_xy=(0, 0)):
        """
        外部调参接口：在获取投影矩阵前，允许调参人员手动传入缩放和平移量来微调去畸变画面。
        """
        self.scale_xy = scale_xy
        self.shift_xy = shift_xy
        # 只要参数动了，必须重新计算去畸变的查找表 Maps
        self.update_undistort_maps()
        return self

    def undistort(self, image):
        """
        算法第一步：去畸变。
        利用预先算好的查找表 `self.undistort_maps` 对输入的原始鱼眼图片执行“重映射（Remap）”。
        这个过程没有任何复杂的非线性拟合迭代，只是纯粹的“查表搬移像素”，速度极快。
        """
        result = cv2.remap(image, *self.undistort_maps, interpolation=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT)
        return result

    def project(self, image):
        """
        算法第二步：空间透视转换（拉平视角）。
        将去畸变后的平整图，乘以 3x3 的 `project_matrix` 投影矩阵，输出标准的局部俯视图。
        """
        result = cv2.warpPerspective(image, self.project_matrix, self.project_shape)
        return result

    def flip(self, image):
        """
        算法第三步：世界坐标系朝向统一对齐（核心几何对齐逻辑）。
        因为四个摄像头安装在汽车的不同方位（后面相机拍出来的地是倒着的，左边相机拍出来的地是打横的）。
        为了让最后的大全景大图能够无缝无脑拼接，必须把所有局部俯视图全部旋转对齐为“车头朝上”的上帝视角。
        """
        if self.camera_name == "front":
            # 前摄像头本身就是车头朝上，直接克隆返回
            return image.copy()

        elif self.camera_name == "back":
            # 后摄像头拍到的地完全是倒着的。执行 `[::-1, ::-1, :]` 相当于像素级上下翻转+左右翻转（即旋转 180 度）
            return image.copy()[::-1, ::-1, :]

        elif self.camera_name == "left":
            # 左摄像头横向看左侧地面。先利用 `cv2.transpose` 做对角线矩阵转置，再通过 `[::-1]` 翻转行，
            # 相当于执行了【逆时针旋转 90 度】，将其扭回车头朝上的朝向。
            return cv2.transpose(image)[::-1]

        else:
            # 右摄像头。先转置，再利用 `np.flip(..., 1)` 对其进行列反转（左右翻转），
            # 相当于执行了【顺时针旋转 90 度】，将其扭回车头朝上的朝向。
            return np.flip(cv2.transpose(image), 1)

    def save_data(self):
        """
        外参标定完毕后的持久化存储接口。
        将当前类里面的最新内参、最新算出的 project_matrix 等所有参数一体化打包，重新覆盖写入 YAML 文件中。
        """
        fs = cv2.FileStorage(self.camera_file, cv2.FILE_STORAGE_WRITE)
        fs.write("camera_matrix", self.camera_matrix)
        fs.write("dist_coeffs", self.dist_coeffs)
        fs.write("resolution", self.resolution)
        fs.write("project_matrix", self.project_matrix)
        fs.write("scale_xy", np.float32(self.scale_xy))
        fs.write("shift_xy", np.float32(self.shift_xy))
        fs.release()