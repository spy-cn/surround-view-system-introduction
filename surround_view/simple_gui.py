import cv2
import numpy as np


def display_image(window_title, image, wait=True):
    """
    辅助函数：快速在一个窗口中显示图像，并处理窗口关闭或退出事件。

    :param window_title: 窗口标题字符串
    :param image: 要显示的图像（NumPy 数组）
    :param wait: 若为 True，程序会阻塞在此处直到用户按任意键；若为 False，则只刷新画面并继续运行。
    :return: 用户按 'q' 或关闭窗口返回 False，正常结束返回 True。
    """
    # 先创建窗口，设置属性为自适应图像大小
    cv2.namedWindow(window_title, cv2.WINDOW_AUTOSIZE)
    cv2.imshow(window_title, image)

    # 获取窗口属性值，用于检测用户是否手动点击了窗口的 'X' 关闭按钮
    click = cv2.getWindowProperty(window_title, cv2.WND_PROP_AUTOSIZE)
    if click > -1:  # 如果窗口仍处于打开状态
        key = cv2.waitKey(0) if wait else cv2.waitKey(1)
        if key == ord("q"):  # 用户按下键盘上的 'q' 键
            cv2.destroyAllWindows()  # 关闭所有图像窗口
            return False

    return True


class PointSelector(object):
    """
    简易的图形化界面关键点选择器。

    【操作说明】:
    1. 调用 `loop()` 方法展示图像窗口。
    2. 用鼠标左键在图像上依次点击来选择关键点（界面会绘制红点和编号）。
    3. 发现点错了？按键盘上的 `d` 键可以删除（撤销）最后选择的一个点。
    4. 按 `q` 退出并放弃保存；按 `回车键 (Enter)` 确认并保存选择的所有点。
    """

    # UI 颜色常量配置（OpenCV 中颜色通道顺序为 BGR）
    POINT_COLOR = (0, 0, 255)  # 关键点及文字的颜色：红色
    FILL_COLOR = (0, 255, 255)  # 多边形区域的填充色：黄色

    def __init__(self, image, title="PointSelector"):
        """
        初始化选择器参数。

        :param image: 供用户点击的原图像。
        :param title: 窗口标题。
        """
        self.image = image
        self.title = title
        self.keypoints = []  # 用于按顺序存储用户点击的坐标点列表 [(x1, y1), (x2, y2), ...]

    def draw_image(self):
        """
        核心绘制渲染函数：在原图的拷贝上绘制选中的关键点、编号以及它们构成的多边形网格线/高亮区域。
        """
        # 特别注意：绝不能直接在原图 self.image 上画线，否则撤销点时就无法擦除了。
        # 解决方法：每次刷新都基于原图克隆一个全新的干净图层进行绘制。
        new_image = self.image.copy()

        # 1. 遍历当前已选择的所有点，绘制实心圆点和对应的序列号（0, 1, 2...）
        for i, pt in enumerate(self.keypoints):
            cv2.circle(new_image, pt, 6, self.POINT_COLOR, -1)  # 画半径为6像素的实心红点
            cv2.putText(new_image, str(i), (pt[0], pt[1] - 15),  # 在点上方15像素位置写文字
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.POINT_COLOR, 2)

        # 2. 如果刚好点击了两个点，在它们之间连接一条红线
        if len(self.keypoints) == 2:
            p1, p2 = self.keypoints
            cv2.line(new_image, p1, p2, self.POINT_COLOR, 2)

        # 3. 如果点击的点超过两个（3个或更多），自动计算它们包含的闭合凸多边形区域，并将其半透明高亮填充
        if len(self.keypoints) > 2:
            # 根据当前点列表计算其覆盖的布尔型掩码（Mask）
            mask = self.create_mask_from_pixels(self.keypoints, self.image.shape)
            # 将生成的掩码区域以半透明黄色叠加融合到当前图像上
            new_image = self.draw_mask_on_image(new_image, mask)

        # 在窗口中刷新展示最终渲染出的结果图
        cv2.imshow(self.title, new_image)

    def onclick(self, event, x, y, flags, param):
        """
        鼠标点击事件的回调函数（由 OpenCV 引擎自动触发）。
        """
        # 当监听到鼠标左键点击时
        if event == cv2.EVENT_LBUTTONDOWN:
            print("click ({}, {})".format(x, y))
            self.keypoints.append((x, y))  # 将当前点击的像素坐标 (x, y) 追加到列表中
            self.draw_image()  # 重新渲染绘制画面

    def loop(self):
        """
        选择器的事件主循环。开启此函数后，程序会保持运行并监听键盘输入。

        :return: 正常回车保存返回 True，按 q 或强行关闭窗口返回 False。
        """
        cv2.namedWindow(self.title)
        # 绑定鼠标事件：告诉 OpenCV 一旦这个窗口有鼠标动作，就去调用 self.onclick 函数
        cv2.setMouseCallback(self.title, self.onclick, param=())
        cv2.imshow(self.title, self.image)

        while True:
            # 实时检测窗口是否被用户手动点 'X' 强行关闭了，如果 click < 0 说明窗口已不存在
            click = cv2.getWindowProperty(self.title, cv2.WND_PROP_AUTOSIZE)
            if click < 0:
                return False

            # 等待 1 毫秒获取键盘输入
            key = cv2.waitKey(1) & 0xFF

            # 按下 'q' 键：直接退出并返回 False (放弃本次选择)
            if key == ord("q"):
                return False

            # 按下 'd' 键：执行撤销操作，删除最后点击的一个坐标点
            if key == ord("d"):
                if len(self.keypoints) > 0:
                    x, y = self.keypoints.pop()  # 从列表中弹出（移除）最后一个元素
                    print("Delete ({}, {})".format(x, y))
                    self.draw_image()  # 重新绘制清除该点后的画面

            # 按下 'Enter' 回车键 (ASCII 码为 13)：确认保存，退出界面并返回 True
            if key == 13:
                return True

    def create_mask_from_pixels(self, pixels, image_shape):
        """
        根据一组像素坐标点，计算它们包裹起来的“凸包多边形区域”，并生成一个二值布尔掩码。
        """
        # 整理数据格式为 OpenCV 要求的形状 (N, 2) 的 32 位整型矩阵
        pixels = np.int32(pixels).reshape(-1, 2)
        # 计算凸包（Convex Hull）：寻找包裹住这群点集的最外围多边形顶点
        hull = cv2.convexHull(pixels)

        # 创建一个与原图尺寸（高, 宽）相同、初始全为 0 的纯黑单通道画布
        mask = np.zeros(image_shape[:2], np.int8)
        # 用填充色值 `1` 来涂满凸包多边形内部区域
        cv2.fillConvexPoly(mask, hull, 1, lineType=8, shift=0)

        # 转换类型：将矩阵中的 0/1 变成布尔值 False/True
        mask = mask.astype(bool)
        return mask

    def draw_mask_on_image(self, image, mask):
        """
        在一个既有的图像上，将掩码（mask）指定的区域涂上特定颜色并进行半透明叠加。
        """
        # 创建一个与原图大小一致的全黑临时画布
        new_image = np.zeros_like(image)
        # 将整张画布泼上配置好的填充色（黄色 (0, 255, 255)）
        new_image[:, :] = self.FILL_COLOR

        # 将布尔型 mask 转回 8 位无符号整数 (0 或 1)
        mask = np.array(mask, dtype=np.uint8)
        # 按位与运算：只保留黄色画布中被 mask 覆盖的区域，其余地方依旧变回黑色
        new_mask = cv2.bitwise_and(new_image, new_image, mask=mask)

        # 图像线性权重融合（Alpha 混合）：
        # 计算公式：结果 = image * 1.0 + new_mask * 0.5 + 0.0
        # 效果即为：非 mask 区域（黑底）不受影响，mask 区域呈现出 50% 半透明的黄色高亮覆盖层。
        cv2.addWeighted(image, 1.0, new_mask, 0.5, 0.0, image)
        return image