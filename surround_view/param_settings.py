import os
import cv2


# 定义环视系统所需的四个摄像头名称：前、后、左、右
camera_names = ["front", "back", "left", "right"]

# --------------------------------------------------------------------
# 核心几何参数配置
# --------------------------------------------------------------------

# (shift_w, shift_h): 鸟瞰图在标定布（地面标定图案）外围延伸的外扩宽度和高度。
# 值越大，全景图能看到的车辆四周的视野范围就越远，但远处地面拉伸会变大。
shift_w = 300
shift_h = 300

# (inn_shift_w, inn_shift_h): 标定图案内部边缘与汽车车身图标之间的留白/间隙。
# 用于微调汽车图标与地面画面的相对位置，防止车身图标压到地面的标定线。
inn_shift_w = 20
inn_shift_h = 50

# 最终生成的全景环视拼接大图的总像素宽度（total_w）和总像素高度（total_h）
# 基础区域大小为 1200x1600（含车辆与标定区），再加上外扩视野范围。
total_w = 600 + 2 * shift_w   # 600 + 2 * 300 = 1200 像素
total_h = 1000 + 2 * shift_h  # 1000 + 2 * 300 = 1600 像素

# 四个边界坐标：定义了全景大图正中央被“汽车自身图标”所占用的矩形区域。
# xl: 左边界坐标 (x_left)
# xr: 右边界坐标 (x_right)
# yt: 上边界坐标 (y_top)
# yb: 下边界坐标 (y_bottom)
xl = shift_w + 180 + inn_shift_w  # 300 + 180 + 20 = 500
xr = total_w - xl                 # 1200 - 500 = 700 (即车身宽度为 200 像素)
yt = shift_h + 200 + inn_shift_h  # 300 + 200 + 50 = 550
yb = total_h - yt                 # 1600 - 550 = 1050 (即车身长度为 500 像素)
# --------------------------------------------------------------------

# 各路摄像头投影变换（Warping）后的目标图像尺寸（Width, Height）。
# 前后摄像头画面只需要覆盖上半部分和下半部分（total_w 宽），
# 左右摄像头画面翻转后需要覆盖左右两侧（total_h 高）。
project_shapes = {
    "front": (total_w, yt), # 前：1200 x 550
    "back":  (total_w, yt), # 后：1200 x 550
    "left":  (total_h, xl), # 左：1600 x 500
    "right": (total_h, xl)  # 右：1600 x 500
}

# 标定基准关键点（Keypoints）的目标像素坐标。
# 当你运行标定脚本 `get_projection_map.py` 并在地面的标定布上点击 4 个点时，
# 算法会将你点击的 4 个点分别建立透视变换矩阵，强行映射到下面这些对应的像素坐标上。
# 【注意】：在标定界面点击标定布时，必须严格按照这里数组的顺序（比如：左上->右上->左下->右下）进行点击。
project_keypoints = {
    "front": [(shift_w + 120, shift_h),
              (shift_w + 480, shift_h),
              (shift_w + 120, shift_h + 160),
              (shift_w + 480, shift_h + 160)],

    "back":  [(shift_w + 120, shift_h),
              (shift_w + 480, shift_h),
              (shift_w + 120, shift_h + 160),
              (shift_w + 480, shift_h + 160)],

    "left":  [(shift_h + 280, shift_w),
              (shift_h + 840, shift_w),
              (shift_h + 280, shift_w + 160),
              (shift_h + 840, shift_w + 160)],

    "right": [(shift_h + 160, shift_w),
              (shift_h + 720, shift_w),
              (shift_h + 160, shift_w + 160),
              (shift_h + 720, shift_w + 160)]
}

# 加载和初始化车辆图标
# 1. 从当前工作目录下的 images 文件夹中读取名为 "car.png" 的汽车俯视图
car_image = cv2.imread(os.path.join(os.getcwd(), "images", "car.png"))

# 2. 将汽车图标的分辨率强制缩放到刚好完美填满大图正中央的黑洞（即宽度为 xr - xl，高度为 yb - yt）
car_image = cv2.resize(car_image, (xr - xl, yb - yt))
