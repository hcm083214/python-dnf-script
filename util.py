import cv2 as cv
import os
import numpy as np


def nothing(x):
    pass


def merge_images_with_white_gap(images, gap=20, scaling=1, is_gray=True):
    """
    合并多张图像为水平排列的单张图像，图像间有白色间隔，支持缩放和灰度转换

    参数:
        images (list): 包含多张OpenCV格式图像的列表
        gap (int): 图像间的白色间隔宽度（像素），默认为20
        scaling (float): 最终图像的缩放比例，默认为1（不缩放）
        is_gray (bool): 是否转换为灰度图像，默认为False

    返回:
        np.ndarray: 合并后的图像，失败时返回None
    """
    # 1. 输入校验
    if not images:
        print("Error: No images to merge.")
        return None
    if gap < 0:
        gap = 0
    if scaling <= 0:
        scaling = 1

    # 2. 灰度转换处理
    if is_gray:
        # 统一转为单通道灰度图
        processed_images = [
            cv.cvtColor(img, cv.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
            for img in images
        ]
        channel = 1  # 单通道
    else:
        # 统一转为三通道彩色图
        processed_images = []
        for img in images:
            if len(img.shape) == 2:  # 单通道转三通道
                processed_images.append(cv.cvtColor(img, cv.COLOR_GRAY2BGR))
            elif len(img.shape) == 3 and img.shape[2] == 4:  # 带透明通道
                processed_images.append(cv.cvtColor(img, cv.COLOR_BGRA2BGR))
            else:
                processed_images.append(img)
        channel = 3  # 三通道

    # 3. 计算合并尺寸
    max_height = max(img.shape[0] for img in processed_images)
    total_width = sum(img.shape[1] for img in processed_images) + gap * (
        len(processed_images) - 1
    )

    # 4. 创建白色背景画布
    if channel == 1:
        merged_image = np.full(
            (max_height, total_width), 255, dtype=np.uint8
        )  # 单通道白底
    else:
        merged_image = np.full(
            (max_height, total_width, channel), 255, dtype=np.uint8
        )  # 三通道白底[7](@ref)

    # 5. 图像拼接
    current_x = 0
    for img in processed_images:
        h, w = img.shape[:2] if channel == 1 else img.shape[:2]

        # 垂直居中放置
        y_offset = (max_height - h) // 2
        merged_image[y_offset : y_offset + h, current_x : current_x + w] = img

        current_x += w + gap  # 移动位置并添加间隔[4](@ref)

    # 6. 缩放处理
    if scaling != 1:
        new_width = int(total_width * scaling)
        new_height = int(max_height * scaling)
        merged_image = cv.resize(
            merged_image,
            (new_width, new_height),
            interpolation=cv.INTER_AREA if scaling < 1 else cv.INTER_CUBIC,
        )

    return merged_image


def read_image(image_path):
    if not os.path.exists(image_path):
        print(f"Error: Image file {image_path} does not exist.")
        return
    image = cv.imread(image_path)
    if image is None:
        print(f"Error: Image file {image_path} does not exist.")
        return None
    return image


def cv_show_await(name, img):
    cv.imshow(name, img)
    cv.waitKey(0)
    cv.destroyAllWindows()


def cv_show(winname, img):
    try:
        # 尝试获取窗口属性，判断是否已经创建
        if not hasattr(cv_show, "windows"):
            cv_show.windows = set()
        if winname not in cv_show.windows:
            cv.namedWindow(winname, cv.WINDOW_AUTOSIZE)
            cv_show.windows.add(winname)
        cv.imshow(winname, img)
    except cv.error:
        # 如果窗口已关闭，则重新创建
        cv.namedWindow(winname, cv.WINDOW_AUTOSIZE)
        cv_show.windows.add(winname)
        cv.imshow(winname, img)
