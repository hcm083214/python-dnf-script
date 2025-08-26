import cv2 as cv
import numpy as np
from PIL import Image
import pytesseract
from util import cv_show, read_image, cv_show_await

from screenshot import get_dnf_screenshot

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def find_role_in_image_from_pil(cropped_img, role_names):
    """
    在裁剪后的图像中查找角色名称，并在原图上标记。

    参数:
    cropped_img: 裁剪后的PIL.Image对象。
    pil_img: 原始PIL.Image对象。
    role_names: 角色名称列表。
    """
    # # 超分辨率放大（2倍）
    cropped_img = cv.resize(
        np.array(cropped_img), None, fx=1, fy=1, interpolation=cv.INTER_CUBIC
    )

    # 2. 转换为HSV颜色空间（更易分离颜色）
    hsv = cv.cvtColor(cropped_img, cv.COLOR_BGR2HSV)

    # 3. 定义白色的HSV范围
    lower_white = np.array([0, 0, 200])  # 下限：H任意，S≤30，V≥200
    upper_white = np.array([180, 30, 255])  # 上限：H任意，S≤30，V=255

    # 4. 创建白色区域的二值掩膜（白色区域=255，其他=0）
    mask = cv.inRange(hsv, lower_white, upper_white)

    cv_show_await("mask", mask)
    # 使用OCR识别文本
    data = pytesseract.image_to_data(
        mask, lang="chi_sim", config="--psm 7 ", output_type=pytesseract.Output.DICT
    )

    # 检查每个角色名称是否在识别的文本中
    for role_name in role_names:
        for i in range(len(data["text"])):
            if role_name in data["text"][i]:
                print(f"Found role: {role_name}")
                # 获取文本位置
                (x, y, w, h) = (
                    data["left"][i],
                    data["top"][i],
                    data["width"][i],
                    data["height"][i],
                )
                # 在原图上绘制矩形框
                cv.rectangle(cropped_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                # 在矩形框上方标记角色名称
                cv.putText(
                    cropped_img,
                    role_name,
                    (x, y - 10),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2,
                )


# 示例用法
if __name__ == "__main__":
    # 角色名称列表（可根据实际情况补充）
    role_names = [
        "小魔女",
        "光明骑士",
        "狂战士",
        "阿修罗",
        "女枪手",
        "元素师",
        "圣骑士",
        "单线程",
    ]
    # 获取截图并裁剪
    pil_img = get_dnf_screenshot()  # 返回PIL.Image对象
    cropped_img = pil_img.crop()

    find_role_in_image_from_pil(cropped_img, role_names)  # 根据需要裁剪区域
