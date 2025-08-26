import numpy as np
import cv2
import pytesseract
from util import merge_images_with_white_gap,cv_show_await

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def cv_show(name, img):
    cv2.imshow(name, img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def test():
    # 设置随机数种子，确保结果可重现
    np.random.seed(42)

    # 生成 20 个符合正态分布的数据点
    # 均值为 0，标准差为 1（标准正态分布）
    # 修复：添加参数校验，确保生成的随机数符合预期分布
    data = np.random.normal(loc=40, scale=9.91, size=40)

    # 验证并调整数据（如果需要）
    # 这一步可选，通常情况下不需要，但可以作为教学示例展示
    mean = np.mean(data)
    std = np.std(data)

    img = cv2.imread("./1.png")
    print("原始数据：", img)
    # cv_show("img", img)

    # 打印生成的数据，保留两位小数
    print("生成的符合正态分布的数据：")
    print([round(num, 2) for num in data])

    # 验证统计特性
    print("\n验证统计特性：")
    print(f"均值: {round(np.mean(data), 2)}")  # 接近 0
    print(f"标准差: {round(np.std(data), 2)}")  # 接近 1


def test_inRange():
    # 读取图像
    img = cv2.imread("./image/img.png")
    if img is None:
        print("Error: Image not found.")
        return

    # 转换为 HSV 色彩空间
    hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # 定义红色的 HSV 范围
    lower_red = np.array([0, 100, 100])
    upper_red = np.array([10, 255, 255])

    # 创建掩码
    mask1 = cv2.inRange(hsv_img, lower_red, upper_red)

    # 定义蓝色的 HSV 范围
    lower_blue = np.array([110, 50, 50])
    upper_blue = np.array([130, 255, 255])
    # 创建掩码
    mask2 = cv2.inRange(hsv_img, lower_blue, upper_blue)

    # 定义绿色的 HSV 范围
    lower_green = np.array([50, 100, 100])
    upper_green = np.array([70, 255, 255])
    # 创建掩码
    mask3 = cv2.inRange(hsv_img, lower_green, upper_green)

    mask = merge_images_with_white_gap([mask1, mask2, mask3], gap=20, scaling=0.4)
    # 显示结果
    cv_show("Mask", mask)


def test_shape():
    img = cv2.imread("./image/1.png")
    img1 = np.array(
        [
            [1, 1, 1, 1, 1, 0],
            [1, 1, 1, 0, 1, 1],
            [1, 1, 1, 1, 1, 1],
            [1, 0, 0, 1, 1, 1],
            [1, 1, 0, 1, 1, 1],
            [0, 1, 1, 0, 1, 0],
        ],
        dtype=np.uint8,
    )
    kernel1_33 = np.ones((3, 3), np.uint8)

    a = cv2.erode(img1, kernel1_33, iterations=1)

    print(
        "a:",
        a,
    )

    hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # 定义红色的 HSV 范围
    lower_red = np.array([0, 100, 100])
    upper_red = np.array([10, 255, 255])

    # 创建掩码
    mask1 = cv2.inRange(hsv_img, lower_red, upper_red)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    mask2 = cv2.erode(mask1, kernel, iterations=1)
    mask3 = cv2.erode(mask1, kernel, iterations=2)
    mask = merge_images_with_white_gap([mask1, mask2, mask3], gap=20, scaling=0.4)

    # 显示结果
    # cv_show("Mask", mask)


def test_shape2():
    img = cv2.imread("./image/1.png")
    hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # 定义红色的 HSV 范围
    lower_red = np.array([0, 100, 100])
    upper_red = np.array([10, 255, 255])

    # 创建掩码
    mask1 = cv2.inRange(hsv_img, lower_red, upper_red)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    mask2 = cv2.morphologyEx(mask1, cv2.MORPH_OPEN, kernel)
    mask3 = cv2.morphologyEx(mask1, cv2.MORPH_CLOSE, kernel)
    mask = merge_images_with_white_gap([mask1, mask2, mask3], gap=20, scaling=0.4)

    mask4 = cv2.erode(mask1, kernel)
    mask5 = cv2.dilate(mask1, kernel)
    mask_1 = merge_images_with_white_gap([mask1, mask4, mask5], gap=20, scaling=0.4)
    # 显示结果
    cv_show("Mask", mask)
    cv_show("Mask_1", mask_1)


def test_findContours():
    img = cv2.imread("./image/circle.jpg")
    # 复制图像以便绘制轮廓
    img1 = img.copy()
    img2 = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
    # 寻找轮廓
    contours1, hierarchy = cv2.findContours(
        binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )
    contours2, hierarchy = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    # 绘制轮廓
    res1 = cv2.drawContours(img1, contours1, -1, (0, 0, 255), 2)
    res2 = cv2.drawContours(img2, contours2, -1, (0, 0, 255), 2)
    res = merge_images_with_white_gap(
        [img, binary, res1, res2], gap=20, scaling=0.4, is_gray=False
    )
    cv_show("Contours", res)


def test_findContours2():
    img = cv2.imread("./image/7.png")
    # 复制图像以便绘制轮廓
    img1 = img.copy()
    img2 = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
    # 寻找轮廓
    contours1, hierarchy = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    contours2, hierarchy = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    # 绘制轮廓
    res1 = cv2.drawContours(img1, contours1, -1, (0, 0, 255), 2)
    res2 = cv2.drawContours(img2, contours2, -1, (0, 0, 255), 2)
    res = merge_images_with_white_gap(
        [img, binary, res1, res2], gap=20, scaling=0.4, is_gray=False
    )
    cv_show("Contours", res)


def test_black():
    # 1. 读取图像
    image = cv2.imread("dnf_screenshot.png")

    # 2. 转换为HSV颜色空间（更易分离颜色）
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # 3. 定义白色的HSV范围
    lower_white = np.array([0, 0, 200])  # 下限：H任意，S≤30，V≥200
    upper_white = np.array([180, 30, 255])  # 上限：H任意，S≤30，V=255

    # 4. 创建白色区域的二值掩膜（白色区域=255，其他=0）
    mask = cv2.inRange(hsv, lower_white, upper_white)

    # 5. 提取白色区域（原图与掩膜按位与）
    result = cv2.bitwise_and(image, image, mask=mask)

    # 6. 显示结果
    cv2.imshow("Mask", mask)
    cv2.imshow("White Areas", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def test_read_text():
    # 1. 读取图像
    image = cv2.imread("./image/test.png")
    image = cv2.resize(
        image, None, fx=1, fy=1, interpolation=cv2.INTER_CUBIC
    )
    # 2. 转换为灰度图像
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 3. 使用二值化处理
    _, binary = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    cv_show_await("binary", binary)
    # 4. 使用OCR识别文本
    data = pytesseract.image_to_data(
        image, lang="chi_sim", config="--psm 7 ", output_type=pytesseract.Output.DICT
    )

    # 5. 打印识别结果
    for i in range(len(data["text"])):
        if int(data["conf"][i]) > 0:  # 只打印置信度大于0的结果
            print(f"Text: {data['text'][i]}, Confidence: {data['conf'][i]}")

# ... existing code ...
def test_read_text_improved():
    # 1. 读取图像
    image = cv2.imread("./image/a2.png")
    if image is None:
        print("无法读取图像文件，请检查路径是否正确")
        return
        
    # 2. 转换为灰度图像
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # 3. 多种预处理方法尝试
    # 方法1: 直接使用灰度图
    results = []
    
    try:
        # 尝试不同的预处理方法
        # 原始灰度图
        data1 = pytesseract.image_to_data(
            gray, lang="chi_sim", config="--psm 6", output_type=pytesseract.Output.DICT
        )
        results.append(("灰度图", data1))
        
        # 二值化处理
        _, binary = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        data2 = pytesseract.image_to_data(
            binary, lang="chi_sim", config="--psm 6", output_type=pytesseract.Output.DICT
        )
        results.append(("二值化", data2))
        
        # 放大图像
        resized = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        data3 = pytesseract.image_to_data(
            resized, lang="chi_sim", config="--psm 6", output_type=pytesseract.Output.DICT
        )
        results.append(("放大图像", data3))
        
        # 打印每种方法的识别结果
        for method_name, data in results:
            print(f"\n{method_name}识别结果:")
            has_results = False
            for i in range(len(data["text"])):
                if int(data["conf"][i]) > 30:  # 提高置信度阈值
                    print(f"Text: {data['text'][i]}, Confidence: {data['conf'][i]}")
                    has_results = True
            if not has_results:
                print("未能识别出文本")
                
    except pytesseract.TesseractNotFoundError:
        print("错误: 未找到Tesseract OCR引擎，请检查安装路径是否正确")
    except pytesseract.TesseractError as e:
        print(f"Tesseract错误: {e}")
        print("请检查是否已正确安装chi_sim语言包")

def main():
    #test_black()
    # test_read_text()
    # 可以同时运行改进版本进行对比
    test_read_text_improved()


if __name__ == "__main__":
    main()
