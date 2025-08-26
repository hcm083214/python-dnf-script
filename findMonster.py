import cv2 as cv
import numpy as np
from util import cv_show , read_image , nothing,cv_show_await,merge_images_with_white_gap

image_path = "./image/2.png"
def main_findMonster():
    """
    主函数：用于检测图像中的特定目标（如怪物）
    
    该函数读取图像，将其从BGR颜色空间转换为HSV颜色空间，
    然后使用预定义的HSV范围创建阈值掩码，以识别图像中的特定目标。
    最后，使用形态学处理和轮廓检测来定位目标，并显示结果图像。
    """
    
    # 读取目标图像，图像为BGR三通道格式
    target_bgr = read_image(image_path)
    
    # 将图像从BGR颜色空间转换为HSV颜色空间
    target_hsv = cv.cvtColor(target_bgr, cv.COLOR_BGR2HSV)
    
    # 创建两个阈值掩码，分别针对HSV颜色空间中的两个不同范围
    # 这是为了更好地检测图像中的特定颜色（如红色）
    threshold_mask1 = cv.inRange(target_hsv, (0, 180, 150), (10, 255, 255))
    threshold_mask2 = cv.inRange(target_hsv, (175, 180, 150), (180, 255, 255))
    
    # 将两个阈值掩码合并，以覆盖更广的颜色范围
    threshold_mask = threshold_mask1 + threshold_mask2
    
    # 设置形态学处理的核
    kernel = setKernel()
    
    # 调用findMonster函数，在目标图像中使用阈值掩码和核来检测和定位目标
    display_img = findMonster(target_bgr, threshold_mask, kernel)
    
    # 显示处理后的图像，并等待用户按键
    cv_show_await("display_img", display_img)

def create_trackbar():
    cv.namedWindow('Adjust HSV Thresholds')
    # 创建滑动条，初始值为默认的红色范围
    cv.createTrackbar('Lower H', 'Adjust HSV Thresholds', 0, 180, nothing)
    cv.createTrackbar('Upper H', 'Adjust HSV Thresholds', 10, 180, nothing)
    cv.createTrackbar('Lower S', 'Adjust HSV Thresholds', 210, 255, nothing)
    cv.createTrackbar('Upper S', 'Adjust HSV Thresholds', 255, 255, nothing)
    cv.createTrackbar('Lower V', 'Adjust HSV Thresholds', 180, 255, nothing)
    cv.createTrackbar('Upper V', 'Adjust HSV Thresholds', 255, 255, nothing)

def get_threshold_mask(hsv_img):
    lower_h = cv.getTrackbarPos('Lower H', 'Adjust HSV Thresholds')
    upper_h = cv.getTrackbarPos('Upper H', 'Adjust HSV Thresholds')
    lower_s = cv.getTrackbarPos('Lower S', 'Adjust HSV Thresholds')
    upper_s = cv.getTrackbarPos('Upper S', 'Adjust HSV Thresholds')
    lower_v = cv.getTrackbarPos('Lower V', 'Adjust HSV Thresholds')
    upper_v = cv.getTrackbarPos('Upper V', 'Adjust HSV Thresholds')

    lower_red = np.array([lower_h, lower_s, lower_v])
    upper_red = np.array([upper_h, upper_s, upper_v])

    return cv.inRange(hsv_img, lower_red, upper_red)

def setKernel():
    kernel_size = (5, 5)
    return cv.getStructuringElement(cv.MORPH_RECT, kernel_size)

def test_findMonster():
    create_trackbar()
    target_bgr = read_image(image_path)  # 读取为BGR三通道
    kernel = setKernel()
    while True:
        target_hsv = cv.cvtColor(target_bgr, cv.COLOR_BGR2HSV)
        threshold_mask = get_threshold_mask(target_hsv)
        findMonster(target_bgr,threshold_mask,kernel)
        
        key = cv.waitKey(1) & 0xFF
        if key == 27:  # 按下 ESC 键退出
            break
    # 清理资源
    cv.destroyAllWindows()
    cv.waitKey(1)  # 防止某些系统残留窗口

def findMonster(target_bgr,mask, kernel):

    # 形态学操作
    mask1 = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)
    mask2 = cv.dilate(mask1, kernel, iterations=2)
    # 显示拼接图
    target_gray = cv.cvtColor(target_bgr, cv.COLOR_BGR2GRAY)
    combined = merge_images_with_white_gap([target_gray, mask, mask1, mask2], gap=10, scaling=0.2)
    # cv_show('Combined Image', combined)
    
    # 轮廓检测与标记
    contours, _ = cv.findContours(mask2, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    display_img = target_bgr.copy()

    for cnt in contours:
        x, y, w, h = cv.boundingRect(cnt)
        if h * 2 < w < h * 10:
            cv.rectangle(display_img, (x, y-5), (x + w, y), (255, 0, 0), 2)

    cv_show('Result', display_img)
    return display_img
