import cv2 as cv
import numpy as np
from util import cv_show , read_image , nothing

image_path = "./image/4.png"
def main_findMonster():
    
    target_bgr = read_image(image_path)  # 读取为BGR三通道
    target_hsv = cv.cvtColor(target_bgr, cv.COLOR_BGR2HSV)
    threshold_mask = cv.inRange(target_hsv, (0, 180, 150), (10, 255, 255))
    kernel = setKernel()
    findMonster(target_bgr,threshold_mask,kernel)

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
    cv_show('mask_before', mask)
    # 形态学操作
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)
    mask = cv.dilate(mask, kernel, iterations=2)
    cv_show('mask_after', mask)
    # 显示拼接图
    target_gray = cv.cvtColor(target_bgr, cv.COLOR_BGR2GRAY)
    combined = np.hstack((target_gray, mask))
    # cv_show('Combined View', combined)

    # 轮廓检测与标记
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    display_img = target_bgr.copy()

    for cnt in contours:
        x, y, w, h = cv.boundingRect(cnt)
        if h * 2 < w < h * 10:
            cv.rectangle(display_img, (x, y-5), (x + w, y), (255, 0, 0), 2)

    cv_show('Result', display_img)
