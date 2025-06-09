import cv2 as cv
import os

def nothing(x):
    pass

def read_image(image_path):
    if not os.path.exists(image_path):
        print(f"Error: Image file {image_path} does not exist.")
        return
    image = cv.imread(image_path)
    if image is None:
        print(f"Error: Image file {image_path} does not exist.")
        return None
    return image

def cv_show2(name, img):
    cv.imshow(name, img)
    cv.waitKey(0)
    cv.destroyAllWindows()
    
def cv_show(winname, img):
    try:
        # 尝试获取窗口属性，判断是否已经创建
        if not hasattr(cv_show, 'windows'):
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