import win32gui
import win32ui
import win32con
import win32api
from PIL import Image
import time

def get_dnf_hwnd():
    # 直接查找窗口标题包含“地下城与勇士”或“DNF”的窗口
    hwnd = win32gui.FindWindow(None, "地下城与勇士：创新世纪")
    if hwnd == 0:
        hwnd = win32gui.FindWindow(None, "DNF")
    return hwnd if hwnd != 0 else None

def screenshot_window(hwnd):
    """
    截取指定窗口的屏幕截图。

    参数:
    hwnd: 窗口句柄。

    返回:
    截图的Image对象。
    """
    # 获取窗口的位置和大小
    left, top, right, bottom = win32gui.GetWindowRect(hwnd)
    width = right - left
    height = bottom - top

    # 获取窗口的设备上下文
    hwndDC = win32gui.GetWindowDC(hwnd)
    mfcDC  = win32ui.CreateDCFromHandle(hwndDC)
    saveDC = mfcDC.CreateCompatibleDC()

    # 创建位图对象并选择到设备上下文中
    saveBitMap = win32ui.CreateBitmap()
    saveBitMap.CreateCompatibleBitmap(mfcDC, width, height)
    saveDC.SelectObject(saveBitMap)

    # 将窗口置于前景并等待一段时间以确保窗口更新
    win32gui.SetForegroundWindow(hwnd)
    win32api.Sleep(100)

    # 将位图内容复制到设备上下文中
    saveDC.BitBlt((0, 0), (width, height), mfcDC, (0, 0), win32con.SRCCOPY)

    # 获取位图信息和数据
    bmpinfo = saveBitMap.GetInfo()
    bmpstr = saveBitMap.GetBitmapBits(True)

    # 使用PIL库创建图像对象
    img = Image.frombuffer(
        'RGB',
        (bmpinfo['bmWidth'], bmpinfo['bmHeight']),
        bmpstr, 'raw', 'BGRX', 0, 1)

    # 清理资源
    win32gui.DeleteObject(saveBitMap.GetHandle())
    saveDC.DeleteDC()
    mfcDC.DeleteDC()
    win32gui.ReleaseDC(hwnd, hwndDC)

    # 返回图像对象
    return img

def get_dnf_screenshot():
    """
    获取DNF游戏窗口的截图，并裁剪指定区域。

    返回:
    截图的Image对象。
    """
    hwnd = get_dnf_hwnd()
    if hwnd:
        img = screenshot_window(hwnd)
        # 裁剪距离上方50像素到距离下方20像素的区域
        width, height = img.size
        cropped_img = img.crop((0, 50, width, height - 20))
        return cropped_img
    else:
        raise Exception("DNF window not found.")
    
def screenshot_dnf_main():    
    count = 1
    try:
        while True:
            img = get_dnf_screenshot()
            filename = f"{count}.png"
            img.save(filename)
            print(f"Screenshot saved as {filename}")
            count += 1
            time.sleep(2)  # 每2秒截图一次，可根据需要调整
    except KeyboardInterrupt:
        print("Screenshot loop stopped.")
    

if __name__ == "__main__":
    screenshot_dnf_main()