import numpy as np
import cv2 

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


def main():
    test()

if __name__ == "__main__":
    main()