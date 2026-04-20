from ultralytics import YOLO
import os

# 1. 检查图片路径是否存在
# 注意：我帮你把 l 改成了 I
img_path = '多类通道隐患/JPEGImages/56485088643896124_20240724061053_1_255.jpg'

if not os.path.exists(img_path):
    print(f"❌ 路径错误：找不到文件 {img_path}")
    print(f"当前 Python 正在运行的目录是：{os.getcwd()}")
else:
    # 2. 如果路径对了，再加载模型和推理
    model = YOLO('runs/detect/power_v1/weights/best.pt')
    results = model.predict(source=img_path, conf=0.1)

    for r in results:
        r.show()  # 直接弹窗显示结果图
        print("识别到的类别 ID:", r.boxes.cls.tolist())
        print("置信度:", r.boxes.conf.tolist())