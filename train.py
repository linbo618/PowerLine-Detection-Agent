from ultralytics import YOLO

if __name__ == '__main__':
    # 加载模型
    model = YOLO('yolov8s.pt')

    # 开始训练
    # 如果你的电脑显存比较小（比如 4G 或 6G），把 batch 设小一点（比如 8）
    results = model.train(
        data='power.yaml',
        epochs=100,  # 4个类别可以考虑跑 100 轮，效果更好
        imgsz=640,
        batch=16,  # 每次处理16张图
        name='power_v1'  # 训练结果保存的名字
    )