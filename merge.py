import os
import shutil
import random

# ================= 配置区 =================
# 1. 你原来的数据路径 (请确保路径和你的实际文件夹名一致！)
source_data = [
    {"img_dir": "烟火隐患图像/JPEGImages", "lbl_dir": "烟火隐患图像/labels"},
    {"img_dir": "覆冰图像/JPEGImages", "lbl_dir": "覆冰图像/labels"}
]

# 2. 刚刚新建的 YOLO 标准文件夹路径
target_base = "datasets/power_data"
train_img_dir = os.path.join(target_base, "images/train")
val_img_dir = os.path.join(target_base, "images/val")
train_lbl_dir = os.path.join(target_base, "labels/train")
val_lbl_dir = os.path.join(target_base, "labels/val")

# 分割比例 (80% 训练，20% 验证)
split_rate = 0.8
# ==========================================

print("开始合并并划分数据集...")

for data in source_data:
    img_dir = data["img_dir"]
    lbl_dir = data["lbl_dir"]

    # 获取所有图片的名称
    images = [f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]

    # 随机打乱顺序
    random.shuffle(images)

    # 计算切分点
    split_point = int(len(images) * split_rate)
    train_images = images[:split_point]
    val_images = images[split_point:]


    # 辅助函数：复制文件
    def copy_files(image_list, target_img_dir, target_lbl_dir):
        for img_name in image_list:
            # 图片路径
            src_img = os.path.join(img_dir, img_name)
            dst_img = os.path.join(target_img_dir, img_name)

            # 对应的 txt 标签路径 (假设图片和txt名字一样)
            txt_name = os.path.splitext(img_name)[0] + '.txt'
            src_lbl = os.path.join(lbl_dir, txt_name)
            dst_lbl = os.path.join(target_lbl_dir, txt_name)

            # 只有当对应的 txt 标签存在时才复制 (过滤掉没有标注的图片)
            if os.path.exists(src_lbl):
                shutil.copy(src_img, dst_img)
                shutil.copy(src_lbl, dst_lbl)


    # 开始复制
    copy_files(train_images, train_img_dir, train_lbl_dir)
    copy_files(val_images, val_img_dir, val_lbl_dir)
    print(f"[{img_dir}] 处理完成！")

print("🎉 所有数据洗牌、合并、划分完毕！请检查 datasets/power_data 文件夹。")