import json
import os
import glob

# ================= 配置区 =================
json_path = '覆冰图像/Annotations/'  # 存放你 JSON 文件的文件夹路径
save_txt_path = '覆冰图像/labels/'  # 转换后的 txt 保存路径 (和之前存XML转TXT的可以是同一个文件夹)

if not os.path.exists(save_txt_path):
    os.makedirs(save_txt_path)

# 建立一个字典，把中文标签映射到我们想要训练的英文/拼音类别上
# 假设你想把 "轻微覆冰" 或者 "严重覆冰" 都统一当作 "FuBing" 这个类来训练
# 根据我们前面的设定，FuBing 在 classes 列表里的索引是 1 (YanHuo是0, FuBing是1)
label_map = {
    "轻微覆冰": 0,
    "严重覆冰": 1,
}
# ==========================================

json_files = glob.glob(os.path.join(json_path, '*.json'))

for json_file in json_files:
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    img_w = data['imageWidth']
    img_h = data['imageHeight']

    txt_filename = os.path.join(save_txt_path, os.path.basename(json_file).replace('.json', '.txt'))

    has_target = False
    with open(txt_filename, 'w') as out_file:
        for shape in data['shapes']:
            label_name = shape['label']

            # 检查这个标签是否在我们需要的映射字典里
            if label_name not in label_map:
                continue

            class_id = label_map[label_name]
            points = shape['points']

            # 提取多边形的所有 x 和 y 坐标
            x_coords = [p[0] for p in points]
            y_coords = [p[1] for p in points]

            # 找出最大外接矩形的边界
            xmin = min(x_coords)
            xmax = max(x_coords)
            ymin = min(y_coords)
            ymax = max(y_coords)

            # 转换为 YOLO 格式 (归一化)
            x_center = ((xmin + xmax) / 2.0) / img_w
            y_center = ((ymin + ymax) / 2.0) / img_h
            w = (xmax - xmin) / img_w
            h = (ymax - ymin) / img_h

            # 防止坐标越界 (限制在 0-1 之间)
            x_center = max(0, min(1, x_center))
            y_center = max(0, min(1, y_center))
            w = max(0, min(1, w))
            h = max(0, min(1, h))

            out_file.write(f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}\n")
            has_target = True

    # 如果这个 JSON 里没有我们需要训练的目标，删掉生成的空 txt
    if not has_target:
        os.remove(txt_filename)

print("JSON 格式转换完成！")