import xml.etree.ElementTree as ET
import os
import glob

# ================= 配置区 =================
xml_path = '烟火隐患图像/Annotations/'
save_txt_path = '烟火隐患图像/labels/'

if not os.path.exists(save_txt_path):
    os.makedirs(save_txt_path)

# 【核心升级】：建立标签映射字典
# 把你 XML 里可能出现的英文名，映射到 YOLO 的类别 ID
label_map = {
    "ShanHuo": 2,
    "YanWu": 3,
}


# 注意：比如“DaoXianYiWu”我们故意不写在这里，代码就会自动跳过它！
# ==========================================

def convert(size, box):
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[1]) / 2.0
    y = (box[2] + box[3]) / 2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    return (x * dw, y * dh, w * dw, h * dh)


xml_files = glob.glob(os.path.join(xml_path, '*.xml'))

for xml_file in xml_files:
    tree = ET.parse(xml_file)
    root = tree.getroot()

    size = root.find('size')
    w = int(size.find('width').text)
    h = int(size.find('height').text)

    txt_filename = os.path.join(save_txt_path, os.path.basename(xml_file).replace('.xml', '.txt'))

    # 提前准备好写入文件
    has_target = False
    out_file = open(txt_filename, 'w')

    # 【遍历所有标签】如果图里有多个目标，这里会循环多次
    for obj in root.iter('object'):
        cls = obj.find('name').text

        # 如果这个标签不在我们的字典里，就跳过不处理
        if cls not in label_map:
            continue

        cls_id = label_map[cls]  # 获取映射好的类别 ID
        xmlbox = obj.find('bndbox')
        b = (float(xmlbox.find('xmin').text), float(xmlbox.find('xmax').text),
             float(xmlbox.find('ymin').text), float(xmlbox.find('ymax').text))

        bb = convert((w, h), b)
        # 将结果写入 txt，每个目标占一行
        out_file.write(str(cls_id) + " " + " ".join([str(a) for a in bb]) + '\n')
        has_target = True

    out_file.close()

    # 如果这张图里全是没用的标签（比如全是异物），那 txt 就是空的，删掉它
    if not has_target:
        os.remove(txt_filename)

print("包含多标签的 XML 转换完成！")