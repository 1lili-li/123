import cv2
import numpy as np
import os
import random
import torch
from sklearn.model_selection import train_test_split
from torchvision import transforms
from PIL import Image

# ====================== 全局配置（适配服饰/头巾特征） ======================
# 调整尺寸：保留更多头部/服饰特征
FACE_SIZE = (224, 224)  # 从112改为224，保留服饰细节
FACE_DETECT_SCALE_FACTOR = 1.02
FACE_DETECT_MIN_NEIGHBORS = 4

# 数据增强：仅保留无破坏的操作（避免丢失服饰/头巾特征）
AUGMENT_COUNT = {0: 1, 1: 1, 2: 1}  # 降低增强倍数，保留原始特征
AUGMENT_SEED = 42

# 轻量化增强管道（仅水平翻转，移除旋转/模糊/颜色扰动）
aug_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.ToPILImage()
])

# ====================== 1. 人脸检测（保留头部/头巾区域） ======================
def detect_face(img_path, face_cascade):
    """
    优化点：扩展头部区域至50%，保留头巾/头饰/服饰特征
    """
    # 处理中文路径+容错
    try:
        img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception as e:
        print(f"读取图片失败：{img_path}，错误：{e}")
        return None

    if img is None or img.size == 0:
        print(f"图片为空或损坏：{img_path}")
        return None

    # 灰度转换+直方图均衡化
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    # 宽松的人脸检测
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=FACE_DETECT_SCALE_FACTOR,
        minNeighbors=FACE_DETECT_MIN_NEIGHBORS,
        minSize=(20, 20)
    )

    if len(faces) == 0:
        print(f"未检测到人脸：{img_path}")
        return None

    # 裁剪最大人脸 + 扩展50%（保留头巾/头饰）
    (x, y, w, h) = max(faces, key=lambda f: f[2] * f[3])
    expand_ratio = 0.5  # 扩展50%，覆盖头巾/头饰
    y1 = max(0, y - int(h * expand_ratio))
    y2 = min(img.shape[0], y + h + int(h * 0.2))
    x1 = max(0, x - int(w * expand_ratio))
    x2 = min(img.shape[1], x + w + int(w * expand_ratio))

    face_img = img[y1:y2, x1:x2]
    # 高质量缩放至224×224（保留服饰细节）
    face_img = cv2.resize(face_img, FACE_SIZE, interpolation=cv2.INTER_CUBIC)

    # 质量校验
    if np.mean(face_img) < 10 or np.mean(face_img) > 245:
        print(f"人脸质量过低：{img_path}")
        return None

    return face_img

# ====================== 2. 数据增强（保留服饰特征） ======================
def augment_image(img, augment_times=1):
    """仅保留水平翻转，避免破坏服饰/头巾特征"""
    augmented_imgs = []
    # 固定随机种子
    random.seed(AUGMENT_SEED)
    np.random.seed(AUGMENT_SEED)
    torch.manual_seed(AUGMENT_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(AUGMENT_SEED)

    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    for _ in range(augment_times):
        try:
            aug_img_pil = aug_transform(img_pil)
            aug_img = cv2.cvtColor(np.array(aug_img_pil), cv2.COLOR_RGB2BGR)
            if aug_img is not None and aug_img.size > 0:
                augmented_imgs.append(aug_img)
        except Exception as e:
            print(f"增强图片失败：{e}")
            continue

    return augmented_imgs

# ====================== 3. 数据集处理主函数 ======================
def process_dataset(raw_data_dir, label_file, save_dir):
    # 加载人脸检测器
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    if face_cascade.empty():
        print("人脸检测器加载失败！")
        return

    # 创建保存目录
    for split in ['train', 'val']:
        for label in ['0', '1', '2']:
            os.makedirs(os.path.join(save_dir, split, label), exist_ok=True)

    # 读取标签文件（增强容错）
    try:
        with open(label_file, 'r', encoding='utf-8-sig') as f:
            lines = f.readlines()
    except UnicodeDecodeError:
        try:
            with open(label_file, 'r', encoding='gbk') as f:
                lines = f.readlines()
        except:
            with open(label_file, 'r', encoding='latin-1') as f:
                lines = f.readlines()
    except Exception as e:
        print(f"读取标签文件失败：{e}")
        return

    # 解析标签
    data = []
    valid_labels = ['回族', '藏族']
    for line_num, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue

        parts = line.rsplit(',', 1)
        if len(parts) != 2:
            print(f"第{line_num}行格式错误，跳过：{line}")
            continue

        img_path, ethnicity = parts
        img_path = img_path.strip()
        ethnicity = ethnicity.strip()

        if not os.path.exists(img_path):
            print(f"第{line_num}行：图片不存在 {img_path}，跳过")
            continue

        # 标签映射
        if ethnicity == '回族':
            ethnicity_label = 0
        elif ethnicity == '藏族':
            ethnicity_label = 1
        else:
            ethnicity_label = 2

        data.append((img_path, ethnicity_label))

    if len(data) == 0:
        print("无有效标签数据！")
        return

    # 分层拆分训练/验证集
    train_data, val_data = train_test_split(
        data,
        test_size=0.2,
        random_state=AUGMENT_SEED,
        stratify=[d[1] for d in data]
    )

    # 保存图片函数
    def save_face_img(img, save_path):
        try:
            cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 98])[1].tofile(save_path)
        except Exception as e:
            print(f"保存图片失败：{save_path}，错误：{e}")

    # 处理数据集
    def process_split(data_list, split_name):
        hui_count = 0
        zang_count = 0
        other_count = 0

        for idx, (img_path, ethnicity_label) in enumerate(data_list):
            face_img = detect_face(img_path, face_cascade)
            if face_img is None:
                continue

            # 增强倍数（验证集不增强）
            if split_name == 'train':
                augment_times = AUGMENT_COUNT[ethnicity_label]
            else:
                augment_times = 1

            # 统计原始图片
            if ethnicity_label == 0:
                hui_count += 1
            elif ethnicity_label == 1:
                zang_count += 1
            else:
                other_count += 1

            # 保存原图
            base_name = f"{os.path.splitext(os.path.basename(img_path))[0]}_{idx}"
            save_path = os.path.join(save_dir, split_name, str(ethnicity_label), f"{base_name}.jpg")
            save_face_img(face_img, save_path)

            # 训练集增强
            if split_name == 'train' and augment_times > 1:
                aug_imgs = augment_image(face_img, augment_times - 1)
                for aug_idx, aug_img in enumerate(aug_imgs):
                    aug_save_path = os.path.join(
                        save_dir, split_name, str(ethnicity_label),
                        f"{base_name}_aug{aug_idx + 1}.jpg"
                    )
                    save_face_img(aug_img, aug_save_path)
                    if ethnicity_label == 0:
                        hui_count += 1
                    elif ethnicity_label == 1:
                        zang_count += 1
                    else:
                        other_count += 1

        return hui_count, zang_count, other_count

    # 处理训练集和验证集
    print("开始处理训练集...")
    train_hui, train_zang, train_other = process_split(train_data, 'train')

    print("开始处理验证集...")
    val_hui, val_zang, val_other = process_split(val_data, 'val')

    # 汇总统计
    total_hui = train_hui + val_hui
    total_zang = train_zang + val_zang
    total_other = train_other + val_other
    total = total_hui + total_zang + total_other

    print(f"\n==================== 数据集处理完成 ====================")
    print(f"原始标签数据总数：{len(data)}")
    print(f"训练集 - 回族：{train_hui} 张 | 藏族：{train_zang} 张 | 其他：{train_other} 张")
    print(f"验证集 - 回族：{val_hui} 张 | 藏族：{val_zang} 张 | 其他：{val_other} 张")
    print(f"总计 - 回族：{total_hui} 张 | 藏族：{total_zang} 张 | 其他：{total_other} 张")
    print(f"总有效图片数：{total} 张")
    print(f"数据集保存路径：{save_dir}")

    print(f"\n类别分布占比：")
    print(
        f"回族：{total_hui / total * 100:.1f}% | 藏族：{total_zang / total * 100:.1f}% | 其他：{total_other / total * 100:.1f}%")

# ====================== 主执行逻辑 ======================
if __name__ == "__main__":
    # 修改为你的实际路径
    process_dataset(
        raw_data_dir=r"E:\work\picture",
        label_file=r"E:\work\picture\labels.csv",
        save_dir=r"E:\work\shujuji"
    )