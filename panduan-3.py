import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
import cv2
import numpy as np
from PIL import Image
import warnings

warnings.filterwarnings('ignore')

# ====================== 1. 基础配置 ======================
MODEL_PATH = r"E:\work\shujuji\best_ethnicity_model_v2.pth"
CLASS_MAPPING = {0: "回族", 1: "藏族", 2: "其他民族"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ====================== 2. 模型定义（和训练一致） ======================
class FaceEthnicityModel(nn.Module):
    def __init__(self, num_classes=3, pretrained=False):
        super().__init__()
        self.backbone = models.mobilenet_v2(pretrained=pretrained)

        # 修复后的注意力机制（和训练一致）
        self.attention = nn.Sequential(
            nn.Conv2d(1280, 1280, kernel_size=1),  # 关键：输出1280通道
            nn.ReLU(),
            nn.Sigmoid()
        )

        # 分类头
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        features = self.backbone.features(x)
        attn = self.attention(features)
        features = features * attn
        features = nn.functional.adaptive_avg_pool2d(features, (1, 1)).flatten(1)
        out = self.backbone.classifier(features)
        return out


# ====================== 3. 工具函数 ======================
def load_model(model_path, device):
    """加载训练好的模型"""
    model = FaceEthnicityModel(num_classes=3, pretrained=False).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"✅ 模型加载成功：{model_path}")
    print(f"📊 最佳验证集准确率：{checkpoint.get('best_val_acc', 0):.2f}%")
    return model


def preprocess_image(image_path):
    """预处理图片（保留服饰/头巾特征）"""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),  # 匹配训练尺寸，保留服饰细节
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 读取图片（兼容多格式）
    try:
        image = Image.open(image_path).convert('RGB')
    except Exception as e:
        try:
            img_cv = cv2.imread(image_path)
            if img_cv is None:
                raise ValueError("图片读取失败")
            img_cv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(img_cv)
        except:
            raise ValueError(f"无法读取图片：{image_path}，请检查图片格式（支持jpg/png/bmp）")

    # 预处理
    image = transform(image)
    image = torch.unsqueeze(image, 0)  # 增加batch维度
    return image


def predict_ethnicity(model, image_tensor, device, class_mapping):
    """预测民族类别（仅返回置信度最高的结果）"""
    with torch.no_grad():
        image_tensor = image_tensor.to(device)
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)

        # 获取置信度最高的类别和置信度
        pred_idx = torch.argmax(probabilities, dim=1).item()
        pred_label = class_mapping[pred_idx]
        pred_prob = probabilities[0][pred_idx].item() * 100

        # 回/藏低置信度校准（保留原有逻辑）
        if pred_idx in [0, 1] and pred_prob < 70:
            pred_label = "无法区分（回/藏）"
            pred_prob = max(probabilities[0][0].item(), probabilities[0][1].item()) * 100

    # 只返回最高置信度的结果，不再返回所有概率
    return pred_label, round(pred_prob, 2)


def get_valid_image_path():
    """交互式获取有效图片路径"""
    while True:
        print("\n" + "=" * 30)
        image_path = input("📸 请输入图片路径（或输入 'q' 退出）：").strip()

        if image_path.lower() == 'q':
            return None

        # 处理带引号的路径
        if (image_path.startswith('"') and image_path.endswith('"')) or \
                (image_path.startswith("'") and image_path.endswith("'")):
            image_path = image_path[1:-1]

        # 校验路径
        if os.path.exists(image_path):
            ext = os.path.splitext(image_path)[1].lower()
            if ext in ['.jpg', '.jpeg', '.png', '.bmp', '.gif']:
                return image_path
            else:
                print(f"❌ 错误：{image_path} 不是有效的图片文件")
        else:
            print(f"❌ 错误：图片路径不存在 → {image_path}")
            print("💡 路径示例：C:\\Users\\xxx\\Desktop\\test.jpg 或 E:\\work\\face.png")


# ====================== 4. 主程序 ======================
if __name__ == "__main__":
    print("=" * 50)
    print("🎯 人脸+服饰民族分类预测工具 v2.0（交互式）")
    print("=" * 50)
    print(f"📱 运行环境：")
    print(f"   设备：{DEVICE}")
    print(f"   PyTorch：{torch.__version__}")
    print(f"   OpenCV：{cv2.__version__}")
    print(f"📦 模型配置：")
    print(f"   路径：{MODEL_PATH}")
    print("=" * 50)

    # 加载模型
    model = None
    if os.path.exists(MODEL_PATH):
        try:
            model = load_model(MODEL_PATH, DEVICE)
        except Exception as e:
            print(f"❌ 模型加载失败：{str(e)}")
            exit(1)
    else:
        # 自动检测备选模型
        model_dir = os.path.dirname(MODEL_PATH)
        candidate_models = [f for f in os.listdir(model_dir) if f.endswith('.pth') and 'ethnicity' in f]

        print(f"❌ 错误：模型文件不存在 → {MODEL_PATH}")
        if candidate_models:
            print(f"💡 检测到备选模型文件：")
            for i, model_file in enumerate(candidate_models):
                print(f"   [{i + 1}] {model_file}")
            # 选择模型
            while True:
                choice = input(f"请选择模型序号（1-{len(candidate_models)}）：").strip()
                if choice.isdigit() and 1 <= int(choice) <= len(candidate_models):
                    MODEL_PATH = os.path.join(model_dir, candidate_models[int(choice) - 1])
                    try:
                        model = load_model(MODEL_PATH, DEVICE)
                        break
                    except Exception as e:
                        print(f"❌ 模型加载失败：{str(e)}")
                        exit(1)
                else:
                    print(f"❌ 无效选择，请输入1-{len(candidate_models)}之间的数字")
        else:
            print(f"❌ 未找到任何备选模型文件！")
            exit(1)

    # 交互式预测
    print("\n🎉 模型准备就绪，开始预测！")
    while True:
        image_path = get_valid_image_path()
        if image_path is None:
            print("\n👋 感谢使用，再见！")
            break

        try:
            image_tensor = preprocess_image(image_path)
            print(f"✅ 图片预处理成功：{os.path.basename(image_path)}")

            # 只获取最高置信度的类别和置信度
            pred_label, pred_prob = predict_ethnicity(model, image_tensor, DEVICE, CLASS_MAPPING)

            # 简化输出：只显示最高置信度的结果
            print("预测结果：")
            print(f"预测类别：{pred_label}")
            print(f"置信度：{pred_prob:.2f}%")

        except Exception as e:
            print(f"❌ 预测失败：{str(e)}")
            continue