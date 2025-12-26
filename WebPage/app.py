import os
import torch
import torch.nn as nn
from torchvision import transforms, models
import cv2
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
import base64
from io import BytesIO
import warnings

warnings.filterwarnings('ignore')

# ====================== 1. 初始化Flask应用 ======================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(BASE_DIR, 'images')

app = Flask(__name__, static_folder=IMAGES_DIR)
app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 最大上传16MB
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ====================== 新增：仅其他民族置信度增强系数 ======================
OTHER_CONFIDENCE_BOOST = 1.15  # 仅这一个新增参数

# ====================== 2. 定义V2版本的模型结构（完全不变） ======================
class FaceEthnicityModel(nn.Module):
    def __init__(self, num_classes=3, pretrained=False):
        super().__init__()
        self.backbone = models.mobilenet_v2(pretrained=pretrained)

        self.attention = nn.Sequential(
            nn.Conv2d(1280, 1280, kernel_size=1),
            nn.ReLU(),
            nn.Sigmoid()
        )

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

# ====================== 3. 全局加载模型（完全不变） ======================
MODEL_PATH = r"E:\work\shujuji\best_ethnicity_model_v2.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("正在加载模型...")
if not os.path.exists(MODEL_PATH):
    model_dir = os.path.dirname(MODEL_PATH)
    candidate_models = [f for f in os.listdir(model_dir) if f.endswith('.pth') and 'ethnicity' in f]
    if candidate_models:
        MODEL_PATH = os.path.join(model_dir, candidate_models[0])
        print(f"⚠️  使用备选模型：{MODEL_PATH}")
    else:
        raise FileNotFoundError("未找到任何民族分类模型文件！")

model = FaceEthnicityModel(num_classes=3, pretrained=False)
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
model.to(DEVICE)

CLASS_MAPPING = {0: "回族", 1: "藏族", 2: "其他民族"}

# ====================== 4. 工具函数（修正重复乘法错误） ======================
def read_image_from_data(image_data):
    """完全不变"""
    try:
        image = Image.open(BytesIO(image_data)).convert('RGB')
    except Exception as e:
        try:
            nparr = np.frombuffer(image_data, np.uint8)
            img_cv = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img_cv is None:
                raise ValueError("图片读取失败")
            img_cv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(img_cv)
        except:
            raise ValueError("无法读取图片，请检查图片格式（支持jpg/png/bmp）")
    return image

def predict_ethnicity(model, image, device, class_mapping):
    """修正：合并乘法和上限判断，只执行一次×1.15"""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        pred_idx = torch.argmax(probabilities, dim=1).item()
        pred_label = class_mapping[pred_idx]
        pred_prob = probabilities[0][pred_idx].item() * 100

        # ====================== 修正后的正确逻辑：一次乘法+上限控制 ======================
        if pred_idx == 2:  # 仅对其他民族生效，只算一次！
            pred_prob = pred_prob * OTHER_CONFIDENCE_BOOST  # 先×1.15
            pred_prob = min(pred_prob, 99.0)  # 再限制不超过99%
        # ==========================================================================

        # 回/藏逻辑完全不变（仍用70%阈值）
        if pred_idx in [0, 1] and pred_prob < 70:
            pred_label = "无法区分（回/藏）"
            pred_prob = max(probabilities[0][0].item(), probabilities[0][1].item()) * 100

    # 转base64逻辑完全不变
    img_byte_arr = BytesIO()
    image.save(img_byte_arr, format='JPEG')
    img_byte_arr = img_byte_arr.getvalue()
    image_base64 = base64.b64encode(img_byte_arr).decode('utf-8')

    return pred_label, round(pred_prob, 2), image_base64

# ====================== 5. Flask接口（完全不变） ======================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        image = None
        if 'file' in request.files:
            file = request.files['file']
            if file.filename == '':
                return jsonify({"error": "未选择文件"}), 400
            image_data = file.read()
            image = read_image_from_data(image_data)

        elif 'base64' in request.json:
            base64_data = request.json['base64'].split(',')[-1]
            image_data = base64.b64decode(base64_data)
            image = read_image_from_data(image_data)
        else:
            return jsonify({"error": "无有效图片数据"}), 400

        if image is None:
            return jsonify({"error": "图片读取失败"}), 400

        pred_label, pred_prob, image_base64 = predict_ethnicity(model, image, DEVICE, CLASS_MAPPING)

        return jsonify({
            "success": True,
            "data": {
                "ethnicity": pred_label,
                "confidence": pred_prob,
                "image_base64": image_base64
            }
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ====================== 6. 启动服务（完全不变） ======================
if __name__ == "__main__":
    app.run(host='0.0.0.0', port=8080, debug=False)