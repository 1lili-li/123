import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix
import warnings

warnings.filterwarnings('ignore')

# ====================== 1. 全局配置（适配服饰/头巾特征） ======================
DATASET_ROOT = r"E:\work\shujuji"
BATCH_SIZE = 4
EPOCHS = 50  # 延长训练轮次，学习服饰/头巾特征
LEARNING_RATE = 0.0001  # 降低学习率，避免过拟合
WEIGHT_DECAY = 1e-6
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EARLY_STOP_PATIENCE = 10
EARLY_STOP_MIN_DELTA = 0.001
LABEL_SMOOTHING = 0.01

print(f"使用设备: {DEVICE}")
print(f"PyTorch版本: {torch.__version__}")

# ====================== 2. 数据预处理（保留服饰特征） ======================
# 训练集增强（简化，保留服饰特征）
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.Lambda(lambda x: x + 0.001 * torch.randn_like(x))  # 轻微噪声
])

# 验证集预处理（移除CenterCrop，保留完整服饰）
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 加载数据集
train_dataset = datasets.ImageFolder(
    root=os.path.join(DATASET_ROOT, "train"),
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    root=os.path.join(DATASET_ROOT, "val"),
    transform=val_transform
)

# ====================== 3. 数据均衡 ======================
train_dataset.transform = None
train_labels = [label for _, label in train_dataset]
train_dataset.transform = train_transform

class_counts = np.bincount(train_labels)
class_weights = torch.tensor((1.0 / (class_counts + 1e-6)) * (len(train_labels) / len(class_counts))).float().to(DEVICE)
print(f"自动计算类别权重: 回族={class_weights[0]:.2f}, 藏族={class_weights[1]:.2f}, 其他={class_weights[2]:.2f}")

# 加权采样
sample_weights = [class_weights[label] for label in train_labels]
sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True,
    generator=torch.Generator().manual_seed(42)
)

# 数据加载器
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=0,
    pin_memory=False,
    drop_last=False
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=False
)

print(f"训练集样本数: {len(train_dataset)}")
print(f"验证集样本数: {len(val_dataset)}")
print(f"类别映射: {train_dataset.class_to_idx}")
print(f"类别含义: 0=回族, 1=藏族, 2=其他民族")


# ====================== 4. 模型定义（修复注意力机制维度问题） ======================
class FaceEthnicityModel(nn.Module):
    def __init__(self, num_classes=3, pretrained=True):
        super().__init__()
        # 轻量化骨干网络，适配小数据集+服饰特征
        self.backbone = models.mobilenet_v2(pretrained=pretrained)

        # 修复注意力机制：输出通道数和原特征一致（1280）
        self.attention = nn.Sequential(
            nn.Conv2d(1280, 1280, kernel_size=1),  # 关键修复：输出1280通道，和原特征匹配
            nn.ReLU(),
            nn.Sigmoid()
        )

        # 简化分类头，适配小数据集
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Linear(128, num_classes)
        )

        # 解冻最后2层，学习服饰/头巾特征
        for param in list(self.backbone.features.children())[-2:]:
            param.requires_grad = True

    def forward(self, x):
        features = self.backbone.features(x)  # [batch, 1280, 7, 7]
        # 注意力加权（维度匹配）
        attn = self.attention(features)  # [batch, 1280, 7, 7]
        features = features * attn  # 现在维度一致，可以相乘
        # 全局池化 + 分类
        features = nn.functional.adaptive_avg_pool2d(features, (1, 1)).flatten(1)
        out = self.backbone.classifier(features)
        return out


# ====================== 5. 损失函数 + 优化器 ======================
# 对比损失：强化回/藏特征区分
class ContrastiveLoss(nn.Module):
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, features, labels):
        mask = (labels < 2)  # 仅计算回/藏
        if not mask.any():
            return torch.tensor(0.0).to(DEVICE)

        features = features[mask]
        labels = labels[mask]
        if len(features) < 2:
            return torch.tensor(0.0).to(DEVICE)

        dist_matrix = torch.cdist(features, features, p=2)
        same_label = (labels.unsqueeze(0) == labels.unsqueeze(1))
        loss = 0.0

        for i in range(len(features)):
            same = dist_matrix[i][same_label[i]]
            diff = dist_matrix[i][~same_label[i]]
            if len(same) > 1 and len(diff) > 0:
                loss += torch.clamp(same.mean() + self.margin - diff.min(), min=0.0)

        return loss / len(features)


# 初始化模型
model = FaceEthnicityModel(num_classes=3).to(DEVICE)
print("\n模型结构（MobileNetV2 + 修复版注意力机制）:")
print(model)

# 损失函数组合
criterion_ce = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTHING)
criterion_contrast = ContrastiveLoss(margin=0.5)

# 优化器
optimizer = optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
    betas=(0.9, 0.999)
)

# 学习率调度器
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.8)

# ====================== 6. 训练/验证函数 ======================
train_losses = []
val_losses = []
train_accs = []
val_accs = []
best_val_acc = 0.0
best_epoch = 0
early_stop_counter = 0
val_preds = []
val_targets = []


def train_one_epoch(model, loader, optimizer, epoch):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    pbar = tqdm(loader, desc=f"Epoch {epoch + 1}/{EPOCHS} [Train]")

    for data, targets in pbar:
        data, targets = data.to(DEVICE), targets.to(DEVICE)
        outputs = model(data)

        # 提取特征用于对比损失
        features = model.backbone.features(data)
        features = nn.functional.adaptive_avg_pool2d(features, (1, 1)).flatten(1)

        # 组合损失
        loss_ce = criterion_ce(outputs, targets)
        loss_contrast = criterion_contrast(features, targets)
        loss = loss_ce + 0.2 * loss_contrast

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += targets.size(0)
        correct += (predicted == targets).sum().item()

        batch_acc = 100 * correct / total
        pbar.set_postfix({"Loss": f"{loss.item():.4f}", "Acc": f"{batch_acc:.2f}%"})

    avg_loss = total_loss / len(loader)
    avg_acc = 100 * correct / total
    pbar.close()
    return avg_loss, avg_acc


def validate(model, loader, save_preds=False):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    pbar = tqdm(loader, desc="Validation")
    preds = []
    targets_list = []

    with torch.no_grad():
        for data, targets in pbar:
            data, targets = data.to(DEVICE), targets.to(DEVICE)
            outputs = model(data)
            loss = criterion_ce(outputs, targets)

            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()

            if save_preds:
                preds.extend(predicted.cpu().numpy())
                targets_list.extend(targets.cpu().numpy())

            batch_acc = 100 * correct / total
            pbar.set_postfix({"Loss": f"{loss.item():.4f}", "Acc": f"{batch_acc:.2f}%"})

    avg_loss = total_loss / len(loader)
    avg_acc = 100 * correct / total
    pbar.close()

    if save_preds:
        return avg_loss, avg_acc, preds, targets_list
    return avg_loss, avg_acc


# ====================== 7. 训练过程 ======================
print("\n========== 开始训练 ==========")
for epoch in range(EPOCHS):
    current_lr = optimizer.param_groups[0]['lr']
    print(f"\n当前学习率: {current_lr:.7f}")

    # 训练
    train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, epoch)
    # 验证
    if epoch == EPOCHS - 1 or early_stop_counter >= EARLY_STOP_PATIENCE - 1:
        val_loss, val_acc, val_preds, val_targets = validate(model, val_loader, save_preds=True)
    else:
        val_loss, val_acc = validate(model, val_loader)
    # 更新学习率
    scheduler.step()

    # 记录
    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accs.append(train_acc)
    val_accs.append(val_acc)

    # 打印结果
    print(f"Epoch {epoch + 1} Summary:")
    print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
    print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

    # 早停逻辑
    if val_acc - best_val_acc > EARLY_STOP_MIN_DELTA:
        best_val_acc = val_acc
        best_epoch = epoch + 1
        # 保存最佳模型
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_acc': best_val_acc,
            'class_to_idx': train_dataset.class_to_idx,
            'class_weights': class_weights
        }, os.path.join(DATASET_ROOT, "best_ethnicity_model_v2.pth"))
        print(f"✅ 保存最佳模型（验证集准确率: {best_val_acc:.2f}%）")
        early_stop_counter = 0
    else:
        early_stop_counter += 1
        print(f"⚠️  早停计数器: {early_stop_counter}/{EARLY_STOP_PATIENCE}")
        if early_stop_counter >= EARLY_STOP_PATIENCE:
            print(f"🛑 早停触发，最佳轮次: {best_epoch}，最佳验证集准确率: {best_val_acc:.2f}%")
            break

# ====================== 8. 可视化 ======================
plt.figure(figsize=(15, 5))

# 损失曲线
plt.subplot(1, 3, 1)
plt.plot(train_losses, label="训练损失", color="#2E8B57", linewidth=1.5)
plt.plot(val_losses, label="验证损失", color="#DC143C", linewidth=1.5)
plt.xlabel("轮次")
plt.ylabel("损失")
plt.title("训练/验证损失曲线")
plt.legend()
plt.grid(alpha=0.3)

# 准确率曲线
plt.subplot(1, 3, 2)
plt.plot(train_accs, label="训练准确率", color="#2E8B57", linewidth=1.5)
plt.plot(val_accs, label="验证准确率", color="#DC143C", linewidth=1.5)
plt.axhline(y=best_val_acc, color="orange", linestyle="--", label=f"最佳: {best_val_acc:.2f}%")
plt.xlabel("轮次")
plt.ylabel("准确率(%)")
plt.title("训练/验证准确率曲线")
plt.legend()
plt.grid(alpha=0.3)

# 混淆矩阵
plt.subplot(1, 3, 3)
class_names = ["回族", "藏族", "其他民族"]
cm = confusion_matrix(val_targets, val_preds)
cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

im = plt.imshow(cm_normalized, interpolation='nearest', cmap=plt.cm.Blues)
plt.colorbar(im, shrink=0.8)
tick_marks = np.arange(len(class_names))
plt.xticks(tick_marks, class_names, rotation=45)
plt.yticks(tick_marks, class_names)

# 数值标注
thresh = cm_normalized.max() / 2.
for i in range(cm_normalized.shape[0]):
    for j in range(cm_normalized.shape[1]):
        plt.text(j, i, f"{cm_normalized[i, j]:.2f}",
                 horizontalalignment="center",
                 color="white" if cm_normalized[i, j] > thresh else "black")

plt.xlabel("预测类别")
plt.ylabel("真实类别")
plt.title("验证集混淆矩阵")

plt.tight_layout()
plt.savefig(os.path.join(DATASET_ROOT, "train_result.png"), dpi=300, bbox_inches="tight")
plt.show()

# 分类报告
print("\n========== 验证集分类报告 ==========")
print(classification_report(val_targets, val_preds, target_names=class_names, digits=4, zero_division=0))

# ====================== 9. 保存最终模型 ======================
torch.save({
    'model_state_dict': model.state_dict(),
    'best_val_acc': best_val_acc,
    'class_to_idx': train_dataset.class_to_idx
}, os.path.join(DATASET_ROOT, "last_ethnicity_model_v2.pth"))

# 打印最终信息
print("\n========== 训练完成 ==========")
print(f"最佳模型路径: {os.path.join(DATASET_ROOT, 'best_ethnicity_model_v2.pth')}")
print(f"最佳验证集准确率: {best_val_acc:.2f}% (第{best_epoch}轮)")
print(f"最后一轮模型路径: {os.path.join(DATASET_ROOT, 'last_ethnicity_model_v2.pth')}")

# 数据分布统计
print(f"\n训练数据分布:")
train_class_counts = {0: 0, 1: 0, 2: 0}
for _, label in train_dataset:
    train_class_counts[label] += 1
for idx, count in train_class_counts.items():
    print(f"  {['回族', '藏族', '其他民族'][idx]}: {count} 张 ({count / len(train_dataset) * 100:.1f}%)")

print(f"\n验证数据分布:")
val_class_counts = {0: 0, 1: 0, 2: 0}
for _, label in val_dataset:
    val_class_counts[label] += 1
for idx, count in val_class_counts.items():
    print(f"  {['回族', '藏族', '其他民族'][idx]}: {count} 张 ({count / len(val_dataset) * 100:.1f}%)")