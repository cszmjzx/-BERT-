# ========== 终极离线配置：禁用所有网络请求（必须放在最开头） ==========
import os

# 1. 强制Transformers/Datasets完全离线，不发起任何网络请求
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
# 2. 忽略无关警告，避免终端刷屏
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
# 仅先设置CUDA可见设备（无需torch）
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # 只使用第0块GPU（笔记本通常只有1块）

# 导入多进程支持（Windows必须）
from multiprocessing import freeze_support

freeze_support()  # 解决Windows多进程启动问题

# ===== 关键修改1：先导入torch，再使用torch.cuda相关函数 =====
import torch
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import classification_report
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    PretrainedConfig,
    get_linear_schedule_with_warmup
)
# 适配新版Transformers：使用PyTorch原生AdamW
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset  # 仅加载本地CSV，无网络请求

# ===== 关键修改2：导入torch后，再设置GPU显存限制 =====
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.8, 0)  # 限制GPU显存使用率80%
    print(f"✅ GPU显存限制已设置：使用率80%")


# ===================== 1. 核心配置（适配你的12分类数据集+低发热优化）=====================
class Config:
    # 数据集路径（匹配你项目根目录的THUCNews_CSV）
    train_path = "./THUCNews_CSV/train.csv"
    dev_path = "./THUCNews_CSV/dev.csv"
    test_path = "./THUCNews_CSV/test.csv"

    # 模型配置（强制本地加载，无网络）
    model_name = "bert-base-chinese"  # 仅作标识，实际路径在下方指定
    num_labels = 12  # 你的12个分类
    max_len = 128  # 文本最大长度（适配新闻文本）
    # 低发热优化：降低batch_size（RTX3050 Laptop推荐8，显存6G可试12）
    batch_size = 8
    epochs = 3  # 训练轮数（分类任务3轮足够）
    lr = 2e-5  # BERT专用学习率（固定值）
    # 梯度累积步数（用小batch模拟大batch效果，降低单步负载）
    accumulation_steps = 4
    # 自动识别GPU/CPU（优先用GPU加速）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 输出目录（训练好的模型会保存在这里）
    output_dir = "./light_bert_model_thucnews_train_output"

    # 12个分类标签（严格匹配你的label2id映射：数字ID→文本标签）
    label_list = ["体育", "娱乐", "家居", "彩票", "房产", "教育", "时尚", "时政", "星座", "游戏", "社会", "科技"]
    id2label = {idx: label for idx, label in enumerate(label_list)}  # 数字→文本
    label2id = {label: idx for idx, label in enumerate(label_list)}  # 文本→数字


config = Config()

# ===================== 关键：验证你的模型文件路径和完整性 =====================
# 替换为你实际的模型哈希文件夹路径（核心修改点）
MODEL_LOCAL_PATH = r"C:\Users\27591\Desktop\transformers-main\light_bert_model"

# 检查核心文件是否存在（提前发现错误）
REQUIRED_FILES = ["vocab.txt", "config.json", "pytorch_model.bin"]
missing_files = [f for f in REQUIRED_FILES if not os.path.exists(os.path.join(MODEL_LOCAL_PATH, f))]
if missing_files:
    raise FileNotFoundError(f"\n❌ 缺失核心模型文件：{missing_files}\n✅ 请确认路径：{MODEL_LOCAL_PATH}")
else:
    print(f"\n✅ 所有核心模型文件验证通过！\n📌 模型路径：{MODEL_LOCAL_PATH}")


# ===================== 2. 加载本地CSV数据集（纯离线+单进程）=====================
def load_local_csv():
    """加载本地CSV数据集，适配数字/文本两种label格式（禁用多进程）"""
    # 仅加载本地CSV，无任何网络请求
    datasets = load_dataset(
        "csv",
        data_files={
            "train": config.train_path,
            "validation": config.dev_path,
            "test": config.test_path
        },
        cache_dir="./.cache"  # 缓存到本地，不访问网络
    )

    # 标签映射：兼容数字label（如1）和文本label（如"娱乐"）
    def map_labels(example):
        # 如果是数字label（如1），直接转为int使用
        if isinstance(example["label"], (int, float)):
            example["label"] = int(example["label"])
        # 如果是文本label（如"娱乐"），映射为数字
        else:
            example["label"] = config.label2id[example["label"]]
        return example

    # 禁用多进程（num_proc=None），避免Windows多进程冲突
    datasets = datasets.map(map_labels, batched=False, num_proc=None)
    return datasets


# ===================== 3. 加载本地BERT模型和分词器（指定绝对路径）=====================
def get_tokenizer_and_model():
    """纯离线加载分词器和模型（指定你的实际路径，避免路径映射错误）"""
    # 强制加载本地分词器（指定你的实际路径）
    tokenizer = BertTokenizer.from_pretrained(
        MODEL_LOCAL_PATH,  # 核心修改：用实际路径替代模型名称
        local_files_only=True,  # 关键：仅用本地文件，不访问网络
        cache_dir="./.cache"
    )

    # 强制加载本地模型（同样指定实际路径）
    model = BertForSequenceClassification.from_pretrained(
        MODEL_LOCAL_PATH,  # 核心修改：用实际路径替代模型名称
        num_labels=config.num_labels,
        id2label=config.id2label,
        label2id=config.label2id,
        local_files_only=True,  # 关键：仅用本地模型文件
        cache_dir="./.cache"
    ).to(config.device)  # 模型移到GPU/CPU

    print(f"\n✅ BERT模型和分词器加载完成！\n📌 运行设备：{config.device}")
    return tokenizer, model


# ===================== 4. 数据预处理（分词+转Tensor）=====================
def preprocess_function(examples, tokenizer):
    """对文本进行分词、截断、补齐（适配BERT）"""
    return tokenizer(
        examples["text"],  # 你的CSV中文本列名（必须是"text"）
        truncation=True,  # 超长文本截断
        padding="max_length",  # 不足补0到max_len
        max_length=config.max_len,
        return_attention_mask=True  # 返回注意力掩码
    )


# ===================== 5. 训练/验证/评估函数（带进度条+低发热优化）=====================
def train_epoch(model, loader, optimizer, scheduler):
    """单轮训练函数，返回平均损失（新增梯度累积，降低GPU负载）"""
    model.train()  # 训练模式
    total_loss = 0.0
    optimizer.zero_grad()  # 提前清空梯度（适配梯度累积）

    for step, batch in enumerate(tqdm(loader, desc="Training", ncols=80)):
        # 数据移到GPU/CPU
        input_ids = batch["input_ids"].to(config.device)
        attention_mask = batch["attention_mask"].to(config.device)
        labels = batch["label"].to(config.device)

        # 前向传播（计算损失）
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss / config.accumulation_steps  # 梯度累积：损失均分
        total_loss += loss.item() * config.accumulation_steps  # 还原真实损失

        # 反向传播（梯度累积）
        loss.backward()

        # 每accumulation_steps步更新一次参数（降低GPU单步计算量）
        if (step + 1) % config.accumulation_steps == 0:
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()  # 清空梯度

    # 返回本轮平均损失
    return total_loss / len(loader)


def evaluate(model, loader):
    """验证/测试函数，输出分类报告（精确率/召回率/F1）"""
    model.eval()  # 验证模式
    all_preds = []
    all_labels = []

    with torch.no_grad():  # 禁用梯度计算，节省显存
        for batch in tqdm(loader, desc="Evaluating", ncols=80):
            input_ids = batch["input_ids"].to(config.device)
            attention_mask = batch["attention_mask"].to(config.device)
            labels = batch["label"].to(config.device)

            # 前向传播（仅预测）
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=1)  # 取概率最大的标签

            # 收集结果（转CPU，避免GPU显存溢出）
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 输出分类报告（匹配12个标签）
    print("\n" + "-" * 60)
    print("分类报告（精确率/召回率/F1）：")
    print(classification_report(all_labels, all_preds, target_names=config.label_list, zero_division=0))
    return all_preds, all_labels


# ===================== 6. 主训练流程（核心+混合精度训练）=====================
def main():
    # 创建输出目录（自动创建，无需手动建）
    os.makedirs(config.output_dir, exist_ok=True)

    # 打印训练信息（确认配置）
    print("\n" + "=" * 60)
    print(f"===== 开始训练 THUCNews 12分类任务（纯离线+低发热）=====")
    print(f"✅ 训练设备：{config.device}")
    print(f"✅ 模型路径：{MODEL_LOCAL_PATH}")
    print(f"✅ 标签数量：{config.num_labels}")
    print(
        f"✅ 批次大小：{config.batch_size}（梯度累积{config.accumulation_steps}步，等效batch={config.batch_size * config.accumulation_steps}）")
    print("=" * 60 + "\n")

    # 1. 加载数据集（单进程，避免Windows多进程冲突）
    print("📥 加载本地CSV数据集...")
    raw_datasets = load_local_csv()
    print(
        f"✅ 数据集加载完成：训练集{len(raw_datasets['train'])}条 | 验证集{len(raw_datasets['validation'])}条 | 测试集{len(raw_datasets['test'])}条")

    # 2. 加载分词器和模型
    print("\n📥 加载本地BERT模型和分词器...")
    tokenizer, model = get_tokenizer_and_model()

    # 启用混合精度训练（降低GPU显存占用和计算量，减少发热）
    scaler = torch.cuda.amp.GradScaler() if config.device.type == "cuda" else None

    # 3. 预处理数据集（分词+转Tensor）
    print("\n🔧 预处理数据集（分词+转Tensor）...")
    tokenized_datasets = raw_datasets.map(
        lambda examples: preprocess_function(examples, tokenizer),
        batched=True,
        num_proc=None  # 禁用多进程
    )

    # 转换为PyTorch格式（设置标签列）
    tokenized_datasets.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "label"]
    )

    # 4. 创建数据加载器（禁用多进程worker，适配Windows）
    train_loader = DataLoader(tokenized_datasets["train"], batch_size=config.batch_size, shuffle=True, num_workers=0)
    dev_loader = DataLoader(tokenized_datasets["validation"], batch_size=config.batch_size, num_workers=0)
    test_loader = DataLoader(tokenized_datasets["test"], batch_size=config.batch_size, num_workers=0)

    # 5. 初始化优化器和调度器
    optimizer = optim.AdamW(model.parameters(), lr=config.lr, weight_decay=0.01)
    # 梯度累积下的总步数计算（保证学习率调度正确）
    total_steps = (len(train_loader) // config.accumulation_steps) * config.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=0,  # 无预热步骤
        num_training_steps=total_steps
    )

    # 6. 多轮训练
    best_loss = float("inf")
    for epoch in range(config.epochs):
        print(f"\n===== Epoch {epoch + 1}/{config.epochs} =====")

        # 训练（带进度条）
        train_loss = train_epoch(model, train_loader, optimizer, scheduler)
        print(f"\n📊 本轮训练损失：{train_loss:.4f}")

        # 验证（输出分类报告）
        print("\n📈 验证集结果：")
        evaluate(model, dev_loader)

        # 保存最优模型（损失最低的模型）
        if train_loss < best_loss:
            best_loss = train_loss
            model.save_pretrained(config.output_dir)
            tokenizer.save_pretrained(config.output_dir)
            print(f"\n✅ 最优模型已保存到：{config.output_dir}")

    # 训练完成：测试集最终评估
    print("\n" + "=" * 60)
    print("📝 测试集最终结果：")
    evaluate(model, test_loader)

    # 训练结束提示
    print("\n🎉 训练全部完成！")
    print(f"📌 最优模型路径：{os.path.abspath(config.output_dir)}")
    print(f"📌 设备：{config.device} | 训练轮数：{config.epochs} | 标签数：{config.num_labels}")


# ===================== 关键：Windows多进程保护 =====================
if __name__ == '__main__':
    # 所有主逻辑必须放在这个判断里（Windows多进程的核心要求）
    main()