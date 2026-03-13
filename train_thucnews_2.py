# ========== 强制离线配置（禁止网络请求） ==========
import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
os.environ["TOKENIZER_PARALLELISM"] = "false"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# Windows 多进程兼容
from multiprocessing import freeze_support

freeze_support()

# ===== 导入依赖 =====
import torch
import gc
from tqdm import tqdm
from sklearn.metrics import classification_report
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    get_linear_schedule_with_warmup
)
import torch.optim as optim
from torch.utils.data import DataLoader
from datasets import load_dataset


# ===================== 核心配置 =====================
class Config:
    # 数据集路径（保持你本地的路径）
    train_path = "./THUCNews_CSV/train.csv"
    dev_path = "./THUCNews_CSV/dev.csv"
    test_path = "./THUCNews_CSV/test.csv"

    num_labels = 12
    max_len = 256
    batch_size = 4  # 4GB显存用8，6GB显存用16
    epochs = 6
    lr = 8e-6
    accumulation_steps = 2
    weight_decay = 0.02
    warmup_ratio = 0.1
    max_grad_norm = 1.0
    patience = 2
    dropout_prob = 0.25
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_dir = "./light_bert_2jingdu_model"
    # 12分类标签
    label_list = ["体育", "娱乐", "家居", "彩票", "房产", "教育", "时尚", "时政", "星座", "游戏", "社会", "科技"]
    id2label = {idx: label for idx, label in enumerate(label_list)}
    label2id = {label: idx for idx, label in enumerate(label_list)}


config = Config()

# ===================== 模型路径（你的本地路径） =====================
MODEL_LOCAL_PATH = r"E:\transformers-main\light_bert_model"

# 验证模型文件
REQUIRED_FILES = ["vocab.txt", "config.json", "pytorch_model.bin"]
for f in REQUIRED_FILES:
    if not os.path.exists(os.path.join(MODEL_LOCAL_PATH, f)):
        raise FileNotFoundError(f"缺失模型文件：{f}")


# ===================== 早停类（防过拟合） =====================
class EarlyStopping:
    def __init__(self, patience=config.patience, verbose=True):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_loss = float('inf')
        self.early_stop = False

    def __call__(self, val_loss, model, tokenizer, save_path):
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.counter = 0
            # 官方模型，完美支持保存，无任何报错
            model.save_pretrained(save_path)
            tokenizer.save_pretrained(save_path)
            if self.verbose:
                print(f"\n✅ 最优模型已保存 | 验证损失：{val_loss:.4f}")
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                print(f"\n🔴 早停触发！验证损失连续{self.patience}轮未下降")
        return self.early_stop


# ===================== 加载数据集 =====================
def load_local_csv():
    datasets = load_dataset(
        "csv",
        data_files={"train": config.train_path, "validation": config.dev_path, "test": config.test_path},
        cache_dir="./.cache"
    )

    def map_labels(example):
        example["label"] = int(example["label"]) if isinstance(example["label"], (int, float)) else config.label2id[
            example["label"]]
        return example

    return datasets.map(map_labels)


# ===================== 【无报错】加载模型 + 加权损失 =====================
def get_tokenizer_and_model():
    # 加载分词器
    tokenizer = BertTokenizer.from_pretrained(
        MODEL_LOCAL_PATH, local_files_only=True
    )

    # 加载官方模型（忽略权重形状不匹配，彻底解决报错）
    model = BertForSequenceClassification.from_pretrained(
        MODEL_LOCAL_PATH,
        num_labels=config.num_labels,
        id2label=config.id2label,
        label2id=config.label2id,
        ignore_mismatched_sizes=True,
        local_files_only=True
    ).to(config.device)

    # 手动添加Dropout（动态修改，不触发配置报错）
    dropout = torch.nn.Dropout(config.dropout_prob)
    # 保存原始forward
    original_forward = model.forward

    # 🔥 核心优化：包装forward，加入Dropout + 加权损失（提升星座/彩票精度）
    def new_forward(input_ids=None, attention_mask=None, labels=None, **kwargs):
        outputs = original_forward(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        logits = dropout(outputs.logits)

        loss = None
        if labels is not None:
            # 加权损失：彩票权重2.5，星座权重3.0（重点优化小众类别）
            class_weights = torch.tensor([
                1.0, 1.0, 1.0, 2.5, 1.0, 1.0,
                1.0, 1.0, 3.0, 1.0, 1.0, 1.0
            ], device=config.device)
            loss_fct = torch.nn.CrossEntropyLoss(weight=class_weights)
            loss = loss_fct(logits.view(-1, config.num_labels), labels.view(-1))

        class Output: pass

        out = Output()
        out.loss = loss
        out.logits = logits
        return out

    model.forward = new_forward
    print(f"✅ 模型加载完成 | 设备：{config.device}")
    return tokenizer, model


# ===================== 数据预处理 =====================
def preprocess_function(examples, tokenizer):
    return tokenizer(
        examples["text"], truncation=True, padding="max_length",
        max_length=config.max_len, return_attention_mask=True
    )


# ===================== 训练函数 =====================
def train_epoch(model, loader, optimizer, scheduler, scaler):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()

    for step, batch in enumerate(tqdm(loader, desc="训练中", ncols=90)):
        input_ids = batch["input_ids"].to(config.device)
        attention_mask = batch["attention_mask"].to(config.device)
        labels = batch["label"].to(config.device)

        # 混合精度训练
        with torch.amp.autocast('cuda', enabled=scaler is not None):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss / config.accumulation_steps
            total_loss += loss.item() * config.accumulation_steps

        # 反向传播
        scaler.scale(loss).backward() if scaler else loss.backward()

        # 梯度累积 + 参数更新
        if (step + 1) % config.accumulation_steps == 0:
            if scaler: scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            if scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

    return total_loss / len(loader)


# ===================== 评估函数 =====================
def evaluate(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    total_val_loss = 0.0

    with torch.no_grad():
        for batch in tqdm(loader, desc="评估中", ncols=90):
            input_ids = batch["input_ids"].to(config.device)
            attention_mask = batch["attention_mask"].to(config.device)
            labels = batch["label"].to(config.device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            total_val_loss += outputs.loss.item()
            preds = torch.argmax(outputs.logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_val_loss / len(loader)
    print("\n" + "-" * 60)
    print(f"验证损失：{avg_loss:.4f}")
    print(classification_report(all_labels, all_preds, target_names=config.label_list, zero_division=0))
    return avg_loss


# ===================== 主训练流程 =====================
def main():
    os.makedirs(config.output_dir, exist_ok=True)
    print("\n" + "=" * 70)
    print("🚀 THUCNews 12分类 - 轻量化BERT 终极无报错版")
    print(f"🖥️  设备：{config.device} | 批次：{config.batch_size}")
    print("=" * 70 + "\n")

    # 1. 加载数据
    datasets = load_local_csv()
    tokenizer, model = get_tokenizer_and_model()

    # 2. 混合精度
    scaler = torch.amp.GradScaler('cuda') if config.device.type == "cuda" else None
    # 3. 数据预处理
    tokenized_ds = datasets.map(lambda x: preprocess_function(x, tokenizer), batched=True)
    tokenized_ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])

    # 4. 数据加载器
    train_loader = DataLoader(tokenized_ds["train"], batch_size=config.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(tokenized_ds["validation"], batch_size=config.batch_size, num_workers=0)
    test_loader = DataLoader(tokenized_ds["test"], batch_size=config.batch_size, num_workers=0)

    # 5. 优化器
    optimizer = optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    total_steps = (len(train_loader) // config.accumulation_steps) * config.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * config.warmup_ratio), num_training_steps=total_steps
    )

    # 6. 早停
    early_stopping = EarlyStopping()

    # 7. 开始训练
    for epoch in range(config.epochs):
        print(f"\n===== Epoch {epoch + 1}/{config.epochs} =====")
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, scaler)
        print(f"\n📊 训练损失：{train_loss:.4f}")

        val_loss = evaluate(model, val_loader)
        if early_stopping(val_loss, model, tokenizer, config.output_dir):
            break

        gc.collect()
        torch.cuda.empty_cache()

    # 8. 最终测试
    print("\n" + "=" * 60)
    print("📝 测试集最终结果")
    best_model = BertForSequenceClassification.from_pretrained(config.output_dir, local_files_only=True).to(
        config.device)
    evaluate(best_model, test_loader)

    print("\n🎉 训练全部完成！最优模型已保存至：", config.output_dir)


if __name__ == '__main__':
    main()