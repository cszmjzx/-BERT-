

# ====================== 第一步：安装依赖（首次运行需执行） ======================
# pip install torch transformers scikit-learn pandas numpy matplotlib seaborn psutil openpyxl tqdm

# ====================== 第二步：导入所有所需库 ======================
import torch
import time
import psutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm  # 进度条
from transformers import AutoTokenizer, AutoModelForSequenceClassification, logging
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 禁用transformers冗余警告
logging.set_verbosity_error()

# ====================== 第三步：核心配置（仅需修改这部分！） ======================
# 1. 模型配置：替换为你的原生BERT和华为轻量化BERT路径/标识
model_configs = {
    "原生BERT": r"C:\Users\27591\Desktop\transformers-main\thucnews_train_output",  # 替换为你的原生BERT本地路径/HuggingFace标识
    "华为轻量化BERT": r"C:\Users\27591\Desktop\transformers-main\light_bert_model_thucnews_train_output"  # 替换为你的华为轻量化BERT路径
}

# 2. 12类标签映射（无需修改）
label_mapping = {
    "体育": 0,
    "娱乐": 1,
    "家居": 2,
    "彩票": 3,
    "房产": 4,
    "教育": 5,
    "时尚": 6,
    "时政": 7,
    "星座": 8,
    "游戏": 9,
    "社会": 10,
    "科技": 11
}

# 3. CSV文件配置：替换为你的测试集CSV路径 + 对应列名
csv_path = "THUCNews_CSV/train.csv"  # 替换为真实CSV路径
text_column = "text"  # CSV中存储新闻文本的列名
label_column = "label"  # CSV中存储标签（0-11）的列名

# 4. 关键配置（必须设为512，BERT硬限制）
num_labels = 12
max_length = 512  # 强制改为512，不能更大！
device = "cuda" if torch.cuda.is_available() else "cpu"
batch_size = 64 # 批量推理大小（GPU显存够的话可设64/128，不够就设16）
repeat_times = 100  # 测试推理速度的重复次数
sample_ratio = 0.2  # 测试阶段可设0.1（用10%数据），正式运行设1.0


# ====================== 第四步：定义工具函数 ======================
def load_test_data(csv_path, text_col, label_col, sample_ratio=1.0):
    """加载CSV测试集，支持抽样，返回文本列表和标签列表"""
    try:
        df = pd.read_csv(csv_path)
        # 检查列名
        if text_col not in df.columns or label_col not in df.columns:
            raise ValueError(f"CSV缺少列：{text_col} 或 {label_col}")
        # 去除空值
        df = df.dropna(subset=[text_col, label_col])
        # 抽样（加快测试）
        if sample_ratio < 1.0:
            df = df.sample(frac=sample_ratio, random_state=42)
        # 校验标签
        df[label_col] = df[label_col].astype(int)
        df = df[df[label_col].isin(label_mapping.values())]

        # 文本长度校验（仅提示，不处理）
        temp_tokenizer = AutoTokenizer.from_pretrained(list(model_configs.values())[0])
        df["token_length"] = df[text_col].apply(lambda x: len(temp_tokenizer.encode(x, add_special_tokens=True)))
        long_text_count = len(df[df["token_length"] > max_length])
        if long_text_count > 0:
            print(f"⚠️ 发现 {long_text_count} 条文本token长度超过{max_length}，将强制截断到{max_length}")

        # 提取数据
        test_texts = df[text_col].tolist()
        test_labels = df[label_col].tolist()
        print(f"✅ 成功加载测试集：共{len(test_texts)}条数据（抽样比例{sample_ratio}）")
        return test_texts, test_labels
    except Exception as e:
        print(f"❌ 加载测试集失败：{str(e)}")
        exit()


def batch_evaluate_model(model_name, model_path, test_texts, test_labels, batch_size=32):
    """批量评估模型（适配大数据量），返回指标字典和预测标签"""
    print(f"\n正在评估 {model_name}（批量大小{batch_size}）...")
    # 加载分词器和模型
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=num_labels
    ).to(device)
    model.eval()

    # 批量推理
    pred_labels = []
    # 分批次处理
    total_batches = len(test_texts) // batch_size + 1
    with torch.no_grad():
        for batch_idx in tqdm(range(total_batches), desc=f"{model_name} 推理中"):
            # 取当前批次文本
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, len(test_texts))
            batch_texts = test_texts[start_idx:end_idx]
            if not batch_texts:
                break

            # 批量编码（强制截断到512）
            inputs = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding="max_length",
                truncation="only_first",  # 显式截断策略
                max_length=max_length,
                add_special_tokens=True,
                return_overflowing_tokens=False
            ).to(device)

            # 推理
            outputs = model(**inputs)
            preds = torch.argmax(outputs.logits, dim=1).cpu().numpy().tolist()
            pred_labels.extend(preds)

            # 清理显存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # 计算多分类指标（宏平均）
    metrics = {
        "模型名称": model_name,
        "准确率(Accuracy)": round(accuracy_score(test_labels, pred_labels), 4),
        "精确率(Precision)": round(precision_score(test_labels, pred_labels, average="macro"), 4),
        "召回率(Recall)": round(recall_score(test_labels, pred_labels, average="macro"), 4),
        "F1值(F1-Score)": round(f1_score(test_labels, pred_labels, average="macro"), 4)
    }
    print(f"{model_name} 评估完成：准确率={metrics['准确率(Accuracy)']}")
    return metrics, pred_labels


def count_parameters(model):
    """统计模型参数量（单位：M）"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "总参数量(M)": round(total_params / 1e6, 2),
        "可训练参数量(M)": round(trainable_params / 1e6, 2)
    }


def get_gpu_memory():
    """获取GPU显存占用（单位：GB）"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        return {"显存占用(GB)": round(allocated, 2), "显存预留(GB)": round(reserved, 2)}
    else:
        return {"显存占用(GB)": 0.0, "显存预留(GB)": 0.0}


def test_inference_speed(model_name, model_path):
    """测试模型推理速度（条/秒）"""
    print(f"\n正在测试 {model_name} 推理速度...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, num_labels=num_labels
    ).to(device)
    model.eval()

    # 测试文本
    test_text = "CBA常规赛：广东队108-95击败辽宁队，易建联砍下25分"
    # 预热
    with torch.no_grad():
        for _ in range(10):
            inputs = tokenizer(
                test_text, return_tensors="pt", padding="max_length",
                truncation=True, max_length=max_length
            ).to(device)
            model(**inputs)

    # 正式测试
    start_time = time.time()
    with torch.no_grad():
        for _ in range(repeat_times):
            inputs = tokenizer(
                test_text, return_tensors="pt", padding="max_length",
                truncation=True, max_length=max_length
            ).to(device)
            model(**inputs)
    end_time = time.time()
    speed = repeat_times / (end_time - start_time)

    # 统计资源
    param_metrics = count_parameters(model)
    memory_metrics = get_gpu_memory()
    resource_metrics = {
        "模型名称": model_name,
        **param_metrics,
        **memory_metrics,
        "推理速度(条/秒)": round(speed, 2)
    }

    # 清理显存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"{model_name} 速度测试完成：{resource_metrics['推理速度(条/秒)']} 条/秒")
    return resource_metrics


def plot_results(df_combined):
    """生成可视化图表"""
    print("\n正在生成可视化图表...")
    plt.rcParams["font.sans-serif"] = ["SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    width = 0.35

    # 1. 分类指标对比图
    fig, ax = plt.subplots(figsize=(10, 6))
    metrics_to_plot = ["准确率(Accuracy)", "精确率(Precision)", "召回率(Recall)", "F1值(F1-Score)"]
    x = np.arange(len(metrics_to_plot))
    model1_vals = df_combined[df_combined["模型名称"] == "原生BERT"][metrics_to_plot].values[0]
    model2_vals = df_combined[df_combined["模型名称"] == "华为轻量化BERT"][metrics_to_plot].values[0]

    ax.bar(x - width / 2, model1_vals, width, label="原生BERT", color="#1f77b4")
    ax.bar(x + width / 2, model2_vals, width, label="华为轻量化BERT", color="#ff7f0e")
    ax.set_xlabel("评估指标", fontsize=12)
    ax.set_ylabel("数值", fontsize=12)
    ax.set_title("原生BERT vs 华为轻量化BERT 分类指标对比", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_to_plot)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig("分类指标对比图.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 2. 资源消耗对比图
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    # 参数量对比
    params_metrics = ["总参数量(M)", "可训练参数量(M)"]
    model1_params = df_combined[df_combined["模型名称"] == "原生BERT"][params_metrics].values[0]
    model2_params = df_combined[df_combined["模型名称"] == "华为轻量化BERT"][params_metrics].values[0]
    x_params = np.arange(len(params_metrics))
    axes[0].bar(x_params - width / 2, model1_params, width, label="原生BERT", color="#1f77b4")
    axes[0].bar(x_params + width / 2, model2_params, width, label="华为轻量化BERT", color="#ff7f0e")
    axes[0].set_xlabel("参数量类型", fontsize=12)
    axes[0].set_ylabel("数量（M）", fontsize=12)
    axes[0].set_title("参数量对比", fontsize=14)
    axes[0].set_xticks(x_params)
    axes[0].set_xticklabels(params_metrics)
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.7)

    # 速度+显存对比
    speed_memory = ["推理速度(条/秒)", "显存占用(GB)"]
    model1_sm = df_combined[df_combined["模型名称"] == "原生BERT"][speed_memory].values[0]
    model2_sm = df_combined[df_combined["模型名称"] == "华为轻量化BERT"][speed_memory].values[0]
    x_sm = np.arange(len(speed_memory))
    axes[1].bar(x_sm - width / 2, model1_sm, width, label="原生BERT", color="#1f77b4")
    axes[1].bar(x_sm + width / 2, model2_sm, width, label="华为轻量化BERT", color="#ff7f0e")
    axes[1].set_xlabel("资源指标", fontsize=12)
    axes[1].set_ylabel("数值", fontsize=12)
    axes[1].set_title("推理速度&显存占用对比", fontsize=14)
    axes[1].set_xticks(x_sm)
    axes[1].set_xticklabels(speed_memory)
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.7)

    plt.tight_layout()
    plt.savefig("资源消耗对比图.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("✅ 可视化图表已保存")


def analyze_wrong_cases(test_texts, test_labels, all_preds):
    """分析错误案例"""
    print("\n=== 华为轻量化BERT错误案例分析 ===")
    true_labels = test_labels
    pred_huawei = all_preds["华为轻量化BERT"]
    pred_bert = all_preds["原生BERT"]

    wrong_cases = []
    for i, (text, true, pred) in enumerate(zip(test_texts, true_labels, pred_huawei)):
        if true != pred:
            label_name = [k for k, v in label_mapping.items() if v == true][0]
            pred_name = [k for k, v in label_mapping.items() if v == pred][0]
            bert_pred_name = [k for k, v in label_mapping.items() if v == pred_bert[i]][0]
            wrong_cases.append({
                "文本": text[:100] + "..." if len(text) > 100 else text,
                "真实类别": label_name,
                "华为模型预测类别": pred_name,
                "原生BERT预测类别": bert_pred_name
            })

    if wrong_cases:
        print(f"共发现 {len(wrong_cases)} 个错误案例（前10个）：")
        for idx, case in enumerate(wrong_cases[:10], 1):
            print(f"\n错误案例{idx}:")
            for k, v in case.items():
                print(f"  {k}: {v}")
    else:
        print("华为轻量化BERT在测试集上无错误案例")

    # 错误类别分布
    wrong_label_count = {}
    for case in wrong_cases:
        true_label = case["真实类别"]
        wrong_label_count[true_label] = wrong_label_count.get(true_label, 0) + 1
    print("\n错误类别分布：")
    for label, count in sorted(wrong_label_count.items(), key=lambda x: x[1], reverse=True):
        print(f"  {label}: {count} 个错误")


# ====================== 第五步：主执行流程 ======================
if __name__ == "__main__":
    # 1. 加载测试数据（支持抽样）
    test_texts, test_labels = load_test_data(csv_path, text_column, label_column, sample_ratio)

    # 2. 批量评估分类指标
    all_metrics = []
    all_preds = {}
    for name, path in model_configs.items():
        metrics, preds = batch_evaluate_model(name, path, test_texts, test_labels, batch_size)
        all_metrics.append(metrics)
        all_preds[name] = preds

    # 3. 测试资源消耗
    resource_metrics = []
    for name, path in model_configs.items():
        res_metrics = test_inference_speed(name, path)
        resource_metrics.append(res_metrics)

    # 4. 合并指标并导出Excel
    df_classification = pd.DataFrame(all_metrics)
    df_resource = pd.DataFrame(resource_metrics)
    df_combined = pd.merge(df_classification, df_resource, on="模型名称")
    df_combined.to_excel("模型对比结果.xlsx", index=False)
    print("\n=== 完整量化对比表格 ===")
    print(df_combined)
    print(f"\n✅ 对比表格已保存为：模型对比结果.xlsx")

    # 5. 生成可视化图表
    plot_results(df_combined)

    # 6. 错误案例分析
    analyze_wrong_cases(test_texts, test_labels, all_preds)

    print("\n🎉 所有分析完成！生成的文件：")
    print("  1. 模型对比结果.xlsx（量化对比表格）")
    print("  2. 分类指标对比图.png（分类指标可视化）")
    print("  3. 资源消耗对比图.png（资源指标可视化）")