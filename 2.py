import torch
import gc  # 垃圾回收，确保统计准确


def check_gpu_usage():
    """查看GPU实时使用量（总/已用/剩余，单位：GB）"""
    if not torch.cuda.is_available():
        print("❌ 未使用GPU，当前为CPU模式")
        return

    # 清理缓存（确保统计的是真实使用量）
    torch.cuda.empty_cache()
    gc.collect()

    # 获取第0块GPU（笔记本通常只有1块）的属性
    gpu_prop = torch.cuda.get_device_properties(0)
    total_gpu = gpu_prop.total_memory / 1024 / 1024 / 1024  # 总显存(GB)
    used_gpu = torch.cuda.memory_allocated(0) / 1024 / 1024 / 1024  # 已用显存(GB)
    free_gpu = total_gpu - used_gpu  # 剩余显存(GB)

    # 打印详细信息
    print(f"📊 GPU使用情况（{gpu_prop.name}）：")
    print(f"   总显存：{total_gpu:.2f} GB")
    print(f"   已用显存：{used_gpu:.2f} GB")
    print(f"   剩余显存：{free_gpu:.2f} GB")
    print(f"   使用率：{used_gpu / total_gpu * 100:.1f}%")


# ========== 调用示例 ==========
# 1. 训练前查看初始显存
print("===== 训练前GPU状态 =====")
check_gpu_usage()

# 2. 加载模型后查看显存占用
# （替换成你的模型加载代码）
from transformers import BertForSequenceClassification

MODEL_LOCAL_PATH = r"E:\transformers-main\light_bert_model"
model = BertForSequenceClassification.from_pretrained(
    MODEL_LOCAL_PATH,
    local_files_only=True,
    ignore_mismatched_sizes=True
).to("cuda")

print("\n===== 加载模型后GPU状态 =====")
check_gpu_usage()

# 3. 训练批次后查看显存占用（可嵌入训练循环）
# 模拟一个训练批次（替换成你的真实batch）
batch = {
    "input_ids": torch.randint(0, 30522, (8, 256)).to("cuda"),
    "attention_mask": torch.ones((8, 256)).to("cuda"),
    "labels": torch.randint(0, 12, (8,)).to("cuda")
}
outputs = model(**batch)

print("\n===== 运行1个批次后GPU状态 =====")
check_gpu_usage()