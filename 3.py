import os
# 禁用所有不必要的验证，适配旧版本
os.environ["HF_HUB_DISABLE_VALIDATION"] = "1"
os.environ["SAFETENSORS_FAST_GPU"] = "1"

import torch
from transformers import AutoTokenizer, AutoModel, AutoConfig

# ========== 核心路径配置 ==========
model_path = r"C:\Users\27591\Desktop\transformers-main\light_bert_model"  # 你的TinyBERT原路径
new_model_path = r"C:\Users\27591\Desktop\transformers-main\tiny_bert_zh_safetensors"  # 处理后保存路径

# ========== 第一步：加载分词器（无任何报错） ==========
tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    local_files_only=True  # 仅加载本地文件，适配旧版本
)

# ========== 第二步：绕开map_location，手动加载模型到CPU（核心修正） ==========
# 1. 先加载模型配置（不加载权重，避免参数冲突）
config = AutoConfig.from_pretrained(
    model_path,
    local_files_only=True
)

# 2. 强制设置模型加载到CPU（旧版本兼容方式）
torch.cuda.is_available = lambda: False  # 临时禁用GPU，强制加载到CPU
device = torch.device("cpu")

# 3. 加载模型（弃用torch_dtype→dtype，不传递map_location）
model = AutoModel.from_pretrained(
    model_path,
    config=config,
    local_files_only=True,
    dtype=torch.float32  # 替换弃用的torch_dtype，适配新版提示
)
# 4. 手动将模型移到CPU（替代map_location的作用）
model = model.to(device)

# ========== 第三步：保存为safetensors（自动处理共享张量） ==========
model.save_pretrained(
    new_model_path,
    safe_serialization=True,  # 强制保存为安全的safetensors格式
    tokenizer=tokenizer       # 同时保存分词器，避免后续缺失
)

print(f"✅ 模型处理完成！已保存到：{new_model_path}")

# ========== 验证加载轻量化模型（最终确认） ==========
from transformers import AutoModelForSequenceClassification

# 加载处理后的模型（带分类头，适配你的12类任务）
light_model = AutoModelForSequenceClassification.from_pretrained(
    new_model_path,
    local_files_only=True,
    num_labels=12,  # THUCNews 12分类
    dtype=torch.float32
).to(device)

# 计算参数量，验证是轻量化模型（预期≈14M）
def count_params(model):
    return sum(p.numel() for p in model.parameters()) / 1e6

params = count_params(light_model)
print(f"✅ 轻量化模型加载成功！参数量：{params:.2f} M")
print(f"✅ 模型运行设备：{next(light_model.parameters()).device}（预期：cpu）")