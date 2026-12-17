import torch
from torch import optim, nn


# =============================================================================
# MiniMind Decoder Block 结构 + LoRA 旁路位置（教学图）
#
# 说明：源码用的是 RMSNorm（Root Mean Square LayerNorm），不是 BatchNorm；
#      这里按口语 "norm" 理解，图中一律标注为 RMSNorm。
#
#   hidden_states x
#        │
#        ├───────────────────────────── (残差直连) ─────────────────────────┐
#        ▼                                                                   │
#   ┌──────────────┐                                                         │
#   │ input_layernorm │  ← RMSNorm（Pre-Norm，先归一化再进注意力）            │
#   └──────┬───────┘                                                         │
#          ▼                                                                 │
#   ┌───────────────────────────────────────────┐                            │
#   │ Self-Attention                            │                            │
#   │   q_proj / k_proj / v_proj  (+ RoPE)      │  ← 方阵 Linear 挂 LoRA 旁路│
#   │   → attention → o_proj                    │  ← o_proj 也挂 LoRA 旁路    │
#   └──────┬────────────────────────────────────┘                            │
#          ▼                                                                 │
#         (+) ◄──────────────────────────────────────────────────────────────┘
#          │  x = x + attn(norm(x))
#          ├───────────────────────────── (残差直连) ─────────────────────────┐
#          ▼                                                                   │
#   ┌────────────────────┐                                                     │
#   │ post_attn_layernorm │  ← RMSNorm（Pre-Norm，先归一化再进 MLP）           │
#   └──────┬─────────────┘                                                     │
#          ▼                                                                   │
#   ┌──────────────────────────────┐                                           │
#   │ MLP (FeedForward)            │                                           │
#   │   gate_proj / up_proj        │  ← 非方阵（768→2432），本实现不挂 LoRA     │
#   │   → silu → × → down_proj     │  ← 非方阵（2432→768），本实现不挂 LoRA     │
#   └──────┬───────────────────────┘                                           │
#          ▼                                                                   │
#         (+) ◄────────────────────────────────────────────────────────────────┘
#          │  out = x + mlp(norm(x))
#          ▼
#        out
#
# LoRA 旁路细节（以单个方阵 Linear 为例，例如 q_proj: 768→768）：
#
#          x ───────► [原始 Linear W: 冻结 ✗ 不更新] ─────────┐
#          │                                                   │
#          └─► [A: 768→r 降秩] ─► [B: r→768 升秩] ─► ×scaling ─┴─► (+)
#                  可训练 ✓              可训练 ✓                 输出
#
#   即：forward = 原始线性层(x) + B(A(x)) * (alpha/rank)
#   主路 W 冻结，梯度只走 A/B 两个低秩矩阵；初始化时 B=0，旁路输出为 0，
#   训练起点与基座完全一致。
# =============================================================================


# 定义Lora网络结构
class LoRA(nn.Module):
    def __init__(self, in_features, out_features, rank, lora_alpha=None):
        super().__init__()
        self.rank = rank  # LoRA的秩（rank），控制低秩矩阵的大小
        scaling = (rank if lora_alpha is None else lora_alpha) / rank
        self.register_buffer("scaling", torch.tensor(scaling, dtype=torch.float32))
        self.A = nn.Linear(in_features, rank, bias=False)  # 低秩矩阵A
        self.B = nn.Linear(rank, out_features, bias=False)  # 低秩矩阵B
        # 矩阵A高斯初始化
        self.A.weight.data.normal_(mean=0.0, std=0.02)
        # 矩阵B全0初始化
        self.B.weight.data.zero_()

    def forward(self, x):
        # 旁路计算：x --A(降秩)--> B(升秩) --> * scaling
        # A/B 是仅有的可训练参数；原始 Linear 权重不在此处，保持冻结
        return self.B(self.A(x)) * self.scaling


def apply_lora(model, rank=16, lora_alpha=None):
    for name, module in model.named_modules():
        # 只给"方阵" Linear 注入旁路（in_features == out_features）
        # 对 q_proj / k_proj / v_proj / o_proj 这类注意力投影生效；
        # MLP 的 gate/up/down 因 in≠out 不会被注入
        if isinstance(module, nn.Linear) and module.in_features == module.out_features:
            lora = LoRA(module.in_features, module.out_features, rank=rank, lora_alpha=lora_alpha).to(model.device)
            setattr(module, "lora", lora)
            original_forward = module.forward  # 保存原始主路（冻结权重）

            # 显式绑定：monkey-patch forward，主路输出 + 旁路输出
            # layer1 = 原始 Linear.forward：权重冻结，不参与梯度更新
            # layer2 = LoRA.forward：A/B 可训练，梯度只从这里回传
            def forward_with_lora(x, layer1=original_forward, layer2=lora):
                return layer1(x) + layer2(x)

            module.forward = forward_with_lora


def load_lora(model, path):
    state_dict = torch.load(path, map_location=model.device)
    state_dict = {(k[7:] if k.startswith('module.') else k): v for k, v in state_dict.items()}

    for name, module in model.named_modules():
        if hasattr(module, 'lora'):
            lora_state = {k.replace(f'{name}.lora.', ''): v for k, v in state_dict.items() if f'{name}.lora.' in k}
            module.lora.load_state_dict(lora_state, strict=False)


def save_lora(model, path):
    raw_model = getattr(model, '_orig_mod', model)
    state_dict = {}
    for name, module in raw_model.named_modules():
        if hasattr(module, 'lora'):
            clean_name = name[7:] if name.startswith("module.") else name
            lora_state = {f'{clean_name}.lora.{k}': v.cpu().half() if k.endswith('.weight') else v.cpu().float()
                          for k, v in module.lora.state_dict().items()}
            state_dict.update(lora_state)
    torch.save(state_dict, path)


def merge_lora(model, lora_path, save_path):
    load_lora(model, lora_path)
    raw_model = getattr(model, '_orig_mod', model)
    state_dict = {k: v.cpu().half() for k, v in raw_model.state_dict().items() if '.lora.' not in k}
    for name, module in raw_model.named_modules():
        if isinstance(module, nn.Linear) and '.lora.' not in name:
            state_dict[f'{name}.weight'] = module.weight.data.clone().cpu().float()
            if hasattr(module, 'lora'):
                delta = (module.lora.B.weight.data.float() @ module.lora.A.weight.data.float()) * module.lora.scaling.float()
                state_dict[f'{name}.weight'] += delta.cpu()
            state_dict[f'{name}.weight'] = state_dict[f'{name}.weight'].half()
    torch.save(state_dict, save_path)
