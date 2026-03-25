# ComfyUI 多 GPU 模型并行

本文档说明 ComfyUI 模型并行（Model Parallelism）功能的使用方式和实现原理。

## 什么是模型并行

模型并行是指将**单个大模型的不同层**分布到多张 GPU 上。当一张 GPU 的显存不足以容纳整个模型时，可以将模型的前半部分放在 GPU:0，后半部分放在 GPU:1，从而避免 CPU offload 带来的性能损失。

与数据并行（同一模型复制到多卡处理不同 batch）不同，模型并行不需要模型能放进单张卡。

## 使用方式

### 基本用法

```bash
# 启用模型并行，自动使用所有可用 GPU
python main.py --multi-gpu
```

### 指定 GPU

```bash
# 只使用 GPU 0 和 GPU 1
python main.py --multi-gpu --gpu-devices 0,1

# 使用 GPU 0、2、3（跳过 GPU 1）
python main.py --multi-gpu --gpu-devices 0,2,3
```

### 与其他参数组合

```bash
# 模型并行 + fp16 精度
python main.py --multi-gpu --fp16-unet

# 模型并行 + lowvram（部分层仍然 offload 到 CPU）
python main.py --multi-gpu --lowvram
```

### 参数说明

| 参数 | 说明 |
|------|------|
| `--multi-gpu` | 启用模型并行，将扩散模型的层分布到多张 GPU |
| `--gpu-devices` | 指定参与并行的 GPU 编号，逗号分隔（默认使用全部 GPU） |

### 注意事项

- 该功能仅在有 2 张及以上 CUDA GPU 时生效
- `--multi-gpu` 与 `--cuda-device` 互斥：`--cuda-device` 会隐藏其他 GPU
- 不使用 `--multi-gpu` 时，行为与原版完全一致
- 当前仅支持推理，不支持训练

## 实现原理

### 架构概览

```
┌──────────────────────────────────────────────────────┐
│                    cli_args.py                        │
│              --multi-gpu / --gpu-devices              │
└──────────────┬───────────────────────────────────────┘
               │
               ▼
┌──────────────────────────────────────────────────────┐
│               model_management.py                     │
│  LoadedModel.model_load() 初始化 device_map           │
│  load_models_gpu() 多设备内存预算                      │
└──────────────┬───────────────────────────────────────┘
               │
               ▼
┌──────────────────────────────────────────────────────┐
│                model_parallel.py (新文件)              │
│  generate_device_map() → 层到设备的映射                │
│  install_activation_hooks() → 设备边界张量传输         │
└──────────────┬───────────────────────────────────────┘
               │
               ▼
┌──────────────────────────────────────────────────────┐
│                 model_patcher.py                      │
│  ModelPatcher.load() 按 device_map 加载各模块到对应GPU │
│  unpatch_model() 清理 hooks                           │
└──────────────────────────────────────────────────────┘
```

### 核心文件

| 文件 | 角色 |
|------|------|
| `comfy/model_parallel.py` | 新增，所有模型并行逻辑 |
| `comfy/cli_args.py` | 新增 `--multi-gpu` 和 `--gpu-devices` 参数 |
| `comfy/model_patcher.py` | 修改，支持按 device_map 加载模块 |
| `comfy/model_management.py` | 修改，多设备内存管理和 device_map 初始化 |
| `comfy/ops.py` | 修改，GPU→GPU 跨设备 cast 保护 |

### 三个关键机制

#### 1. Device Map 生成

`model_parallel.generate_device_map()` 自动检测模型架构并生成层→设备映射：

**Flux 模型**（`double_blocks` + `single_blocks`）：
```
double_blocks.0 ~ 9   → cuda:0
double_blocks.10 ~ 18 → cuda:1
single_blocks.0 ~ 18  → cuda:0
single_blocks.19 ~ 37 → cuda:1
```
纯顺序结构，按块数均分。

**UNet 模型**（SD 1.x / SDXL）：
```
input_blocks.0 ~ 5   + output_blocks.6 ~ 11  → cuda:0
input_blocks.6 ~ 11  + output_blocks.0 ~ 5   → cuda:1
middle_block                                  → cuda:1
```
UNet 有 skip connection：`input_blocks[i]` 的输出需要与 `output_blocks[N-1-i]` 拼接。为避免跨 GPU 拼接，采用**镜像配对**策略：配对的 input/output block 始终在同一张 GPU 上。

**MMDiT 模型**（SD3）：
```
joint_blocks.0 ~ 13   → cuda:0
joint_blocks.14 ~ 27  → cuda:1
```
与 Flux 相同的顺序分割。

**通用回退**：按子模块内存大小加权分配。

Embedding 层、最终输出层等非重复模块始终分配到 `cuda:0`。

#### 2. 激活张量自动传输（Activation Hooks）

模型的 forward 是一条顺序链：block 0 → block 1 → ... → block N。当 block i 在 `cuda:0`、block i+1 在 `cuda:1` 时，block i 的输出张量需要移动到 `cuda:1`。

实现方式：在设备边界的模块上注册 PyTorch `register_forward_pre_hook`：

```python
def _make_device_transfer_hook(target_device):
    def hook(module, args, kwargs):
        # 递归地把所有输入张量移到目标设备
        new_args = _move_to_device(args, target_device)
        new_kwargs = _move_to_device(kwargs, target_device)
        return new_args, new_kwargs
    return hook
```

这种方式**架构无关**——不需要修改任何模型的 `forward()` 方法。hook 使用 `non_blocking=True` 进行异步传输。

`_move_to_device` 递归处理 tuple、list、dict 嵌套结构，确保 Flux 的 `img`、`txt`、`vec`、`pe` 等多个张量参数都能正确转移。

#### 3. 权重加载到指定设备

`ModelPatcher.load()` 原来将所有模块加载到单一 `device_to`。修改后：

```python
# 原来
self.patch_weight_to_device(key, device_to=device_to)
m.to(device_to)

# 现在
module_device = get_device_for_module(self.device_map, n) or device_to
self.patch_weight_to_device(key, device_to=module_device)
m.to(module_device)
```

对于 lowvram 模块（权重留在 CPU，forward 时动态 cast），现有的 `comfy_cast_weights` 机制已经通过 `input.device` 判断目标设备，activation hook 保证了 input 在正确的 GPU 上，因此 lowvram 模块自动适配多 GPU。

### 数据流示例（Flux，2 GPU）

```
输入张量 x 在 cuda:0

[cuda:0] img_in → time_in → txt_in → pe_embedder
                ↓
[cuda:0] double_blocks.0 ~ 9     (img, txt 在 cuda:0)
                ↓
         ── activation hook: 移动到 cuda:1 ──
                ↓
[cuda:1] double_blocks.10 ~ 18   (img, txt 在 cuda:1)
                ↓
[cuda:1] torch.cat((txt, img))
                ↓
         ── activation hook: 移动到 cuda:0 ──
                ↓
[cuda:0] single_blocks.0 ~ 18
                ↓
         ── activation hook: 移动到 cuda:1 ──
                ↓
[cuda:1] single_blocks.19 ~ 37
                ↓
[cuda:1] final_layer → 输出
```

### ControlNet 兼容

ControlNet 在特定 block 位置注入张量（`h += control_tensor`）。这些操作发生在模块 forward 之外，activation hook 无法拦截。解决方式：在 `apply_control`（UNet）和 Flux/MMDiT 的 control 应用点添加设备对齐：

```python
if add.device != h.device:
    add = add.to(h.device)
h += add
```

### ops.py 跨 GPU 保护

`cast_bias_weight()` 中的 vbar 优化路径（AIMDO 内存映射）不支持跨 GPU 传输。当检测到权重和目标设备是不同 GPU 时，自动回退到标准 cast 路径：

```python
if hasattr(s, "_v"):
    if (s.weight.device != device
        and not is_device_cpu(s.weight.device)
        and not is_device_cpu(device)):
        pass  # 跨 GPU，跳过 vbar，使用标准路径
    else:
        return cast_bias_weight_with_vbar(...)
```

### 内存管理

`load_models_gpu()` 的内存预算已扩展为多设备感知：

- 从 device_map 计算每张 GPU 上的模型内存需求
- 分别在每张 GPU 上释放足够空间
- lowvram 预算使用所有目标 GPU 的空闲显存之和

### 限制

- **仅推理**：不支持训练场景的梯度同步
- **仅 CUDA**：不支持 MPS、DirectML 等其他加速器
- **PCIe 带宽**：无 NVLink 时 GPU 间传输走 PCIe，可能成为瓶颈
- **自定义节点**：使用 `get_torch_device()` 创建张量的自定义节点可能需要适配
