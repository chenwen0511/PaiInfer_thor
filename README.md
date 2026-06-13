# PaiInfer — π0.5 on NVIDIA Thor

在 NVIDIA Thor (ARM64, CUDA 13) 上部署 Physical Intelligence 的 **π0.5 (Pi0.5)** VLA 模型。

部署流程基于 [Jetson AI Lab 官方 `openpi_on_thor` 补丁](https://www.jetson-ai-lab.com/code-samples/openpi_on_thor/download.sh)。**Thor 上的 GPU 推理走 PyTorch / TensorRT**，不是 JAX GPU。

## 当前环境（已验证）

| 项目 | 值 |
|------|-----|
| 工作目录 | `/home/nvidia/stephen/01-code/PaiInfer` |
| 容器镜像 | `openpi-pi0.5:latest` |
| 运行中容器 | `5f9c9a56d087`（`friendly_montalcini`） |
| 容器内工作路径 | `/workspace/stephen/01-code/PaiInfer` |
| 权重目录 | `/home/nvidia/stephen/02-weight/pi05_libero` |
| GPU | `NVIDIA Thor`，`torch.cuda.is_available() == True` |
| PyTorch 稳态延迟 | **~136 ms**（模型）/ **~144 ms**（端到端），见 §7 |
| PyTorch 稳态显存 | **~7.5 GB**（`torch.cuda.memory_allocated`），见 §7 |
| TensorRT 稳态延迟 | **~85 ms**（模型）/ **~90 ms**（端到端），见 §8 |
| TensorRT 稳态显存 | **~4228 MiB**（`nvidia-smi` 进程显存），GPU-Util **~98%**，见 §8 |

## 仓库结构

```
PaiInfer/
├── openpi/              # OpenPi 官方源码（子模块）
├── openpi_on_thor/      # Jetson Thor 官方部署补丁
└── infer.log            # 最近一次推理日志
```

> `openpi_on_thor/` 应以官方 `download.sh` 下载结果为准；`PaiInfer/openpi_on_thor/` 为本地副本。

---

## 1. Thor 性能模式

```bash
sudo nvpmodel -m 0
sudo jetson_clocks
sudo sh -c 'echo on > /sys/bus/pci/devices/0000:01:00.0/power/control'
```

---

## 2. 准备源码

```bash
cd /home/nvidia/stephen/01-code/PaiInfer/openpi
git checkout 175f89c3
```

下载官方 Thor 补丁（建议在 `openpi/` 内执行后，同步到 `PaiInfer/openpi_on_thor/`）：

```bash
cd /home/nvidia/stephen/01-code/PaiInfer/openpi
wget -qO- https://www.jetson-ai-lab.com/code-samples/openpi_on_thor/download.sh | bash
```

补丁包含：`thor.Dockerfile`、`pyproject.toml`、`pi05_inference.py`、`pytorch_to_onnx.py`、`build_engine.sh` 等。

**不要**自行修改 `thor.Dockerfile` 中的 JAX 版本或 pip 源。

---

## 3. 构建 Docker 镜像

在 **PaiInfer 根目录**构建（本仓库将 `openpi_on_thor/` 放在根目录）：

```bash
cd /home/nvidia/stephen/01-code/PaiInfer

# 国内拉取 NGC 基础镜像更快，可传 build-arg：
sudo docker build -t openpi-pi0.5:latest \
  --build-arg BASE_IMAGE=ngc.nju.edu.cn/nvidia/pytorch:25.09-py3 \
  -f openpi_on_thor/thor.Dockerfile .
```

默认基础镜像为 `nvcr.io/nvidia/pytorch:25.09-py3`，可通过 `BASE_IMAGE` 覆盖。

---

## 4. 启动容器

```bash
sudo docker run -it --runtime nvidia \
  --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v /home/nvidia/stephen:/home/nvidia/stephen \
  -v /home/nvidia/stephen/01-code/PaiInfer:/workspace/stephen/01-code/PaiInfer \
  -w /workspace/stephen/01-code/PaiInfer \
  openpi-pi0.5:latest \
  bash
```

> 末尾必须加 `bash`，否则入口脚本执行完容器会立刻退出。

重新进入已有容器：

```bash
sudo docker start 5f9c9a56d087
sudo docker exec -it 5f9c9a56d087 bash
```

---

## 5. 容器内环境准备（每次新容器必做）

官方 `thor.Dockerfile` 未包含以下两步，但 **PyTorch 推理必需**。

### 5.1 设置 PYTHONPATH

```bash
export PYTHONPATH=/workspace/stephen/01-code/PaiInfer:/workspace/stephen/01-code/PaiInfer/openpi/src:/workspace/stephen/01-code/PaiInfer/openpi/packages/openpi-client/src
```

> `PaiInfer` 根目录必须包含在路径中，否则 `from openpi_on_thor...`（ONNX / TensorRT）会报 `No module named 'openpi_on_thor'`。不要把 `openpi_on_thor/` 子目录本身加进 `PYTHONPATH`。

建议写入 `~/.bashrc` 避免重复设置。

### 5.2 打 transformers 补丁

```bash
cp -r /workspace/stephen/01-code/PaiInfer/openpi/src/openpi/models_pytorch/transformers_replace/* \
  "$(python3 -c 'import transformers, os; print(os.path.dirname(transformers.__file__))')"/
```

验证：

```bash
python3 -c "from transformers.models.siglip import check; print(check.check_whether_transformers_replace_is_installed_correctly())"
# 应输出 True
```

---

## 6. 权重格式说明

| 格式 | 目录特征 | 用途 |
|------|----------|------|
| OpenPi JAX | `params/` + `assets/` | CPU JAX 验证、转 PyTorch |
| OpenPi PyTorch | `model.safetensors` + `assets/.../norm_stats.json` | **Thor GPU 推理（推荐）** |
| LeRobot PyTorch | `model.safetensors` + `policy_preprocessor.json` | 仅 LeRobot 框架，**不能**直接用于 `pi05_inference.py` |

### 当前使用的权重

```
/home/nvidia/stephen/02-weight/pi05_libero/
├── model.safetensors          # ~13.5 GB，OpenPi PyTorch 格式
└── assets/physical-intelligence/libero/norm_stats.json
```

若 checkpoint 缺少 `assets/`，从官方源补：

```bash
export PYTHONPATH=/workspace/stephen/01-code/PaiInfer:/workspace/stephen/01-code/PaiInfer/openpi/src:/workspace/stephen/01-code/PaiInfer/openpi/packages/openpi-client/src

python3 -c "
from openpi.shared import download
import shutil, pathlib
src = download.maybe_download('gs://openpi-assets/checkpoints/pi05_libero/assets')
dst = pathlib.Path('/home/nvidia/stephen/02-weight/pi05_libero/assets')
if dst.exists(): shutil.rmtree(dst)
shutil.copytree(src, dst)
print('done:', dst)
"
```

### 若只有 JAX 权重，先转 PyTorch

```bash
cd /workspace/stephen/01-code/PaiInfer/openpi

python3 examples/convert_jax_model_to_pytorch.py \
  --checkpoint_dir /path/to/jax_checkpoint \
  --config_name pi05_libero \
  --output_path /home/nvidia/stephen/02-weight/pi05_pytorch
```

---

## 7. PyTorch GPU 推理（官方路径）

```bash
cd /workspace/stephen/01-code/PaiInfer

python3 openpi_on_thor/pi05_inference.py \
  --inference-mode pytorch \
  --config-name pi05_libero \
  --checkpoint-dir /workspace/stephen/02-weight/pi05_libero \
  --num-warmup 10 \
  --num-test-runs 10
```

### 实测 benchmark（2026-06-12，容器 `5f9c9a56d087`）

```
Policy loaded successfully
Warming up (3 runs)...
Running inference tests (10 runs)...
  Test 1/10: 146.65 ms  ...  Test 10/10: 144.21 ms

Total inference time: 143.74 ± 4.07 ms
Model inference time: 136.50 ± 3.50 ms
Actions shape: (10, 7)
Test completed successfully!
```

稳态显存（模型加载后、warmup 完成后）：

```bash
python3 -c "import torch; print(f'memory_allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB')"
# 实测约 7.48 GB
```

### 显存与 GPU 监控

推理时在**另一终端**观察（建议在 warmup 结束、稳态 `test runs` 进行时截图）：

```bash
watch -n0.5 nvidia-smi
```

Thor 上汇总行 `Memory-Usage` 可能显示 `Not Supported`，以 **Processes** 表中 `python3` 的 **GPU Memory (MiB)** 为准。

| 指标 | PyTorch 路径 | 说明 |
|------|-------------|------|
| `torch.cuda.memory_allocated()` | ~7.5 GB | PyTorch 张量占用 |
| `nvidia-smi` 进程显存 | 约 7–8 GB | 含 CUDA context 等，略高于 allocated |

```bash
python3 -c "import torch; print(torch.cuda.get_device_name(0)); print(torch.cuda.memory_allocated()/1e9, 'GB')"
```

> **注意：** 日志里可能出现 `jax ... Falling back to cpu`，这是 `import jax` 的提示，**不影响 PyTorch GPU 推理**。容器内 JAX 0.6.2 仅用于权重转换等辅助流程。

> **注意：** 首次推理极慢（`torch.compile` 编译，可达数十秒），`--num-warmup` 建议 **≥10**，稳态约 **~140 ms**。强制 CPU 对比约 **70 秒/次**。

---

## 8. TensorRT 加速（已验证）

在 PyTorch GPU 推理基础上，通过 **ONNX 导出 → TensorRT engine 构建 → TensorRT 推理** 进一步加速。权重路径不变；ONNX 与 engine 为同目录下的额外产物。

推理时仍会加载 `model.safetensors` + `assets/` 建 Policy，再用 `.engine` 替换核心前向（不是只读 engine）。

完成后的目录结构：

```
/home/nvidia/stephen/02-weight/pi05_libero/
├── model.safetensors
├── assets/physical-intelligence/libero/norm_stats.json
└── onnx/
    ├── model_fp8.onnx          # ~22 MB（图结构）
    ├── model_fp8.data          # ~11 GB（权重外部数据）
    ├── model_fp8.engine        # TensorRT engine（须 >0 字节）
    └── model_fp8.engine.log    # trtexec 构建日志
```

### 8.1 环境准备

先完成 §5（`PYTHONPATH` + transformers 补丁），再执行：

```bash
cd /workspace/stephen/01-code/PaiInfer

export PYTHONPATH=/workspace/stephen/01-code/PaiInfer:/workspace/stephen/01-code/PaiInfer/openpi/src:/workspace/stephen/01-code/PaiInfer/openpi/packages/openpi-client/src
```

### 8.2 步骤一：导出 ONNX（FP8）

默认会从 Hugging Face 下载 LIBERO 数据集做 FP8 校准。加 `--dummy_calibration` 可跳过下载，用 dummy 数据校准（更快，精度略差）：

```bash
python3 openpi_on_thor/pytorch_to_onnx.py \
  --checkpoint_dir /workspace/stephen/02-weight/pi05_libero \
  --output_path /workspace/stephen/02-weight/pi05_libero \
  --config_name pi05_libero \
  --dummy_calibration
```

成功标志：生成 `onnx/model_fp8.onnx` 与 `onnx/model_fp8.data`。

### 8.3 步骤二：构建 TensorRT engine

`build_engine.sh` 必须通过参数或环境变量指定 ONNX 路径；**不能**只设变量后另起一行执行脚本（变量不会传入子 shell）。

`pi05_libero` 的 `action_horizon=10`，第 6 个参数必须传 `10`（脚本默认 `15` 会导致维度不匹配，生成 **0 字节** 空 engine）。

```bash
# 若上次构建失败，先删空文件
rm -f /workspace/stephen/02-weight/pi05_libero/onnx/model_fp8.engine

bash openpi_on_thor/build_engine.sh \
  /workspace/stephen/02-weight/pi05_libero/onnx/model_fp8.onnx \
  /workspace/stephen/02-weight/pi05_libero/onnx/model_fp8.engine \
  4 1 1 10
```

参数含义：`onnx_path` `engine_path` `max_batch` `opt_batch` `min_batch` `action_horizon`

验证构建成功：

```bash
ls -lh /workspace/stephen/02-weight/pi05_libero/onnx/model_fp8.engine
# 文件应远大于 0（通常数百 MB）
tail -5 /workspace/stephen/02-weight/pi05_libero/onnx/model_fp8.engine.log
# 不应出现 Dimension mismatch / Created engine with size: 0 MiB
```

### 8.4 步骤三：TensorRT 推理

`--engine-path` 必须指向实际生成的 `.engine` 文件（默认 `model_fp16.engine` 与 FP8 导出不一致）：

```bash
python3 openpi_on_thor/pi05_inference.py \
  --inference-mode tensorrt \
  --config-name pi05_libero \
  --checkpoint-dir /workspace/stephen/02-weight/pi05_libero \
  --engine-path /workspace/stephen/02-weight/pi05_libero/onnx/model_fp8.engine \
  --num-warmup 5 \
  --num-test-runs 10
```

### 8.5 实测 benchmark（2026-06-12，容器 `5f9c9a56d087`）

```
Actions shape: (10, 7)
Actions range: [-0.4879, 1.0426]
Total inference time: 89.60 ± 2.61 ms
    (min: 88.64, max: 102.36)
Model inference time: 85.30 ± 2.58 ms
    (min: 84.48, max: 97.97)

Test completed successfully!
```

稳态显存与 GPU 利用率（TensorRT 推理 `--num-test-runs 50` 期间，`nvidia-smi` 快照 2026-06-13）：

| 指标 | 数值 |
|------|------|
| 进程显存（`python3`） | **4228 MiB**（≈ 4.1 GB） |
| GPU-Util | **98%** |
| 功耗 / 温度 | 44 W / 52°C |

```
|  GPU  Name                 Persistence-M | ... GPU-Util  Compute M. |
|   0  NVIDIA Thor            ...          |     98%      Default     |
|  GPU   PID   Process name                        GPU Memory          |
|    0  7842   python3                                4228MiB         |
```

TensorRT 稳态进程显存低于 PyTorch（§7），因核心前向由 engine 执行；但仍需先加载 `model.safetensors` 建 Policy，故不是零显存。

### 8.6 延迟与资源对比

| 模式 | 模型推理 | 端到端 | 显存（稳态） | GPU-Util | 相对 PyTorch |
|------|----------|--------|--------------|----------|--------------|
| PyTorch GPU（§7） | ~136 ms | ~144 ms | ~7.5 GB（allocated） | 较高 | 基准 |
| TensorRT（本节） | **~85 ms** | **~90 ms** | **~4228 MiB**（smi） | **~98%** | 延迟约 **1.6×** 加速 |

> `memory_allocated()` 与 `nvidia-smi` 统计口径不同：前者是 PyTorch 张量，后者是驱动看到的进程总 GPU 显存（含 TRT workspace、CUDA context 等）。磁盘上 `model.safetensors` 约 13.5 GB，GPU 推理为 bf16/fp8 等格式，显存远小于文件体积。

---

## 9. JAX 说明（避免走偏）

| 组件 | 用途 |
|------|------|
| JAX 0.6.2（容器自动安装） | 权重转换、训练工具链（CPU） |
| PyTorch（NGC 基础镜像） | **Thor GPU 推理** |
| TensorRT | 进一步加速 |

请勿在容器内 `pip install` 升级 JAX 做 GPU 推理（Thor sm_110a 上 pip wheel 不可用）。Thor 实时推理请使用 `openpi_on_thor/pi05_inference.py`（PyTorch / TensorRT）。

---

## 10. 常见问题

| 现象 | 原因 | 处理 |
|------|------|------|
| `No module named 'openpi'` | 镜像未包含源码 | 设置 `PYTHONPATH`（见 5.1） |
| `No module named 'openpi_on_thor'` | `PYTHONPATH` 缺 PaiInfer 根目录 | 见 5.1，不要只加 `openpi_on_thor/` 子目录 |
| `transformers_replace is not installed` | 未打补丁 | 执行 5.2 |
| `_METADATA does not exist at .../params` | 路径错或权重是 LeRobot 格式 | 指向含 `model.safetensors` 的 OpenPi 目录 |
| `Norm stats file not found` | 缺 `assets/` | 见 6 节补全 |
| 推理很慢 / 以为没用 GPU | `torch.compile` 预热 + JAX 警告误导 | 加大 warmup；用 `nvidia-smi` 看显存 |
| `find: .../converted_pytorch_checkpoint/onnx` | `build_engine.sh` 未收到 `ONNX_PATH` | 同一行传参或传位置参数（见 §8.3） |
| `empty memory buffer` / engine 0 字节 | `action_horizon` 默认 15 与模型 10 不匹配 | 构建时第 6 个参数传 `10`；删空 engine 重建 |
| ONNX 导出下载 LIBERO 数据集 | FP8 校准默认拉真实数据 | 加 `--dummy_calibration`（见 §8.2） |

重新同步官方补丁：

```bash
cd /home/nvidia/stephen/01-code/PaiInfer/openpi
wget -qO- https://www.jetson-ai-lab.com/code-samples/openpi_on_thor/download.sh | bash
```
