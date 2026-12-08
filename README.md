# VideoShow

[English](README.en.md) | 简体中文

基于视频的商品外观缺陷检测。上传一段商品视频，检测其中的划痕、破损、缺件，并给出整段视频的合格判定。

> 项目处于早期阶段：数据、训练、视频分析、网页上传的流程已经可以运行，但还没有用真实数据训练出的模型。你需要按下面的步骤准备自己的数据并训练。

## 工作方式

- **检测**：使用 YOLO 模型逐帧检测缺陷。
- **跟踪**：用 ByteTrack 把不同帧中的同一处缺陷关联成一条轨迹。
- **多帧确认**：同一处缺陷至少在 3 帧中被检出才计入结果，用来过滤单帧的偶然误检。
- **判定**：只要存在一处确认的缺陷，整段视频判定为不合格，否则为合格。

当前支持的缺陷类别定义在 [configs/data.yaml](configs/data.yaml)：

| 类别 | 含义 |
|---|---|
| `scratch` | 划痕 |
| `damage` | 破损 |
| `missing_part` | 缺件 |

## 环境要求

- Python 3.11 或更高版本
- NVIDIA 显卡（训练需要；仅做推理时可以使用 CPU）
- [ffmpeg](https://ffmpeg.org/download.html)，需要加入 PATH，用于生成浏览器可播放的标注视频

## 安装

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # Linux / macOS

# 先安装 CUDA 版 PyTorch。Windows 上 pip 默认安装的是 CPU 版，无法使用显卡。
# 下方为 cu128 版本，其他版本见 https://pytorch.org/get-started/locally/
pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision

pip install -e ".[dev]"
```

检查显卡是否可用：

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## 准备数据

### 1. 拍摄视频

尽量在与实际使用一致的光照、角度和背景下拍摄。视频文件名不要包含下划线，例如 `cam0001.mp4`，因为文件名会被用来对数据分组。

### 2. 抽取画面

```bash
python scripts/extract_frames.py --source <视频目录> --out data/frames --fps 2
```

每个视频默认每秒抽取 2 帧，可以用 `--fps` 调整，用 `--max-frames` 限制每个视频的帧数，用 `--min-sharpness` 调整清晰度下限（默认 100，低于该值的模糊画面会被丢弃，设为 0 表示不过滤）。输出的图片名为 `<视频名>_<帧序号>.jpg`。

### 3. 标注

使用 [X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling) 等支持 YOLO 格式的工具标注图片，类别顺序与 `configs/data.yaml` 一致，然后按下面的结构放置：

```
data/pool/
├── images/
│   └── <视频名>_<帧序号>.jpg
└── labels/
    └── <视频名>_<帧序号>.txt
```

没有缺陷的图片也要放入 `images/`，并对应一个空的 txt 文件。标注文件缺失时，划分脚本会报错。

标注第一版数据需要全部手工完成。训练出初始模型后，可以用模型为新的图片生成初始标注，再导入标注工具修正：

```bash
videoshow-predict --model models/best.pt --source data/frames --out data/autolabel --labels
```

生成的 txt 文件与图片同名，每行格式为 `类别 中心x 中心y 宽 高 置信度`，最后一列置信度在导入标注工具时可以忽略。

标注完成后先检查一遍数据，训练和划分之前就能发现类别编号写错、坐标超出范围、缺少标注文件等问题：

```bash
python scripts/check_labels.py
```

脚本会统计图片数量、各类标注框数量、无缺陷图片占比和图片尺寸，并提示标注框超出图片边缘、边长过小、某个类别只出现在很少的视频中等情况。有错误时退出码为 1，没有错误时为 0。

### 4. 划分数据集

```bash
python scripts/split_dataset.py
```

数据按视频分组后以 7:2:1 划分为训练、验证、测试集，输出到 `data/dataset/`。同一段视频抽取的所有画面只会进入其中一个集合，避免相同的画面同时出现在训练集和验证集里导致评估结果虚高。

脚本会打印每个集合的类别分布。如果验证集或测试集中缺少某个类别的样本，会给出警告，此时需要补充该类别的视频。

## 训练

```bash
videoshow-train --name defect
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--data` | `configs/data.yaml` | 数据集配置 |
| `--model` | `yolo11n.pt` | 预训练权重 |
| `--epochs` | `100` | 训练轮数 |
| `--imgsz` | `640` | 输入图像尺寸 |
| `--batch` | `16` | 批大小，显存不足时调小 |
| `--device` | 有显卡时为 `0` | 训练设备 |
| `--name` | `defect` | 本次训练的名称 |

训练结果保存在 `models/runs/<名称>/`。把其中最优的权重复制为项目使用的模型：

```bash
cp models/runs/defect/weights/best.pt models/best.pt
```

## 评估

```bash
videoshow-evaluate --model models/best.pt --split test
```

在测试集上输出每个类别的召回率、精确率、漏检率和误检率，以及整体的 mAP。各项指标取自使 F1 最高的置信度阈值。漏检率是最需要关注的指标，某个类别的漏检率偏高时，需要补充该类别的训练数据。

`--split val` 改为在验证集上评估。混淆矩阵、PR 曲线等图表保存在 `models/runs/evaluate-<数据集>/`。

## 分析视频

### 网页上传

```bash
uvicorn videoshow.app:app
```

打开 http://127.0.0.1:8000 ，拖入或选择视频后点击“开始分析”。页面会显示合格判定、带标注框的视频，以及每处缺陷的类型、置信度、出现时间和证据截图，点击缺陷可以跳转到对应画面。页面上可以调整置信度阈值和确认帧数，下方列出历史分析记录。

视频在后台分析，页面会显示进度。同一时间只分析一个视频，其余的排队等待。

### 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/health` | 模型是否就绪以及默认参数 |
| `POST` | `/api/analyze` | 上传视频（表单字段 `file`，可选 `conf`、`min_hits`），立即返回 202 和 `result_id` |
| `GET` | `/api/results` | 历史记录 |
| `GET` | `/api/results/{result_id}` | 任务状态和分析结果，`status` 为 `pending`、`running`、`done` 或 `error` |

### 命令行

```bash
videoshow-predict --model models/best.pt --source <图片、视频或目录> --out outputs/predict
```

图片会输出带标注框的图片，视频会输出带标注框的视频和同名的 JSON 结果文件。`--conf` 调整置信度阈值，`--min-hits` 调整确认缺陷所需的最少帧数，`--labels` 为图片生成标注文件。

### 配置

网页应用的默认参数在 [configs/app.yaml](configs/app.yaml)，路径相对于项目根目录。

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `model` | `models/best.pt` | 使用的模型文件 |
| `output_dir` | `outputs` | 分析结果的保存目录。上传的原始视频在分析结束后删除 |
| `conf` | `0.25` | 置信度阈值，低于该值的检测框忽略 |
| `min_hits` | `3` | 同一处缺陷至少被检出多少帧才确认 |
| `frame_step` | `1` | 每隔多少帧分析一帧，调大可以加快长视频的分析 |
| `max_results` | `200` | 最多保留的分析结果数量，超过后删除最旧的结果，`0` 表示不限制 |

## 运行测试

```bash
pytest
ruff check .
```

## 项目结构

```
configs/
  data.yaml           类别定义和数据集路径
  app.yaml            网页应用的默认参数
scripts/
  extract_frames.py   从视频抽取画面，过滤模糊画面
  check_labels.py     训练前检查标注数据
  split_dataset.py    按视频分组划分数据集
src/videoshow/
  analyzer.py         视频分析：检测、跟踪、多帧确认、证据截图
  train.py            训练入口
  evaluate.py         评估入口，输出各类别的漏检率和误检率
  predict.py          推理入口
  app.py              网页后端接口
  static/index.html   网页界面
tests/                单元测试
```

## 许可证

[MIT](LICENSE)
