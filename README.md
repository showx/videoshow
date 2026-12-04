# VideoShow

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

每个视频默认每秒抽取 2 帧，可以用 `--fps` 调整，用 `--max-frames` 限制每个视频的帧数。输出的图片名为 `<视频名>_<帧序号>.jpg`。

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

## 分析视频

### 网页上传

```bash
uvicorn videoshow.app:app
```

打开 http://127.0.0.1:8000 ，上传视频后页面会显示合格判定、每处缺陷的类型、置信度和出现时间，以及带标注框的视频。点击“首次出现”的时间可以跳转到对应画面。

### 命令行

```bash
videoshow-predict --model models/best.pt --source <图片、视频或目录> --out outputs/predict
```

图片会输出带标注框的图片，视频会输出带标注框的视频和同名的 JSON 结果文件。`--conf` 调整置信度阈值，`--min-hits` 调整确认缺陷所需的最少帧数。

### 配置

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `VIDEO_SHOW_MODEL` | `models/best.pt` | 网页使用的模型文件 |
| `VIDEO_SHOW_OUTPUT_DIR` | `outputs` | 上传的视频和分析结果的保存目录 |

## 运行测试

```bash
pytest
```

## 项目结构

```
configs/data.yaml       类别定义和数据集路径
scripts/
  extract_frames.py     从视频抽取画面
  split_dataset.py      按视频分组划分数据集
src/videoshow/
  analyzer.py           视频分析：检测、跟踪、多帧确认
  train.py              训练入口
  predict.py            推理入口
  app.py                网页后端接口
  static/index.html     上传页面
tests/                  单元测试
```
