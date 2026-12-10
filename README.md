<div align="center">
  <img src="docs/images/logo.svg" alt="VideoShow" width="360">

  <p><strong>基于视频的商品外观缺陷检测系统</strong></p>

  <p>上传一段商品视频，自动检出划痕、破损和缺件，给出整段视频的合格判定（OK / NG），并为每处缺陷保留可复核的证据。</p>

  [![CI](https://github.com/showx/videoshow/actions/workflows/ci.yml/badge.svg)](https://github.com/showx/videoshow/actions/workflows/ci.yml)
  [![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](https://www.python.org/downloads/)
  [![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://astral.sh/ruff)
  [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
  [![GitHub stars](https://img.shields.io/github/stars/showx/videoshow?style=flat)](https://github.com/showx/videoshow/stargazers)
  [![Last commit](https://img.shields.io/github/last-commit/showx/videoshow)](https://github.com/showx/videoshow/commits/master)

  <p>
    <a href="README.md">简体中文</a> · <a href="README.en.md">English</a> · <a href="CHANGELOG.md">更新日志</a> · <a href="#立即体验">立即体验</a> · <a href="#训练模型">训练模型</a> · <a href="#接口">HTTP 接口</a> · <a href="#docker-部署">Docker 部署</a>
  </p>
</div>

<p align="center"><img src="docs/images/demo.gif" alt="VideoShow 逐帧检测并跟踪缺陷的演示动图" width="640"></p>

<p align="center"><sub>动图使用仓库自带的示例视频和示例模型，两者都是合成的演示数据，仅用于展示检测和跟踪的效果。</sub></p>

> **项目状态**：项目处于早期阶段。数据、训练、视频分析和网页上传的流程已经可以运行，但仓库中还没有用真实数据训练出的模型，需要按照[训练模型](#训练模型)自行准备数据并训练。仓库中的示例模型只用于熟悉流程，见[立即体验](#立即体验)。

| 快速了解 | 使用 | 参与 |
|---|---|---|
| [工作方式](#工作方式) · [界面预览](#界面预览) | [安装](#安装) · [训练模型](#训练模型) · [网页上传](#网页上传) · [HTTP 接口](#接口) | [开发与贡献](#开发与贡献) · [常见问题](#常见问题) |

## 目录

| 了解与上手 | 详细说明 |
|---|---|
| [特性](#特性) | [网页上传](#网页上传) |
| [工作方式](#工作方式) | [接口](#接口) |
| [界面预览](#界面预览) | [命令行](#命令行) |
| [环境要求](#环境要求) | [配置](#配置) |
| [安装](#安装) | [Docker 部署](#docker-部署) |
| [快速开始](#快速开始) · [立即体验](#立即体验) | [使用限制](#使用限制) |
| [训练模型](#训练模型) | [常见问题](#常见问题) |
| [视频分析](#视频分析) | [开发与贡献](#开发与贡献) |
| [项目结构](#项目结构) | [许可证](#许可证) |
| [致谢](#致谢) | [更新日志](CHANGELOG.md) |

## 特性

- **视频级检测**：逐帧检测并跟踪缺陷，结合多帧确认过滤偶然误检，输出整段视频的合格判定。
- **结果可复核**：除了判定结论，还提供带标注框的视频，以及每处缺陷的类别、置信度、出现时间和证据截图。
- **多种使用方式**：网页上传、HTTP 接口和命令行。
- **完整的数据工具链**：从视频抽帧、标注校验到按视频分组划分数据集，每个环节都有对应的脚本。
- **面向漏检的评估**：按类别输出召回率、精确率、漏检率和误检率。

## 工作方式

```mermaid
flowchart LR
    V[商品视频] --> D[逐帧检测<br>YOLO]
    D --> T[目标跟踪<br>ByteTrack]
    T --> M[多帧确认<br>至少 3 帧]
    M --> Q{存在确认的缺陷}
    Q -- 是 --> N[不合格 NG]
    Q -- 否 --> O[合格 OK]
```

- **检测**：使用 YOLO 模型逐帧检测缺陷。
- **跟踪**：用 ByteTrack 把不同帧中的同一处缺陷关联成一条轨迹。
- **多帧确认**：同一处缺陷至少在 3 帧中被检出才计入结果，用来过滤单帧的偶然误检。帧数可以通过 `min_hits` 调整。
- **判定**：只要存在一处确认的缺陷，整段视频判定为不合格（NG），否则为合格（OK）。

当前支持的缺陷类别定义在 [configs/data.yaml](configs/data.yaml)：

| 类别 | 含义 |
|---|---|
| `scratch` | 划痕 |
| `damage` | 破损 |
| `missing_part` | 缺件 |

## 界面预览

截图使用仓库自带的示例视频和示例模型，两者都是合成的演示数据，仅用于展示界面。

**上传视频**：拖入或选择视频，点击“开始分析”。

![上传视频](docs/images/screenshot-upload.png)

**合格 OK**：没有确认的缺陷。

![合格的检测结果](docs/images/screenshot-ok.png)

**不合格 NG**：检出并确认了缺陷。点击缺陷明细中的任意一项，视频会跳转到对应的画面。

![不合格的检测结果](docs/images/screenshot-result.png)

**接口文档**：启动服务后访问 `/docs`，可以直接在页面上调用接口。

![Swagger 接口文档](docs/images/screenshot-api.png)

## 环境要求

| 依赖 | 说明 |
|---|---|
| Python | 3.11 或更高版本 |
| NVIDIA 显卡 | 训练时需要。仅做推理时可以使用 CPU |
| [ffmpeg](https://ffmpeg.org/download.html) | 需要加入 PATH，用于生成浏览器可播放的标注视频 |

## 安装

```bash
git clone https://github.com/showx/videoshow.git
cd videoshow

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

## 快速开始

### 立即体验

仓库自带一个示例模型 `examples/sample.pt` 和两段示例视频，不需要准备数据和训练，安装完成后就可以运行完整流程：

```bash
videoshow-predict --model examples/sample.pt --source examples/demo-ng.mp4 --out outputs/demo
```

命令执行完后，`outputs/demo/` 中有两类结果：

- `demo-ng.mp4`：带标注框的视频。
- `demo-ng.json`：合格判定，以及每处缺陷的类别、置信度、出现时间等，字段与接口返回结果中的 `verdict`、`defects` 相同。

把 `--source` 换成 `examples/demo-ok.mp4`，可以查看没有缺陷的视频，判定结果为合格（OK）。

要在网页中体验，把示例模型复制为默认模型后启动服务，然后上传示例视频：

```bash
cp examples/sample.pt models/best.pt    # Windows: copy examples\sample.pt models\best.pt
uvicorn videoshow.app:app
```

> 示例模型是在合成的演示数据上训练的，只能识别示例视频中的缺陷，不能用于实际检测。

### 正式使用

实际检测需要用自己的数据训练模型，步骤见[训练模型](#训练模型)。训练好的权重默认放在 `models/best.pt`。

```bash
uvicorn videoshow.app:app
```

打开 http://127.0.0.1:8000 ，拖入或选择视频，点击“开始分析”。页面会显示进度，分析完成后给出合格判定、带标注框的视频和每处缺陷的详细信息。更多说明见[网页上传](#网页上传)。

不使用网页时，也可以直接用命令行分析本地的图片或视频：

```bash
videoshow-predict --model models/best.pt --source <图片、视频或目录> --out outputs/predict
```

三种使用方式的区别：

| 方式 | 输入 | 输出 | 适用场景 |
|---|---|---|---|
| [网页上传](#网页上传) | 单个视频 | 合格判定、带标注框的视频、缺陷明细和证据截图，以及最近的分析记录 | 在浏览器中逐个检查视频，复核检测结果 |
| [HTTP 接口](#接口) | 通过 `POST /api/analyze` 上传的视频 | JSON 格式的判定结果和缺陷列表；标注视频和证据截图通过 URL 获取 | 对接产线系统或质检平台 |
| [命令行](#命令行) | 图片、视频或目录 | 带标注框的图片或视频，视频另有 JSON 结果文件 | 批量离线检测，或为新的图片生成初始标注 |

## 训练模型

训练的整体流程如下，每一步对应一个小节：

```mermaid
flowchart LR
    A[拍摄视频] --> B[抽取画面<br>extract_frames.py]
    B --> C[标注<br>数据标注工具]
    C --> D[检查标注<br>check_labels.py]
    D --> E[划分数据集<br>split_dataset.py]
    E --> F[训练<br>videoshow-train]
    F --> G[评估<br>videoshow-evaluate]
    G -. 补充数据后重新训练 .-> A
    F -. 用初始模型生成标注初稿 .-> C
```

虚线表示可选的循环：评估发现漏检时补充数据再训练；有了初始模型后，可以用它为新的图片生成标注初稿，见[标注](#标注)。

所有命令都在项目根目录下执行，数据默认放在 `data/` 目录下。该目录下的内容不会提交到 Git。

### 拍摄视频

尽量在与实际使用一致的光照、角度和背景下拍摄。视频文件名不要包含下划线，例如 `cam0001.mp4`，因为文件名会被用来对数据分组。

### 抽取画面

```bash
python scripts/extract_frames.py --source <视频目录> --out data/frames --fps 2
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--source` | 必填 | 视频文件或包含视频的目录 |
| `--out` | `data/frames` | 输出目录 |
| `--fps` | `2` | 每秒抽取的帧数 |
| `--max-frames` | 不限制 | 每个视频最多抽取的帧数 |
| `--min-sharpness` | `100` | 画面清晰度下限，低于该值的模糊画面会被丢弃。设为 `0` 表示不过滤 |

输出的图片名为 `<视频名>_<帧序号>.jpg`。

### 标注

使用 [X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling) 等支持 YOLO 格式的工具标注图片。类别顺序必须与 [configs/data.yaml](configs/data.yaml) 一致。标注完成后按下面的结构放置：

```text
data/pool/
├── images/
│   └── <视频名>_<帧序号>.jpg
└── labels/
    └── <视频名>_<帧序号>.txt
```

没有缺陷的图片也要放入 `images/`，并对应一个空的 txt 文件。标注文件缺失时，检查和划分脚本都会报错。

第一版数据需要全部手工标注。训练出初始模型后，可以用模型为新的图片生成初始标注，再导入标注工具修正：

```bash
videoshow-predict --model models/best.pt --source data/frames --out data/autolabel --labels
```

生成的 txt 文件与图片同名，每行格式为 `类别 中心x 中心y 宽 高 置信度`，最后一列置信度在导入标注工具时可以忽略。

### 检查标注

标注完成后先检查一遍数据，在划分和训练之前发现类别编号写错、坐标超出范围、缺少标注文件等问题：

```bash
python scripts/check_labels.py
```

脚本会统计图片数量、各类标注框数量、无缺陷图片占比和图片尺寸，并报告以下问题：

- **错误**（退出码为 1）：缺少或多余的标注文件、无法读取的图片或标注、字段不足、类别编号不在配置中、坐标超出 0~1。
- **警告**（不影响退出码）：标注框超出图片边缘、边长过小、某个类别没有样本或只出现在少于 3 段视频中、图片尺寸相差过大。

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--pool` | `data/pool` | 标注好的数据目录 |
| `--config` | `configs/data.yaml` | 类别配置 |

### 划分数据集

```bash
python scripts/split_dataset.py
```

数据按视频分组后以 7:2:1 划分为训练、验证、测试集，输出到 `data/dataset/`。同一段视频抽取的所有画面只会进入其中一个集合，避免相同的画面同时出现在训练集和验证集里导致评估结果虚高。至少需要 3 段视频。

脚本会打印每个集合的类别分布。如果验证集或测试集中缺少某个类别的样本，会给出警告，此时需要补充该类别的视频。

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--pool` | `data/pool` | 标注好的数据目录 |
| `--out` | `data/dataset` | 输出的数据集目录 |
| `--config` | `configs/data.yaml` | 类别配置 |
| `--seed` | `0` | 划分时使用的随机种子 |

### 训练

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

### 评估

```bash
videoshow-evaluate --model models/best.pt --split test
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--model` | 必填 | 训练好的权重文件 |
| `--data` | `configs/data.yaml` | 数据集配置 |
| `--split` | `test` | 使用哪个数据集评估，可选 `val` 或 `test` |

在指定的数据集上输出每个类别的召回率、精确率、漏检率和误检率，以及整体的 mAP。各项指标取自使 F1 最高的置信度阈值，其中漏检率等于 1 − 召回率，误检率等于 1 − 精确率。

漏检率是最需要关注的指标。某个类别的漏检率偏高时，需要补充该类别的训练数据。混淆矩阵、PR 曲线等图表保存在 `models/runs/evaluate-<数据集>/`。

## 视频分析

### 网页上传

```bash
uvicorn videoshow.app:app
```

打开 http://127.0.0.1:8000 ，拖入或选择视频后点击“开始分析”。支持 MP4、MOV、AVI、MKV、WebM 和 M4V 格式。

分析完成后，页面显示以下内容：

- **合格判定**，以及视频时长、分析帧数、缺陷数量。
- **带标注框的视频**。
- **缺陷明细**：每处缺陷的类型、置信度、出现时间和证据截图。点击某处缺陷，视频会跳转到对应的画面。

“检测参数”中可以调整置信度阈值和确认帧数。页面下方列出最近的分析记录，可以重新查看之前的分析结果。

视频在后台分析，页面会显示进度。同一时间只分析一个视频，其余的排队等待。

### 接口

交互式接口文档（Swagger UI）位于 http://127.0.0.1:8000/docs 。

| 方法 | 路径 | 说明 | 成功时的响应 |
|---|---|---|---|
| `GET` | `/api/health` | 服务版本号、模型是否就绪以及默认参数 | `200` |
| `POST` | `/api/analyze` | 上传视频并提交分析任务。表单字段：`file`（必填）、`conf`、`min_hits`（可选） | `202`，返回 `result_id` |
| `GET` | `/api/results` | 最近的分析记录 | `200` |
| `GET` | `/api/results/{result_id}` | 任务状态；分析完成后返回完整结果 | `200` |
| `GET` | `/results/{result_id}/{file}` | 获取标注视频 `annotated.mp4` 或证据截图 `defect_<序号>.jpg` | 文件 |

分析是异步的：提交后立即返回 `result_id`，之后通过 `GET /api/results/{result_id}` 轮询，`status` 为 `pending`、`running`、`done` 或 `error`。

```bash
# 提交视频
curl -X POST http://127.0.0.1:8000/api/analyze \
     -F "file=@cam0001.mp4" -F "conf=0.25" -F "min_hits=3"
# {"result_id": "3f9c2a7b1d4e", "status": "pending"}

# 查询状态和结果
curl http://127.0.0.1:8000/api/results/3f9c2a7b1d4e
```

<details>
<summary>返回结果示例与字段说明</summary>

分析完成后的返回结果：

```json
{
  "result_id": "3f9c2a7b1d4e",
  "filename": "cam0001.mp4",
  "created_at": "2026-12-08T14:30:00",
  "model": "best.pt",
  "conf": 0.25,
  "min_hits": 3,
  "video_url": "/results/3f9c2a7b1d4e/annotated.mp4",
  "verdict": "NG",
  "frame_count": 300,
  "analyzed_frames": 300,
  "fps": 30.0,
  "defects": [
    {
      "track_id": 1,
      "cls_id": 0,
      "cls_name": "scratch",
      "hits": 12,
      "first_frame": 45,
      "last_frame": 71,
      "best_frame": 60,
      "confidence": 0.81,
      "box": [412.5, 180.2, 505.3, 236.7],
      "evidence": "defect_1.jpg"
    }
  ],
  "class_counts": { "scratch": 1 },
  "status": "done"
}
```

| 字段 | 说明 |
|---|---|
| `verdict` | 合格判定，`OK` 或 `NG` |
| `defects` | 确认的缺陷列表 |
| `defects[].cls_name` | 缺陷类别 |
| `defects[].confidence` | 该缺陷在所有检出帧中的平均置信度 |
| `defects[].hits` | 该缺陷被检出的帧数 |
| `defects[].first_frame` / `last_frame` | 该缺陷首次和最后一次出现的帧序号 |
| `defects[].box` | 置信度最高的一帧中的位置，格式为 `[x1, y1, x2, y2]` 像素坐标 |
| `defects[].evidence` | 证据截图的文件名，通过 `/results/{result_id}/{evidence}` 获取 |
| `class_counts` | 各类确认缺陷的数量 |

</details>

可能出现的错误响应：

| 状态码 | 原因 |
|---|---|
| `400` | 视频格式不支持，或者 `conf`、`min_hits` 超出有效范围 |
| `404` | 结果不存在，或者请求的文件不存在 |
| `429` | 排队中的视频过多 |
| `413` | 视频超过大小上限，上限由 `max_upload_mb` 配置 |
| `503` | 尚未配置检测模型 |

### 命令行

```bash
videoshow-predict --model models/best.pt --source <图片、视频或目录> --out outputs/predict
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--model` | 必填 | 训练好的权重文件 |
| `--source` | 必填 | 图片、视频或包含它们的目录 |
| `--out` | `outputs/predict` | 输出目录 |
| `--conf` | `0.25` | 置信度阈值，低于该值的检测框忽略 |
| `--min-hits` | `3` | 同一处缺陷至少被检出多少帧才确认 |
| `--labels` | 关闭 | 为图片生成 YOLO 格式的标注文件 |

图片会输出带标注框的图片，视频会输出带标注框的视频和同名的 JSON 结果文件。JSON 的内容与接口返回结果中的 `verdict`、`fps`、`defects` 等字段一致。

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
| `max_upload_mb` | `500` | 上传视频的大小上限（MB），超过时接口返回 `413`，`0` 表示不限制 |

## Docker 部署

镜像内自带 CPU 版 PyTorch 和 ffmpeg，可以在没有 Python 和 GPU 环境的机器上运行网页服务。

```bash
# 构建镜像
docker build -t videoshow .

# 运行服务，模型目录中需要事先放好 best.pt
docker run -d --name videoshow -p 8000:8000 \
     -v <模型目录>:/app/models:ro \
     -v videoshow-outputs:/app/outputs \
     videoshow
```

启动后访问 http://127.0.0.1:8000 。

只想先体验时，可以把[示例模型](#立即体验)作为默认模型挂载进容器：

```bash
mkdir models && cp examples/sample.pt models/best.pt

docker run -d --name videoshow -p 8000:8000 \
     -v "$(pwd)/models:/app/models:ro" \
     -v videoshow-outputs:/app/outputs \
     videoshow
```

| 挂载点 | 说明 |
|---|---|
| `/app/models` | 存放模型权重的目录，服务默认读取其中的 `best.pt`。建议以只读方式挂载 |
| `/app/outputs` | 分析结果的保存目录。挂载数据卷后，结果在容器重建后仍然保留 |
| `/app/configs/app.yaml` | 可选。挂载自己的配置文件可以修改默认参数 |

镜像默认使用 CPU 做推理。需要使用显卡时，按 [Dockerfile](Dockerfile) 中的注释改装 CUDA 版 PyTorch。

## 使用限制

- 网页服务没有登录和权限控制，请部署在内网或其他受信任的网络环境中。
- 同一时间只分析一个视频，最多允许 4 个视频排队。
- 判定规则是固定的：存在至少一处确认的缺陷即为不合格，暂不支持按缺陷类别、数量或尺寸设置不同的判定标准。

## 常见问题

**网页提示“未配置模型”，或者接口返回 `503`**

没有在配置的路径下找到模型文件。请先[训练模型](#训练模型)，并把权重复制为 `models/best.pt`。只想先熟悉流程时，可以按照[立即体验](#立即体验)使用示例模型。也可以修改 [configs/app.yaml](configs/app.yaml) 中的 `model`，指向已有的权重文件。

**`torch.cuda.is_available()` 返回 `False`**

当前安装的是 CPU 版 PyTorch。请按照[安装](#安装)中的命令重新安装 CUDA 版本。

**分析时提示“未找到 ffmpeg”**

安装 [ffmpeg](https://ffmpeg.org/download.html) 并加入 PATH，然后重新启动服务。

**提交视频时提示“排队中的视频过多”**

等待排队中的视频分析完成后再提交。

**抽帧时警告“文件名含有下划线”**

文件名中的下划线被用来分隔视频名和帧序号。请去掉视频文件名中的下划线后重新抽帧。

**划分数据集时提示“图片缺少标注文件”**

没有缺陷的图片也需要一个空的 txt 文件。请为每张图片准备同名的标注文件。

## 开发与贡献

项目使用 [Ruff](https://docs.astral.sh/ruff/) 做 lint 并统一代码格式，使用 pytest 做测试。提交代码前请确认以下检查全部通过：

```bash
ruff format --check .
ruff check .
pytest
```

代码格式不符合要求时，运行 `ruff format .` 可以自动修正。

欢迎通过 Pull Request 贡献代码。请从最新的 `master` 分支创建分支，在 PR 中说明改动的内容和原因。每个推送到 `master` 的提交和每个 PR 都会由 GitHub Actions 在 Python 3.11 和 3.12 上自动执行上述检查。

## 项目结构

```text
videoshow/
├── configs/
│   ├── data.yaml           类别定义和数据集路径
│   └── app.yaml            网页应用的默认参数
├── scripts/
│   ├── extract_frames.py   从视频抽取画面，过滤模糊画面
│   ├── check_labels.py     训练前检查标注数据
│   └── split_dataset.py    按视频分组划分数据集
├── src/videoshow/
│   ├── analyzer.py         视频分析：检测、跟踪、多帧确认、证据截图
│   ├── train.py            训练入口
│   ├── evaluate.py         评估入口，输出各类别的漏检率和误检率
│   ├── predict.py          推理入口
│   ├── app.py              网页后端接口
│   └── static/             网页界面和图标
├── tests/                  单元测试
├── docs/images/            README 中使用的 Logo、截图和演示动图
├── examples/               示例模型和示例视频（合成数据）
├── Dockerfile              网页服务的 Docker 镜像
├── .github/
│   ├── workflows/ci.yml    CI：在 Python 3.11 和 3.12 上执行 lint 和测试
│   ├── ISSUE_TEMPLATE/     Issue 模板
│   └── PULL_REQUEST_TEMPLATE.md  PR 模板
└── CHANGELOG.md            更新日志
```

安装后可以使用以下命令行工具：

| 命令 | 说明 |
|---|---|
| `videoshow-train` | 训练模型 |
| `videoshow-evaluate` | 评估模型 |
| `videoshow-predict` | 对图片、视频或目录进行检测 |

## 致谢

项目建立在以下开源项目之上：

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)：YOLO11 检测模型和 ByteTrack 跟踪器的实现。
- [ByteTrack](https://github.com/ifzhang/ByteTrack)：多目标跟踪算法。
- [FastAPI](https://github.com/fastapi/fastapi)：网页后端框架。
- [X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling)：标注工具。
- [Ruff](https://github.com/astral-sh/ruff)：代码检查和格式化工具。

## 许可证

本项目采用 [MIT 许可证](LICENSE)。依赖的 Ultralytics YOLO 采用 AGPL-3.0 或商业许可证，商用前请确认满足其许可条款。
