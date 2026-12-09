# 更新日志

本文件记录项目所有值得注意的改动，格式遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

### Added

- 视频缺陷分析：逐帧 YOLO 检测、ByteTrack 跟踪、多帧确认，输出整段视频的合格判定、带标注框的视频和每处缺陷的证据截图。
- 网页应用：拖拽上传、后台分析与进度显示、检测参数调整、历史记录。
- HTTP 接口：`/api/health`、`/api/analyze`、`/api/results`、`/api/results/{result_id}`，以及获取标注视频和证据截图的文件接口。
- 命令行工具 `videoshow-train`、`videoshow-evaluate`、`videoshow-predict`。
- 数据准备脚本：`extract_frames.py`（抽帧并过滤模糊画面）、`check_labels.py`（训练前检查标注）、`split_dataset.py`（按视频分组划分数据集）。
- 评估结果按类别输出召回率、精确率、漏检率和误检率。
- CI：在 Python 3.11 和 3.12 上检查代码格式，并执行 lint 和测试。
- Docker 镜像，用于部署网页服务。
- 上传视频的大小上限 `max_upload_mb`（默认 500 MB），超过时接口返回 `413`。
- README 中的演示动图、训练流程图和三种使用方式的对比。
- 网页图标，以及 Issue 模板和 Pull Request 模板。
- 社交预览图 `docs/images/social-preview.png`。
- 示例模型和示例视频（`examples/`），在合成数据上制作，不需要训练即可体验完整流程。示例模型不能用于实际检测。

### Changed

- 评估结果固定保存在 `models/runs/evaluate-<split>`，重新评估时覆盖上一次的图表，不再生成 `evaluate-test-2` 等新目录。

### Fixed

- 修复全新安装后视频分析失败的问题：ByteTrack 依赖的 `lap` 没有被声明为项目依赖。
- `extract_frames.py` 在目录中没有视频、或者路径不存在时，会给出提示并以非零退出码结束。
