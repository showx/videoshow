# ffmpeg 用于生成标注视频；libgl1 和 libglib2.0-0 是 OpenCV 的运行时依赖
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 安装 CPU 版 PyTorch。
# 需要用显卡推理时，把 --index-url 换成对应的 CUDA 版本，见 https://pytorch.org/get-started/locally/
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision

COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/
# 以可编辑方式安装，让程序通过源码位置找到项目根目录下的 configs/
RUN pip install --no-cache-dir -e .

COPY configs/ ./configs/

# 服务以非 root 用户运行，只有保存分析结果的目录对它可写
RUN useradd --create-home app && mkdir /app/outputs && chown app /app/outputs
USER app

EXPOSE 8000

# models/ 放置模型权重（默认读取 models/best.pt），outputs/ 保存分析结果
VOLUME ["/app/models", "/app/outputs"]

CMD ["uvicorn", "videoshow.app:app", "--host", "0.0.0.0", "--port", "8000"]
