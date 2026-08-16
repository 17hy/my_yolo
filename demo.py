from pathlib import Path
import urllib.request

import torch

from myyolo.models.yolo import YOLO
from myyolo.utils.image import (
    load_image,
    draw_detections,
)
from myyolo.utils.ops import decode_predictions
from myyolo.utils.nms import non_max_suppression


# ============================================================
# 0. 自动寻找 / 下载测试图片
# ============================================================

def get_test_image(
    image_dir="images",
):
    """
    在指定文件夹中寻找图片。

    如果存在图片：
        返回找到的第一张图片

    如果不存在图片：
        自动下载 bus.jpg 作为测试图片
    """

    image_dir = Path(image_dir)

    # 如果 images 文件夹不存在，就创建
    image_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 支持的图片格式
    image_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp",
    }

    # 找到文件夹里的所有图片
    image_files = [
        file
        for file in image_dir.iterdir()
        if (
            file.is_file()
            and file.suffix.lower() in image_extensions
        )
    ]

    # --------------------------------------------------------
    # 情况 1：文件夹里面已经存在图片
    # --------------------------------------------------------

    if len(image_files) > 0:

        # 按文件名排序，取第一张
        image_files.sort()

        image_path = image_files[0]

        print(
            f"Found image: {image_path}"
        )

        return image_path

    # --------------------------------------------------------
    # 情况 2：没有图片
    # --------------------------------------------------------

    print(
        "No image found."
    )

    print(
        "Downloading test image..."
    )

    image_url = (
        "https://ultralytics.com/images/bus.jpg"
    )

    image_path = (
        image_dir / "bus.jpg"
    )

    try:

        urllib.request.urlretrieve(
            image_url,
            image_path,
        )

    except Exception as e:

        raise RuntimeError(
            "Test image download failed. "
            "Please place a jpg/png image "
            "inside the images folder."
        ) from e

    print(
        f"Downloaded image: {image_path}"
    )

    return image_path


# ============================================================
# 1. 选择运行设备
# ============================================================

device = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(
    f"device: {device}"
)


# ============================================================
# 2. 获得输入图片
# ============================================================

image_path = get_test_image(
    image_dir="images",
)

print(
    f"input image: {image_path}"
)


# ============================================================
# 3. 创建 YOLO 模型
# ============================================================

model = YOLO(
    nc=80,
)

model = model.to(
    device
)

# 推理模式
model.eval()


# ============================================================
# 4. 读取 + 预处理图片
# ============================================================

image_tensor, original_image, original_size = load_image(
    str(image_path),
    image_size=640,
    device=device,
)

print()

print(
    "original size:",
    original_size,
)

print(
    "model input:",
    image_tensor.shape,
)


# ============================================================
# 5. YOLO 前向传播
# ============================================================

with torch.no_grad():

    predictions = model(
        image_tensor
    )


print()

print(
    "Raw predictions:"
)

for i, p in enumerate(
    predictions
):

    print(
        f"P{i + 3}:",
        p.shape,
    )


# ============================================================
# 6. 解码预测
# ============================================================

boxes, scores, class_ids, class_scores = decode_predictions(
    predictions,
)


print()

print(
    "Decoded:"
)

print(
    "boxes :",
    boxes.shape,
)

print(
    "scores:",
    scores.shape,
)


# ============================================================
# 7. NMS
# ============================================================

results = non_max_suppression(
    boxes,
    class_scores,
    conf_threshold=0.25,
    iou_threshold=0.45,
)

# batch 中第一张图片
detections = results[0]


print()

print(
    "detections:",
    detections.shape,
)

print(
    detections
)


# ============================================================
# 8. 把检测框画到原始图片
# ============================================================

result_image = draw_detections(
    original_image,
    detections,
    input_size=640,
)


# ============================================================
# 9. 保存结果
# ============================================================

output_path = Path(
    "result.jpg"
)

result_image.save(
    output_path
)


print()

print(
    f"Saved result: {output_path}"
)