from pathlib import Path

import numpy as np
import torch
from PIL import Image

from PIL import ImageDraw
def load_image(
    image_path: str,
    image_size: int = 640,
    device: str = "cpu",
):
    """
    读取图片并转换成模型输入 Tensor。

    return:
        tensor:
            [1, 3, H, W]

        original_image:
            PIL.Image

        original_size:
            (width, height)
    """

    image = Image.open(image_path).convert("RGB")

    original_image = image.copy()

    original_width, original_height = image.size

    # resize
    image = image.resize(
        (image_size, image_size)
    )

    # PIL -> numpy
    image = np.array(image)

    # [H, W, C]
    # ->
    # [C, H, W]
    image = image.transpose(2, 0, 1)

    # numpy -> tensor
    image = torch.from_numpy(image)

    image = image.float()

    # 0~255 -> 0~1
    image = image / 255.0

    # [3,H,W]
    # ->
    # [1,3,H,W]
    image = image.unsqueeze(0)

    image = image.to(device)

    return (
        image,
        original_image,
        (original_width, original_height),
    )

def draw_detections(
    image,
    detections,
    input_size=640,
):
    """
    image:
        PIL.Image

    detections:
        [N, 6]

        每一行：
        x1, y1, x2, y2, confidence, class_id
    """

    draw = ImageDraw.Draw(image)

    original_width, original_height = image.size

    scale_x = original_width / input_size
    scale_y = original_height / input_size

    for det in detections:

        x1, y1, x2, y2, conf, cls = det.tolist()

        # 从 640×640 映射回原始图片
        x1 *= scale_x
        x2 *= scale_x

        y1 *= scale_y
        y2 *= scale_y

        draw.rectangle(
            [x1, y1, x2, y2],
            width=3,
        )

        text = f"class {int(cls)} {conf:.2f}"

        draw.text(
            (x1, y1),
            text,
        )

    return image