import torch
from .nms import box_area, box_iou,nms,non_max_suppression

__all__=["box_area","nms","non_max_suppression"]
def xywh2xyxy(boxes):
    """
    将边界框格式从：

        (cx, cy, w, h)

    转换成：

        (x1, y1, x2, y2)

    boxes 最后一维必须是 4。
    """

    output = boxes.clone()

    cx = boxes[..., 0]
    cy = boxes[..., 1]
    w = boxes[..., 2]
    h = boxes[..., 3]

    output[..., 0] = cx - w / 2
    output[..., 1] = cy - h / 2
    output[..., 2] = cx + w / 2
    output[..., 3] = cy + h / 2

    return output


def make_grid(
    height,
    width,
    device=None,
    dtype=None,
):
    """
    创建 feature map 对应的网格坐标。

    例如：

        H = 2
        W = 3

    得到：

        (x, y)

        (0,0) (1,0) (2,0)
        (0,1) (1,1) (2,1)

    返回：

        [H, W, 2]

    最后一维：

        [..., 0] -> x
        [..., 1] -> y
    """

    y = torch.arange(
        height,
        device=device,
        dtype=dtype,
    )

    x = torch.arange(
        width,
        device=device,
        dtype=dtype,
    )

    grid_y, grid_x = torch.meshgrid(
        y,
        x,
        indexing="ij",
    )

    grid = torch.stack(
        [grid_x, grid_y],
        dim=-1,
    )

    return grid


def clip_boxes(
    boxes,
    image_size,
):
    """
    防止预测框超出图片范围。

    boxes:
        [..., 4]
        格式为 x1, y1, x2, y2

    image_size:
        (height, width)
    """

    height, width = image_size

    boxes[..., 0].clamp_(
        min=0,
        max=width - 1,
    )

    boxes[..., 1].clamp_(
        min=0,
        max=height - 1,
    )

    boxes[..., 2].clamp_(
        min=0,
        max=width - 1,
    )

    boxes[..., 3].clamp_(
        min=0,
        max=height - 1,
    )

    return boxes


def decode_predictions(
    outputs,
    strides=(8, 16, 32),
    nc=80,
    image_size=(640, 640),
):
    """
    将 Detection Head 的三个尺度输出
    解码成原图坐标。

    outputs:

        [
            [B, nc+4, 80, 80],
            [B, nc+4, 40, 40],
            [B, nc+4, 20, 20]
        ]

    当前教学版约定：

        channel 0 -> tx
        channel 1 -> ty
        channel 2 -> tw
        channel 3 -> th

        channel 4: -> class logits

    返回：

        boxes:
            [B, N, 4]

        scores:
            [B, N]

        class_ids:
            [B, N]

        class_scores:
            [B, N, nc]

    当输入为 640x640 时：

        N = 80*80 + 40*40 + 20*20
          = 8400
    """

    all_boxes = []
    all_class_scores = []

    if len(outputs) != len(strides):
        raise ValueError(
            "outputs 和 strides 的数量必须一致"
        )

    for output, stride in zip(
        outputs,
        strides,
    ):

        # --------------------------------------
        # output:
        # [B, nc+4, H, W]
        # --------------------------------------

        batch_size, channels, height, width = (
            output.shape
        )

        expected_channels = nc + 4

        if channels != expected_channels:
            raise ValueError(
                f"Detection 输出通道数错误："
                f"得到 {channels}，"
                f"应该是 {expected_channels}"
            )

        # ======================================
        # 1. 取 bbox 的四个 raw 参数
        # ======================================

        box_raw = output[
            :,
            0:4,
            :,
            :
        ]

        # [B, 4, H, W]
        #
        # 转成：
        #
        # [B, H, W, 4]

        box_raw = box_raw.permute(
            0,
            2,
            3,
            1,
        )


        # ======================================
        # 2. 取类别预测
        # ======================================

        cls_raw = output[
            :,
            4:,
            :,
            :
        ]

        # [B, nc, H, W]
        #
        # ->
        #
        # [B, H, W, nc]

        cls_raw = cls_raw.permute(
            0,
            2,
            3,
            1,
        )

        # raw logits
        # ->
        # 0~1 类别分数

        class_scores = torch.sigmoid(
            cls_raw
        )


        # ======================================
        # 3. 创建网格
        # ======================================

        grid = make_grid(
            height,
            width,
            device=output.device,
            dtype=output.dtype,
        )

        # grid:
        #
        # [H, W, 2]
        #
        # 加 batch 维度：
        #
        # [1, H, W, 2]

        grid = grid.unsqueeze(0)


        # ======================================
        # 4. 解码 bbox 中心
        # ======================================

        tx_ty = box_raw[
            ...,
            0:2
        ]

        # sigmoid 后：
        #
        # 0 < offset < 1

        offset = torch.sigmoid(
            tx_ty
        )

        # 当前 feature map 位置
        # +
        # 网络预测偏移
        #
        # 再乘 stride
        #
        # 得到原图 pixel 坐标

        center_xy = (
            grid + offset
        ) * stride


        # ======================================
        # 5. 解码 bbox 宽高
        # ======================================

        tw_th = box_raw[
            ...,
            2:4
        ]

        # 防止 exp 数值爆炸
        tw_th = torch.clamp(
            tw_th,
            min=-10,
            max=10,
        )

        box_wh = torch.exp(
            tw_th
        ) * stride


        # ======================================
        # 6. 组合 xywh
        # ======================================

        boxes_xywh = torch.cat(
            [
                center_xy,
                box_wh,
            ],
            dim=-1,
        )

        # [B, H, W, 4]


        # ======================================
        # 7. xywh -> xyxy
        # ======================================

        boxes_xyxy = xywh2xyxy(
            boxes_xywh
        )


        # ======================================
        # 8. 展平空间维度
        # ======================================

        boxes_xyxy = boxes_xyxy.reshape(
            batch_size,
            -1,
            4,
        )

        # [B, H*W, 4]


        class_scores = class_scores.reshape(
            batch_size,
            -1,
            nc,
        )

        # [B, H*W, nc]


        all_boxes.append(
            boxes_xyxy
        )

        all_class_scores.append(
            class_scores
        )


    # ==========================================
    # 9. 三个尺度拼起来
    # ==========================================

    boxes = torch.cat(
        all_boxes,
        dim=1,
    )

    class_scores = torch.cat(
        all_class_scores,
        dim=1,
    )

    # 640×640 时：
    #
    # boxes:
    # [B, 8400, 4]
    #
    # class_scores:
    # [B, 8400, 80]


    # ==========================================
    # 10. 找每个候选框得分最高的类别
    # ==========================================

    scores, class_ids = torch.max(
        class_scores,
        dim=-1,
    )

    # scores:
    # [B, 8400]
    #
    # class_ids:
    # [B, 8400]


    # ==========================================
    # 11. 限制到图片范围
    # ==========================================

    boxes = clip_boxes(
        boxes,
        image_size,
    )


    return (
        boxes,
        scores,
        class_ids,
        class_scores,
    )