import torch

from myyolo.utils.ops import (
    box_iou,
    nms,
    non_max_suppression,
)


# ========================================
# 测试 box_iou
# ========================================

box1 = torch.tensor([
    [0.0, 0.0, 100.0, 100.0],
])

box2 = torch.tensor([
    [0.0, 0.0, 100.0, 100.0],
    [50.0, 50.0, 150.0, 150.0],
    [200.0, 200.0, 300.0, 300.0],
])

iou = box_iou(box1, box2)

print("IoU:")
print(iou)


# ========================================
# 测试 NMS
# ========================================

boxes = torch.tensor([
    [10.0, 10.0, 100.0, 100.0],
    [12.0, 12.0, 98.0, 98.0],
    [200.0, 200.0, 300.0, 300.0],
])

scores = torch.tensor([
    0.95,
    0.80,
    0.90,
])

keep = nms(
    boxes,
    scores,
    iou_threshold=0.5,
)

print()
print("NMS keep:")
print(keep)

print()
print("NMS boxes:")
print(boxes[keep])


# ========================================
# 测试完整 non_max_suppression
# ========================================

batch_boxes = torch.tensor([
    [
        [10.0, 10.0, 100.0, 100.0],
        [12.0, 12.0, 98.0, 98.0],
        [200.0, 200.0, 300.0, 300.0],
    ]
])

# 假设有两个类别
batch_scores = torch.tensor([
    [
        [0.95, 0.05],
        [0.80, 0.10],
        [0.10, 0.90],
    ]
])

results = non_max_suppression(
    batch_boxes,
    batch_scores,
    conf_threshold=0.25,
    iou_threshold=0.5,
)

print()
print("Final result:")
print(results[0])