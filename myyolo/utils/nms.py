import torch
def box_area(boxes):

    width=(boxes[:,2]-boxes[:,0]).clamp(min=0)
    height=(boxes[:,3]-boxes[:,1]).clamp(min=0)

    return width*height

def box_iou(box1,box2):

    area1=box_area(box1)
    area2=box_area(box2)

    left_top=torch.maximum(
        box1[:,None,:2],
        box2[None,:,:2],
    )
    right_bottom = torch.minimum(
        box1[:,None,2:],
        box2[None,:,2:]
    )

    wh=(right_bottom-left_top).clamp(min=0)

    intersection = wh[...,0]*wh[...,1]

    union =(
        area1[:,None]
        +area2[None,:]
        -intersection
    )

    iou = intersection/(union+1e-7)

    return iou

def nms(boxes,scores,iou_threshold=0.5):

    if boxes.numel()==0:
        return torch.empty(
            (0,),
            dtype=torch.long,
            device=boxes.device,
        )
    
    order = scores.argsort(descending =True)
    keep=[]
    while order.numel()>0:
        current = order[0]

        keep.append(current)
        if order.numel()==1:
            break

        remaining = order[1:]

        ious =box_iou(
            boxes[current].unsqueeze(0),
            boxes[remaining],
        )
        ious = ious.squeeze(0)
        mask = ious<= iou_threshold
        order = remaining[mask]

    return torch.stack(keep)
def non_max_suppression(
        boxes,
        scores,
        conf_threshold=0.25,
        iou_threshold=0.45,
):
    
    batch_size = boxes.shape[0]
    resluts = []

    for b in range(batch_size):
        box= boxes[b]
        score =scores[b]

        confidence ,class_id =score.max(dim=1)

        mask = confidence >= conf_threshold

        box= box[mask]

        confidence = confidence[mask]

        class_id = class_id[mask]

        if box.numel()==0:
            resluts.append(
                torch.empty(
                    (0,6),
                    device=boxes.device,
                )
            )
            continue

        final_boxes = []

        unique_classes = class_id.unique()

        for cls in unique_classes:
            cls_mask=class_id==cls
            cls_boxes= box[cls_mask]
            cls_scores=confidence[cls_mask]

            keep = nms(
                cls_boxes,
                cls_scores,
                iou_threshold=iou_threshold,
            )
            kept_boxes=cls_boxes[keep]
            kept_scores=cls_scores[keep]

            kept_classes=torch.full(
                (len(keep),1),
                cls.item(),
                device=boxes.device,
                dtype=kept_boxes.dtype,
            )
            detection= torch.cat(
                [
                    kept_boxes,
                    kept_scores[:,None],
                    kept_classes,
                ],
                dim=1,
            )
            final_boxes.append(detection)

        if len(final_boxes)>0:
            final_boxes=torch.cat(
                final_boxes,
                dim=0,
            )
            order =final_boxes[:,4].argsort(
                descending = True
            )
            final_boxes= final_boxes[order]
        else:
            final_boxes=torch.empty(
                (0,6),
                device=boxes.device,
            )
        resluts.append(final_boxes)

    return resluts