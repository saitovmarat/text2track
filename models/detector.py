import torch
from torch import nn, Tensor
from torchvision.ops import box_convert
from torchvision.transforms.functional import resize
from ultralytics.nn.tasks import DetectionModel
from ultralytics.cfg import get_cfg


class YOLODetector(nn.Module):
    def __init__(self, input_size: tuple[int, int]):
        super().__init__()
        self.input_size = input_size
        self.net = DetectionModel("yolo26n.yaml", nc=1)
        self.net.end2end = True
        self.net.args = get_cfg()
        
    def forward(self, images: list[Tensor]) -> list[dict[str, Tensor]]:
        frames = torch.stack([resize(frame, self.input_size) for frame in images])
        output = self.net(frames)
        
        if self.training:
            return output

        dets, _ = output
        input_h, input_w = self.input_size
        preds = []
        for image, det in zip(images, dets):
            h, w = image.shape[-2:]
            scale = det.new_tensor([w / input_w, h / input_h] * 2)
            preds.append({
                "boxes": det[:, :4] * scale,
                "scores": det[:, 4],
                "labels": det[:, 5].long(),
            })
            
        return preds
    
    def compute_loss(self, images: list[Tensor], targets: list[dict[str, Tensor]]) -> Tensor:
        boxes, labels, batch_idx = [], [], []
        
        for i, (image, target) in enumerate(zip(images, targets)):
            h, w = image.shape[-2:]
            xywh = box_convert(target["boxes"], "xyxy", "cxcywh")
            
            boxes.append(xywh / xywh.new_tensor([w, h, w, h]))
            labels.append(target["labels"].reshape(-1, 1))
            batch_idx.append(torch.full_like(target["labels"], i))
        
        batch = {
            "bboxes": torch.cat(boxes, dim=0),
            "cls": torch.cat(labels, dim=0),
            "batch_idx": torch.cat(batch_idx, dim=0),
        } 
        preds = self(images)
        
        loss, _ = self.net.loss(batch, preds=preds)
        return loss.sum()