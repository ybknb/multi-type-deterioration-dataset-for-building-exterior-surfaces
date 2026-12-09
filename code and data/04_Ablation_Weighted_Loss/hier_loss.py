#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
Hierarchically weighted Focal-CIoU loss
The default YOLOv11n loss framework (classification loss + DFL) is kept unchanged,
and only the bounding-box regression term is weighted along several dimensions.

Core module of the method.

Modulation strategy:
1. hard-example focusing (wf): wf = (1 - exp(-L_CIoU))^gamma, gamma = 2.0
2. scale stratification (ws): small (<32^2) 1.6; medium 1.0; large (>96^2) 0.7
3. class adaptation (wc): crack 1.8; mold 1.5; seepage 1.0; spalling 0.6

Final regression loss:
L_box = (1/N) Σ_k wf(k) · ws(k) · wc(k) · L_CIoU(k)
(the target-quality weight Si comes from the assignment stage)

Author: the authors of this package
Version: 1.1
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class HierarchicalFocalCIoULoss(nn.Module):
    """
    Hierarchically weighted Focal-CIoU loss

    This loss extends the standard CIoU loss with three weighting mechanisms:

    1. Hard-example mining:
       - a focal factor increases the weight of hard examples
       - wf = L_CIoU^γ
       - γ=2.0

    2. Scale-aware weighting:
       - small objects (<32^2): 1.6
       - medium objects: 1.0
       - large objects (>96^2): 0.7

    3. Class-aware weighting:
       - a different weight for each class
       - mitigates class imbalance
       - crack: 1.8 (the hardest class)
       - mold: 1.5
       - seepage: 1.0
       - spalling: 0.6

    Args:
        gamma (float): focusing parameter, default 2.0
        class_weights (dict): per-class weights; None uses the defaults
    """

    def __init__(self, gamma=2.0, class_weights=None):
        super(HierarchicalFocalCIoULoss, self).__init__()
        self.gamma = gamma
        self.class_weights = class_weights or {
            0: 1.0,   # seep
            1: 1.0,   # paint_falling
            2: 1.8,   # crack
            3: 0.6,   # board_exposed
            4: 0.6,   # board_falling
            5: 1.0,   # bubbling
            6: 1.5,   # blooming
        }

    def calc_ciou(self, box1, box2):
        """
        Compute the Complete IoU (CIoU)

        Args:
            box1 (torch.Tensor): predicted boxes [N, 4] (x1, y1, x2, y2)
            box2 (torch.Tensor): target boxes [N, 4] (x1, y1, x2, y2)

        Returns:
            tuple: (ciou, iou) - the CIoU value and the IoU
        """
        b1_x1, b1_y1, b1_x2, b1_y2 = box1[..., 0], box1[..., 1], box1[..., 2], box1[..., 3]
        b2_x1, b2_y1, b2_x2, b2_y2 = box2[..., 0], box2[..., 1], box2[..., 2], box2[..., 3]

        inter_x1 = torch.max(b1_x1, b2_x1)
        inter_y1 = torch.max(b1_y1, b2_y1)
        inter_x2 = torch.min(b1_x2, b2_x2)
        inter_y2 = torch.min(b1_y2, b2_y2)

        inter_area = (inter_x2 - inter_x1).clamp(0) * (inter_y2 - inter_y1).clamp(0)

        b1_area = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
        b2_area = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)

        iou = inter_area / (b1_area + b2_area - inter_area + 1e-7)

        enlosing_x1 = torch.min(b1_x1, b2_x1)
        enlosing_y1 = torch.min(b1_y1, b2_y1)
        enlosing_x2 = torch.max(b1_x2, b2_x2)
        enlosing_y2 = torch.max(b1_y2, b2_y2)
        enlosing_area = (enlosing_x2 - enlosing_x1) * (enlosing_y2 - enlosing_y1)

        b1_cx = (b1_x1 + b1_x2) / 2
        b1_cy = (b1_y1 + b1_y2) / 2
        b2_cx = (b2_x1 + b2_x2) / 2
        b2_cy = (b2_y1 + b2_y2) / 2

        center_dist = (b1_cx - b2_cx) ** 2 + (b1_cy - b2_cy) ** 2
        diagonal_dist = (enlosing_x2 - enlosing_x1) ** 2 + (enlosing_y2 - enlosing_y1) ** 2 + 1e-7

        v = 4 / math.pi ** 2 * (torch.atan(b2_x2 - b2_x1) - torch.atan(b1_x2 - b1_x1)) ** 2
        alpha = v / (1 - iou + v + 1e-7)

        ciou = iou - center_dist / diagonal_dist - alpha * v

        return ciou, iou

    def get_scale_weight(self, boxes):
        """
        Scale weight from the target-box area

        Args:
            boxes (torch.Tensor): target boxes [N, 4] (x1, y1, x2, y2)

        Returns:
            torch.Tensor: scale weights [N]
        """
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        weights = torch.ones_like(areas, dtype=torch.float32)
        weights[areas < 32 * 32] = 1.6
        weights[areas > 96 * 96] = 0.7
        return weights

    def get_class_weight(self, class_ids):
        """
        Class weight from the class ids

        Args:
            class_ids (torch.Tensor): class ids [N]

        Returns:
            torch.Tensor: class weights [N]
        """
        weights = torch.ones(len(class_ids), device=class_ids.device, dtype=torch.float32)
        for i, cls_id in enumerate(class_ids):
            if int(cls_id) in self.class_weights:
                weights[i] = self.class_weights[int(cls_id)]
        return weights

    def get_focal_weight(self, lciou):
        """
        Focal weight

        Args:
            lciou (torch.Tensor): CIoU losses [N]

        Returns:
            torch.Tensor: focal weights [N]
        """
        return (1.0 - torch.exp(-lciou.clamp(min=0))) ** self.gamma

    def forward(self, pred_boxes, target_boxes, class_ids=None, quality=None):
        """
        Forward pass: compute the loss

        Args:
            pred_boxes (torch.Tensor): predicted boxes [N, 4]
            target_boxes (torch.Tensor): target boxes [N, 4]
            class_ids (torch.Tensor, optional): class ids [N]
            quality (torch.Tensor, optional): target-quality weight Si from the assignment stage [N]

        Returns:
            tuple: (loss, info) - the loss value and a dictionary of diagnostics
        """
        ciou, iou = self.calc_ciou(pred_boxes, target_boxes)
        lciou = 1 - ciou

        wf = self.get_focal_weight(lciou)
        ws = self.get_scale_weight(target_boxes)

        if class_ids is not None:
            wc = self.get_class_weight(class_ids)
        else:
            wc = torch.ones(len(pred_boxes), device=pred_boxes.device, dtype=torch.float32)

        weights = wf * ws * wc
        if quality is not None:
            quality = quality.to(weights.device).float()
            if quality.numel() == weights.numel():
                weights = weights * quality
        loss = weights * lciou

        info = {
            'lciou': lciou.mean().item(),
            'wf': wf.mean().item(),
            'ws': ws.mean().item(),
            'wc': wc.mean().item(),
            'si': quality.mean().item() if quality is not None else 1.0,
            'iou': iou.mean().item(),
            'weights': weights.mean().item(),
        }

        return loss.mean(), info


class ShapeIoULoss(nn.Module):
    """
    Shape-aware IoU loss

    This loss accounts for shape differences between boxes in order to improve detection,
    which reduces background intrusion.

    Properties:
    1. standard IoU: the overlap area of the boxes
    2. shape loss: the difference in aspect ratio
    3. fusion: shape_iou = iou * (1 - shape_loss * 0.1)

    Args:
        None
    """

    def __init__(self):
        super(ShapeIoULoss, self).__init__()

    def forward(self, pred_boxes, target_boxes):
        """
        Forward pass: compute the loss

        Args:
            pred_boxes (torch.Tensor): predicted boxes [N, 4]
            target_boxes (torch.Tensor): target boxes [N, 4]

        Returns:
            torch.Tensor: the loss value
        """
        pred_x1, pred_y1, pred_x2, pred_y2 = pred_boxes[:, 0], pred_boxes[:, 1], pred_boxes[:, 2], pred_boxes[:, 3]
        target_x1, target_y1, target_x2, target_y2 = target_boxes[:, 0], target_boxes[:, 1], target_boxes[:, 2], target_boxes[:, 3]

        inter_x1 = torch.max(pred_x1, target_x1)
        inter_y1 = torch.max(pred_y1, target_y1)
        inter_x2 = torch.min(pred_x2, target_x2)
        inter_y2 = torch.min(pred_y2, target_y2)

        inter_area = (inter_x2 - inter_x1).clamp(0) * (inter_y2 - inter_y1).clamp(0)

        pred_area = (pred_x2 - pred_x1) * (pred_y2 - pred_y1)
        target_area = (target_x2 - target_x1) * (target_y2 - target_y1)

        union_area = pred_area + target_area - inter_area
        iou = inter_area / (union_area + 1e-7)

        pred_w = pred_x2 - pred_x1
        pred_h = pred_y2 - pred_y1
        target_w = target_x2 - target_x1
        target_h = target_y2 - target_y1

        shape_w = torch.abs(pred_w - target_w) / (torch.max(pred_w, target_w) + 1e-7)
        shape_h = torch.abs(pred_h - target_h) / (torch.max(pred_h, target_h) + 1e-7)
        shape_loss = 1 - torch.exp(-shape_w) * torch.exp(-shape_h)

        shape_iou = iou * (1 - shape_loss * 0.1)

        return (1 - shape_iou).mean()


class FocalLoss(nn.Module):
    """
    Focal loss for classification

    Handles class imbalance by down-weighting easy samples with a modulating factor,
    so that training focuses on hard samples.

    FL(pt) = -alpha_t * (1 - pt)^gamma * log(pt)

    Args:
        alpha (float): class weight, default 0.25
        gamma (float): modulating factor, default 2.0
    """

    def __init__(self, alpha=0.25, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target):
        """
        Forward pass: compute the loss

        Args:
            pred (torch.Tensor): predicted probabilities [N, C]
            target (torch.Tensor): target classes [N]

        Returns:
            torch.Tensor: the loss value
        """
        ce_loss = F.cross_entropy(pred, target, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


def test_loss_functions():
    """Smoke test for the loss modules."""
    print("=" * 60)
    print("testing the hierarchically weighted Focal-CIoU loss")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\ndevice: {device}")

    print("\n1. HierarchicalFocalCIoULoss:")
    criterion = HierarchicalFocalCIoULoss(gamma=2.0).to(device)
    pred_boxes = torch.randn(4, 4, device=device)
    target_boxes = torch.randn(4, 4, device=device)
    class_ids = torch.tensor([0, 2, 6, 3], device=device)

    loss, info = criterion(pred_boxes, target_boxes, class_ids)
    print(f"   loss: {loss.item():.4f}")
    print("   details:")
    for k, v in info.items():
        print(f"     - {k}: {v:.4f}")

    print("\n2. ShapeIoULoss:")
    shape_criterion = ShapeIoULoss().to(device)
    loss_shape = shape_criterion(pred_boxes, target_boxes)
    print(f"   loss: {loss_shape.item():.4f}")

    print("\n3. FocalLoss:")
    focal_criterion = FocalLoss().to(device)
    pred_logits = torch.randn(4, 7, device=device)
    target_cls = torch.tensor([0, 2, 6, 3], device=device)
    loss_focal = focal_criterion(pred_logits, target_cls)
    print(f"   loss: {loss_focal.item():.4f}")

    print("\n" + "=" * 60)
    print("loss module test passed")
    print("=" * 60)

    return True


if __name__ == "__main__":
    test_loss_functions()
