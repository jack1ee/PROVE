# Adapted from DETR. Copyright (c) Facebook, Inc. and its affiliates.
"""Temporal interval geometry."""

import torch


def box_cl_to_xy(boxes):
    center, length = boxes.unbind(-1)
    return torch.stack((center - 0.5 * length, center + 0.5 * length), dim=-1)


def box_iou(boxes1, boxes2):
    area1 = boxes1[:, 1] - boxes1[:, 0]
    area2 = boxes2[:, 1] - boxes2[:, 0]
    start = torch.max(boxes1[:, None, 0], boxes2[:, 0])
    end = torch.min(boxes1[:, None, 1], boxes2[:, 1])
    inter = (end - start).clamp(min=0)
    union = area1[:, None] + area2 - inter
    iou = inter / (union + 1e-5)
    return iou, union


def generalized_box_iou(boxes1, boxes2):
    """
    Generalized IoU from https://giou.stanford.edu/

    Intervals use [start, end] coordinates.

    Returns a [N, M] pairwise matrix, where N = len(boxes1)
    and M = len(boxes2)
    """
    assert (boxes1[:, 1:] >= boxes1[:, :1]).all(), "Intervals must be ordered."
    assert (boxes2[:, 1:] >= boxes2[:, :1]).all(), "Intervals must be ordered."
    iou, union = box_iou(boxes1, boxes2)
    start = torch.min(boxes1[:, None, 0], boxes2[:, 0])
    end = torch.max(boxes1[:, None, 1], boxes2[:, 1])
    enclosed = (end - start).clamp(min=0)
    return iou - (enclosed - union) / (enclosed + 1e-5)
