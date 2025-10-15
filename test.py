#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FIVES 眼底血管分割 测试脚本
Usage:
    python test.py --root_path ./Eyes_Segmentation --weights ./exp/FIVES_Unet/best_model.pth
"""
import argparse
import logging
import os
import random
import sys
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch.backends.cudnn as cudnn

# 1. 加入项目路径（保证下面 import 能找到）
sys.path.append(os.path.join(os.path.dirname(__file__)))
from network.Unetmodel import UNet
from data.UnetDataset import EyeDataset

# ---------- 参数 ----------
parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str,
                    default='./Eyes_Segmentation', help='FIVES 根目录')
parser.add_argument('--test_img_dir', type=str,
                    default='test/Original', help='test images 子目录')
parser.add_argument('--test_mask_dir', type=str,
                    default='test/Ground_truth', help='test masks 子目录')

parser.add_argument('--img_size', type=int, default=224, help='输入分辨率')
parser.add_argument('--num_classes', type=int, default=1, help='输出通道数')
parser.add_argument('--batch_size', type=int, default=16, help='batch_size')
parser.add_argument('--n_gpu', type=int, default=1, help='GPU 数量')

parser.add_argument('--weights', type=str,
                    default='./exp/FIVES_Unet/best_model.pth', help='待加载权重')
parser.add_argument('--save_pred', action='store_true',
                    help='是否把预测概率图保存到 --save_dir')
parser.add_argument('--save_dir', type=str,
                    default='./predictions', help='预测结果保存路径')

parser.add_argument('--seed', type=int, default=42, help='随机种子')
parser.add_argument('--deterministic', type=int, default=1,
                    help='1=确定性推理')
args = parser.parse_args()


# ---------- 工具 ----------
def calc_metric(pred, mask):
    """单张图计算 dice & iou"""
    pred, mask = pred.flatten(), mask.flatten()
    inter = (pred * mask).sum()
    union = pred.sum() + mask.sum()
    dice = (2. * inter + 1e-8) / (union + 1e-8)
    iou  = (inter + 1e-8) / (union - inter + 1e-8)
    return dice.item(), iou.item()


@torch.no_grad()
def inference(model, dataloader, save_dir=None):
    model.eval()
    dice_sum = iou_sum = num = 0

    # 拿到 dataset 对象，方便后面取原始路径
    dataset = dataloader.dataset
    bs = dataloader.batch_size

    pbar = tqdm(dataloader, total=len(dataloader), ncols=80)
    for batch_idx, (images, masks) in enumerate(pbar):
        images = images.cuda()
        masks  = masks.cuda()

        outputs = model(images)            # N1HW
        probs   = torch.sigmoid(outputs).squeeze(1)  # NHW
        preds   = (probs > 0.5).float()

        # 逐样本算指标 + 写图
        for i in range(images.size(0)):
            # 全局下标 = 当前 batch 起始下标 + 样本在 batch 内偏移
            global_idx = batch_idx * bs + i
            # 防止最后一个 batch 越界
            if global_idx >= len(dataset):
                break

            # 计算指标
            dice, iou = calc_metric(preds[i], masks[i])
            dice_sum += dice
            iou_sum  += iou
            num += 1

            # 需要写图时，自己拼文件名
            if save_dir:
                prob_np = probs[i].cpu().numpy()
                # 从 dataset 里拿原始路径，再取纯文件名
                ori_path = dataset.img_paths[global_idx]
                fname = os.path.basename(ori_path)          # xxx.png
                save_name = fname.replace('.png', '_pred.png')
                save_path = os.path.join(save_dir, save_name)

                os.makedirs(save_dir, exist_ok=True)
                cv2.imwrite(save_path, (prob_np * 255).astype(np.uint8))

        pbar.set_postfix({'meanDice': f'{dice_sum/num:.4f}',
                          'meanIoU':  f'{iou_sum/num:.4f}'})
    return dice_sum / num, iou_sum / num


# ---------- 主流程 ----------
def main():
    # 1. 随机种子
    if args.deterministic:
        cudnn.benchmark = False
        cudnn.deterministic = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    # 2. 数据集
    img_dir  = os.path.join(args.root_path, args.test_img_dir)
    mask_dir = os.path.join(args.root_path, args.test_mask_dir)
    img_paths  = sorted([os.path.join(img_dir,  f) for f in os.listdir(img_dir)])
    mask_paths = sorted([os.path.join(mask_dir, f) for f in os.listdir(mask_dir)])
    assert len(img_paths) == len(mask_paths) and len(img_paths) > 0, '测试集图片与 mask 数量不匹配'

    test_set = EyeDataset(img_paths, mask_paths,
                          img_size=(args.img_size, args.img_size),
                          augment=False)
    test_loader = DataLoader(test_set,
                             batch_size=args.batch_size,
                             shuffle=False,
                             num_workers=4,
                             pin_memory=True)

    # 3. 模型
    model = UNet(in_ch=3, out_ch=args.num_classes)
    if args.n_gpu > 1:
        model = nn.DataParallel(model)
    model = model.cuda()

    # 4. 加载权重
    assert os.path.isfile(args.weights), f'权重文件不存在: {args.weights}'
    state = torch.load(args.weights, map_location='cpu')
    model.load_state_dict(state if 'module.' in list(state.keys())[0]
                           else {f'module.{k}': v for k, v in state.items()}
                           if args.n_gpu > 1 else state)

    # 5. 日志
    os.makedirs('./test_log', exist_ok=True)
    log_file = f'./test_log/test_{os.path.basename(args.weights).replace(".pth", "")}.txt'
    logging.basicConfig(level=logging.INFO,
                        format='[%(asctime)s] %(message)s',
                        datefmt='%H:%M:%S',
                        handlers=[
                            logging.FileHandler(log_file),
                            logging.StreamHandler(sys.stdout)
                        ])
    logging.info(str(args))

    # 6. 推理
    save_path = args.save_dir if args.save_pred else None
    dice, iou = inference(model, test_loader, save_path)

    logging.info(f'Test finished!  meanDice = {dice:.4f}  meanIoU = {iou:.4f}')
    print('All done!')


if __name__ == '__main__':
    main()