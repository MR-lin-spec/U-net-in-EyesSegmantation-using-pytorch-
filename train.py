#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FIVES 眼底血管分割训练入口
"""
import os
import glob
import argparse
import torch
from network.Unetmodel import UNet
import trainer

def get_args():
    parser = argparse.ArgumentParser(description='Train UNet on FIVES')
    # 数据
    parser.add_argument('--root_path', type=str,
                        default='./Eyes_Segmentation', help='FIVES 根目录')
    parser.add_argument('--train_img_dir', type=str,
                        default='train\Original', help='train images 子目录')
    parser.add_argument('--train_mask_dir', type=str,
                        default='train\Ground_truth', help='train masks 子目录')
    # 训练超参
    parser.add_argument('--img_size', type=int, default=224, help='输入分辨率')
    parser.add_argument('--num_classes', type=int, default=1, help='输出通道数')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--max_epochs', type=int, default=200)
    parser.add_argument('--base_lr', type=float, default=1e-2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n_gpu', type=int, default=torch.cuda.device_count(),
                        help='GPU 数量，<=0 则使用 CPU')
    # 日志/权重
    parser.add_argument('--exp_name', type=str, default='FIVES_Unet',
                        help='实验名称，权重将保存在 ./exp/{exp_name}/')
    return parser.parse_args()

def create_path_lists(root, img_dir, mask_dir):
    """返回排序后的绝对路径 list"""
    img_path  = os.path.join(root, img_dir, '*')
    mask_path = os.path.join(root, mask_dir, '*')
    """
    print('img_path :', img_path)
    print('mask_path:', mask_path)
    print('img_path数量：',len(img_path))
    print('mask_path数量：',len(mask_path))
    """

    imgs  = sorted(glob.glob(img_path))
    masks = sorted(glob.glob(mask_path))
    """
    print('img数量：',len(imgs))
    print('mask数量：',len(masks))
    """

    imgs=imgs[:600]
    assert len(imgs) == len(masks) and len(imgs) > 0, '图像与 mask 数量不匹配'
    return imgs, masks

def main():
    args = get_args()
    torch.manual_seed(args.seed)
    # 1. 准备数据列表
    args.train_imgs, args.train_masks = create_path_lists(
        args.root_path, args.train_img_dir, args.train_mask_dir)

    # 2. 模型
    model = UNet(in_ch=3, out_ch=args.num_classes)

    # 3. 实验目录
    snapshot_path = f'./exp/{args.exp_name}'
    os.makedirs(snapshot_path, exist_ok=True)

    # 4. 开训
    trainer.trainer_eyes(args, model, snapshot_path)
    print('All done!')

if __name__ == '__main__':
    main()