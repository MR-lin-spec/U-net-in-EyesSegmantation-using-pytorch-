import os
import shutil
import torchvision
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from utils import show_img,is_Loader_working,get_file_name    
from PIL import Image
from torchvision import transforms, datasets, models
import torchvision.transforms as T
import torch.nn as nn
import torch
from network.Unetmodel import UNet
import torch.utils.data as data
import glob 
import cv2
#显示图片，用于处理完图片路径后，查看图片是否正确
# ------------------ Dataset ------------------
class EyeDataset(data.Dataset):
    def __init__(self, img_paths, mask_paths, img_size=(224, 224), augment=False):
        self.img_paths = img_paths
        self.mask_paths = mask_paths
        self.img_size = img_size
        self.augment = augment
        assert len(img_paths) == len(mask_paths)

    def __len__(self):
        return len(self.img_paths)

    # ---------- 轻量 cv2 增强 ----------
    def _augment(self, img, mask):
        h, w = img.shape[:2]

        # 1. 同步水平翻转
        if np.random.rand() > 0.5:
            img = cv2.flip(img, 1)
            mask = cv2.flip(mask, 1)

        # 2. 同步小角度旋转（-10~10°）
        angle = np.random.uniform(-10, 10)
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT_101)
        mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_REFLECT_101)

        # 3. 亮度扰动（查表实现，0.8~1.2 倍）
        alpha = np.random.uniform(0.8, 1.2)
        table = np.clip(np.arange(256) * alpha, 0, 255).astype(np.uint8)
        img = cv2.LUT(img, table)
         # 4. 【新增】纹理增强：USM
        if np.random.rand() > 0.5:
            sigma = np.random.choice([1, 2])          # 轻量：只试 1 或 2
            amount = np.random.uniform(0.3, 0.7)      # 强度
            blur = cv2.GaussianBlur(img, (0, 0), sigma)
            img = cv2.addWeighted(img, 1 + amount, blur, -amount, 0)
        return img, mask

    def __getitem__(self, idx):
        # 1. 读图：RGB 图，灰度 mask
        img = cv2.imread(self.img_paths[idx])[:, :, ::-1]  # BGR→RGB
        mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)

        # 2. 同步 resize
        img = cv2.resize(img, self.img_size, interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, self.img_size, interpolation=cv2.INTER_NEAREST)

        # 3. 增强
        if self.augment:
            img, mask = self._augment(img, mask)

        # 4. 归一化 + Tensor
        img = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
        mask = torch.from_numpy(mask).long()
        mask = (mask > 127).long()          # 0/1 二值

        return img, mask
