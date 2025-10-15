import os
import shutil
import torchvision
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import glob
import torch
from PIL import Image
import torchvision.transforms as T
import torch.utils.data as data

#显示图片，用于处理完图片路径后，查看图片是否正确
def show_img(path='', title='Image'):
    plt.figure(figsize=(12,12))
    for i,v in enumerate(path):
        image=Image.open(v)
        plt.subplot(2,3,i+1)
        plt.imshow(image)

#快捷分割图片方式，不需要使用split等方法
def get_file_name(file_dir):
    # 提取文件名
    filename = os.path.basename(file_dir)  # 得到 文件名
    return filename
#测试DataLoader是否可以正常工作
def is_Loader_working(dataloader):
    #idx_to_name:标签到名称的映射字典
    try:
        image_batch,label_batch=next(iter(dataloader)) #去除一共批次的数据
        #展示部分数据
        plt.figure(figsize=(12,12))
        for i,(image,label) in enumerate(zip(image_batch[:6],label_batch[:6])):
            image=image.permute(1,2,0)#图片尺寸转换
            plt.subplot(2,3,i+1)
            plt.imshow(image)
        print("DataLoader is working correctly.")
        return True
    except Exception as e:
        print(f"DataLoader encountered an error: {e}")
        return False
    
def File_Process(
        base_dir:str,
        train_path_name:str,
        test_path_name:str,
        train_mask_name:str,
        test_mask_name:str)->tuple:
    #创建文件路径
    train_dir=os.path.join(base_dir,train_path_name)
    test_dir=os.path.join(base_dir,test_path_name)
    #创建mask：图像标签路径
    train_mask_dir=os.path.join(base_dir,train_mask_name)
    test_mask_dir=os.path.join(base_dir,test_mask_name)
    #验证是否创建成功
    print(f"Train image path: {train_dir}\nTest image path: {test_dir}")
    print(f"Train mask path: {train_mask_dir}\nTest mask path: {test_mask_dir}")
    #提取文件夹中所有图像路径
    image_train_path=glob.glob(train_dir+'\*')
    image_test_path=glob.glob(test_dir+'\*')
    label_train_path=glob.glob(train_mask_dir+'\*')
    label_test_path=glob.glob(test_mask_dir+'\*')
    return image_train_path,image_test_path,label_train_path,label_test_path
