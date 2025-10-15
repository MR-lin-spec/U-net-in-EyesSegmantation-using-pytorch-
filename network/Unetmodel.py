import torch as th
from torch import nn
from torch.utils import data
from torchvision import models
import torchvision.transforms as T
from PIL import Image
import os
import numpy as np
class DownSample(nn.Module):
    def __init__(self,in_ch,out_ch):
        super(DownSample,self).__init__()
        self.conv_relu=nn.Sequential(
            nn.Conv2d(in_channels=in_ch,out_channels=out_ch,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=out_ch,out_channels=out_ch,kernel_size=3,padding=1),
            nn.ReLU()
        )
        self.pool=nn.MaxPool2d(kernel_size=2)
    def forward(self,x,is_pool=True):
        if is_pool:
            x=self.pool(x)
        #注意了，这里是先下采样后卷积，后面模型搭建对于is_pool的设定是依据这逻辑的
        x=self.conv_relu(x)
        return x
#定义上采样模块
class UpSample(nn.Module):
    def __init__(self,in_ch,out_ch):
        super(UpSample,self).__init__()
        self.up=nn.ConvTranspose2d(in_channels=in_ch,out_channels=out_ch,kernel_size=2,stride=2)
        self.conv_relu=nn.Sequential(
            nn.Conv2d(in_channels=in_ch,out_channels=out_ch,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=out_ch,out_channels=out_ch,kernel_size=3,padding=1),
            nn.ReLU()
        )
    def forward(self,x1,x2):
        x1=self.up(x1)
        #拼接
        x=th.cat([x2,x1],dim=1)
        x=self.conv_relu(x)
        return x
#定义U-net模型
class UNet(nn.Module):
    def __init__(self,in_ch,out_ch):
        super(UNet,self).__init__()
        self.down1=DownSample(in_ch,64)
        self.down2=DownSample(64,128)
        self.down3=DownSample(128,256)
        self.down4=DownSample(256,512)
        self.middle=DownSample(512,1024)
        self.up1=UpSample(1024,512)
        self.up2=UpSample(512,256)
        self.up3=UpSample(256,128)
        self.up4=UpSample(128,64)
        self.final_conv=nn.Conv2d(in_channels=64,out_channels=out_ch,kernel_size=1)
    def forward(self,x):
        x1=self.down1(x,is_pool=False)#64
        x2=self.down2(x1)#128
        x3=self.down3(x2)#256
        x4=self.down4(x3)#512
        x5=self.middle(x4)#1024
        x=self.up1(x5,x4)#512
        x=self.up2(x,x3)#256
        x=self.up3(x,x2)#128
        x=self.up4(x,x1)#64
        x=self.final_conv(x)
        return x
    

        