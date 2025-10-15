# 这是U-net跑通的项目  
## 简介
我查看很多初学u-net，或者初学深度学习时，想要一个完整可以跑通的项目貌似不多，同时也没有很好的预训练权重，误打误撞自己跑成功了一个简单的U-net，也保存了预训练权重  
这一个项目主要怎对那些初学深度学习，想直接使用U-net权重的朋友，这里提供我训练好的权重文件，我将其命名为best_model.pth，在下面文件夹exp中

## 文件结构
```
|-- .git/
|-- __pycache__/
|-- data/  //存放数据处理dataset的逻辑
|-- exp/   //存放训练输出结果，对模型运行而言无意义
|-- network/   //存放模型结构
|-- output输出/  //这里你可以将模型输出截图保存，对模型运行而言无意义
|-- predictions/  //预测输出，对模型运行而言无意义，可以删了
|-- test_log/    //日志文件，运行时自动生成，对模型运行无意义
|-- The_Past_code/ //过去我在ipynb上跑的文件，可以用作学习参考，对模型运行而言无意义
|-- .gitattributes
|-- test.py 
|-- train.py   //存放如何训练模型的指令
|-- trainer.py  //存放具体训练逻辑
|-- utils.py   //一些功能性函数

```
## 配置环境
注意，我运行时候环境使用的是pytorch GPU版本
```
pip install -r requirements.txt
```



## 下载数据集  
**https://figshare.com/articles/figure/FIVES_A_Fundus_Image_Dataset_for_AI-based_Vessel_Segmentation/19688169/1**  
然后将数据集命名为以下格式  
```
├── Eyes_Segmentation                
    ├── test      
        |-- Original      原始图片
        |-- Ground_truth  mask图片
    ├── train           
        |-- Original
        |-- Ground_truth
```


## 运行环境  
注意数据集路径的设置  
**例如，我的数据集路径是这样**  
D:\Dataset\Eyes_Segmentation  

使用下列命令训练  

```
python train.py --root_path 使用你的下载好的数据集路径 
```

使用下列命令测试
```
python test.py --root_path 这里填写你的数据集路径 --weight 这里填写你的权重路径 --save_pred(这意思是是否保存预测的图片，如果没有--save_pred，则不会将预测的结果保存)
```
使用tensorboard  
```
tensorboard --logdir 这里填写你的项目根目录\exp\FIVES_Unet\log
```
