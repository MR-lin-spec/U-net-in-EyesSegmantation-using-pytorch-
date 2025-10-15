import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import SGD
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import logging
import random
import time
# 1. import 改成顶级 torch.amp
from torch.amp import autocast, GradScaler   # 不再从 cuda.amp 导
# 2. 实例化时显式指定设备
scaler = GradScaler('cuda')                  # 或 GradScaler(device='cuda')



def worker_init_fn(worker_id):
    import random
    worker_seed = torch.initial_seed() % 2**31
    random.seed(worker_seed)

class DiceLoss(nn.Module):
    """
    2D 二分类 DiceLoss，专为 FIVES 眼底血管分割设计
    输入：
        pred: (N,1,H,W)  logits
        target: (N,H,W)  long 型，元素为 0 或 1
    输出：标量
    """
 
    def __init__(self, smooth=1e-5):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        # 1. 把 logits -> prob
        pred = torch.sigmoid(pred).squeeze(1)   # (N,H,W)

        # 2. 保证 target 也是 (N,H,W) 的 float
        target = target.float()

        # 3. 计算 Dice
        intersect = (pred * target).sum(dim=(1, 2))
        z_sum = pred.sum(dim=(1, 2))
        y_sum = target.sum(dim=(1, 2))
        dice = (2. * intersect + self.smooth) / (z_sum + y_sum + self.smooth)

        # 4. 返回 1-Dice（可逐样本平均，也可先求和再平均）
        return 1. - dice.mean()


  # 计算最优权重的损失函数
def calc_dice(model, data_loader):
    model.eval()
    dice_sum = cnt = 0
    with torch.no_grad():
        for img, msk in data_loader:
            img, msk = img.cuda(), msk.cuda()
            pred = torch.sigmoid(model(img)).squeeze(1)
            pred = (pred > 0.5).float()
            inter = (pred * msk).sum(dim=(1,2))
            union = pred.sum(dim=(1,2)) + msk.sum(dim=(1,2))
            dice  = (2 * inter + 1e-8) / (union + 1e-8)
            dice_sum += dice.sum().item()
            cnt  += dice.numel()
        model.train()
        return dice_sum / cnt



    
def trainer_eyes(args, model, snapshot_path):
    best_dice = 0.0          # 历史最佳
    best_iter=0  #历史最佳迭代次数
    epoch_inter=0.0
    epoch_union=0.0
    from data.UnetDataset import EyeDataset
    logging.basicConfig(
        level=logging.INFO,                
        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S',
        handlers=[
            logging.FileHandler(f'./exp/{args.exp_name}/trainlog.txt'),
        ])  #设置项目日志保存路径
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    base_lr = args.base_lr
    batch_size = args.batch_size * max(1, args.n_gpu)
    img_size = (args.img_size, args.img_size)

    db_train = EyeDataset(img_paths=args.train_imgs,
                          mask_paths=args.train_masks,
                          img_size=img_size,
                          augment=True)
    logging.info("The length of train set is: {}".format(len(db_train)))

    trainloader = DataLoader(db_train,
                             batch_size=batch_size,
                             shuffle=True,
                             num_workers=4,
                             pin_memory=True,
                             persistent_workers=True)  # 加速 epoch 间重启

    if args.n_gpu > 1:
        model = nn.DataParallel(model)

    model = model.cuda()
    model.train()

    # 损失 & 优化器
    bce_loss = nn.BCEWithLogitsLoss()
    dice_loss = DiceLoss()
    optimizer = torch.optim.SGD(model.parameters(),
                                lr=base_lr,
                                momentum=0.9,
                                weight_decay=0.0001)
    scaler = GradScaler()                     # AMP
    writer = SummaryWriter(os.path.join(snapshot_path, 'log'))

    iter_num, max_epoch = 0, args.max_epochs
    max_iterations = max_epoch * len(trainloader)
    iterator = tqdm(range(max_epoch), ncols=70)
    #epoch_union=0.0
    for epoch_num in iterator:
        for images, masks in trainloader:
            images = images.cuda(non_blocking=True)
            masks  = masks.cuda(non_blocking=True)

            # ---- 混合精度前向 ----
            optimizer.zero_grad(set_to_none=True)
            with autocast('cuda'):
                outputs = model(images)                # N1HW
                loss_bce = bce_loss(outputs.squeeze(1), masks.float())
                loss_dice = dice_loss(outputs, masks)
                loss = loss_bce + loss_dice

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            

            # ---- poly lr ----
            iter_num += 1
            lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            for pg in optimizer.param_groups:
                pg['lr'] = lr_

            
            '''
                # >>>>>> 在线累加交集/并集 >>>>>>
            with torch.no_grad():
                pred = torch.sigmoid(model(images)).squeeze(1) > 0.5   # NHW
                epoch_inter += (pred * masks).sum(dim=(1, 2)).sum().item()
                epoch_union += (pred.sum(dim=(1, 2)) + masks.sum(dim=(1, 2))).sum().item()
            epoch_dice = (2. * epoch_inter + 1e-8) / (epoch_union + 1e-8)
             # <<<<<< 累加结束 <<<<<<
            '''
         
            
            # ---- 日志（每 20 步） ----
            if iter_num % 20 == 0:
                writer.add_scalar('info/lr',      lr_,      iter_num)
                writer.add_scalar('info/loss',    loss,     iter_num)
                writer.add_scalar('info/bce',     loss_bce, iter_num)
                writer.add_scalar('info/dice',    loss_dice,iter_num)
                logging.info('iter %d | loss %.4f | lr %.6f',
                             iter_num, loss.item(), lr_)
                 # >>>>>>> TensorBoard 可视化 开始 >>>>>>>
                with torch.no_grad():
                    # 1. 输入图像（单通道灰度）
                    img = images[0, 0:1, ...]          # [1, H, W]
                    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
                    writer.add_image('train/Image', img, iter_num)

                    # 2. 预测概率图（0~1）
                    pred = torch.sigmoid(outputs[0, 0:1, ...])  # [1, H, W]
                    writer.add_image('train/Prediction', pred, iter_num)

                    # 3. 标签
                    gt = masks[0].unsqueeze(0)                  # [1, H, W]
                    writer.add_image('train/GroundTruth', gt, iter_num)
                # <<<<<<< 可视化 结束 <<<<<<<
                '''
                           # ---- 每 50 步保存权重 ----
            if iter_num % 50 == 0:
                save_file = os.path.join(snapshot_path, f'iter_{iter_num}.pth')
                state = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
                torch.save(state, save_file)
                #logging.info(f'checkpoint saved: {save_file}')
                
                '''
            # >>>>>> 每个 epoch 结束后 >>>>>>
        
        epoch_dice = calc_dice(model, trainloader)   # 计算本 epoch Dice
        logging.info(f'Epoch {epoch_num}  mean Dice : {epoch_dice:.4f}')
        writer.add_scalar('info/epoch_dice', epoch_dice, epoch_num)
        
    

        if epoch_dice > best_dice:                   # 刷新最优
            best_dice, best_iter = epoch_dice, iter_num
            best_path = os.path.join(snapshot_path, 'best_model.pth')
            state = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
            torch.save(state, best_path)
            logging.info(f'New best Dice {best_dice:.4f}  saved -> {best_path}')
        # <<<<<< 插入结束 <<<<<<
    writer.close()
    return "Training Finished!"