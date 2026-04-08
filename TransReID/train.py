from utils.logger import setup_logger
from datasets import make_dataloader
from model import make_model
from solver import make_optimizer
from solver.scheduler_factory import create_scheduler
from loss import make_loss
from processor import do_train
import random
import torch
import numpy as np
import os
import argparse
import time
from config import cfg

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

# 新增：获取指定设备
def get_device(local_rank):
    if torch.cuda.is_available():
        return torch.device(f"cuda:{local_rank}")
    return torch.device("cpu")

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="ReID Baseline Training")
    parser.add_argument(
        "--config_file", default="", help="path to config file", type=str
    )
    parser.add_argument("opts", help="Modify config options using the command-line", default=None,
                        nargs=argparse.REMAINDER)
    parser.add_argument("--local_rank", default=0, type=int)
    args = parser.parse_args()

    if args.config_file != "":
        cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()

    # Set visible devices before any CUDA call to ensure correct GPU selection.
    os.environ['CUDA_VISIBLE_DEVICES'] = str(cfg.MODEL.DEVICE_ID)

    set_seed(cfg.SOLVER.SEED)

    # 初始化设备
    device = get_device(args.local_rank)
    if cfg.MODEL.DIST_TRAIN:
        torch.cuda.set_device(args.local_rank)

    output_dir = cfg.OUTPUT_DIR
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    logger = setup_logger("transreid", output_dir, if_train=True)
    logger.info("Saving model in the path :{}".format(cfg.OUTPUT_DIR))
    logger.info(args)

    if args.config_file != "":
        logger.info("Loaded configuration file {}".format(args.config_file))
        with open(args.config_file, 'r') as cf:
            config_str = "\n" + cf.read()
            # logger.info(config_str)
    # logger.info("Running with config:\n{}".format(cfg))

    if cfg.MODEL.DIST_TRAIN:
        torch.distributed.init_process_group(backend='nccl', init_method='env://')

    logger.info("[Stage] Building dataloaders...")
    t0 = time.time()
    train_loader, train_loader_normal, val_loader, num_query, num_classes, camera_num, view_num = make_dataloader(cfg)
    logger.info(
        "[Stage] Dataloaders ready in {:.2f}s | train iters/epoch: {} | val iters: {} | num_classes: {} | num_query: {}"
        .format(time.time() - t0, len(train_loader), len(val_loader), num_classes, num_query)
    )
    logger.info(
        "[Progress Hint] LOG_PERIOD={} | CHECKPOINT_PERIOD={} | EVAL_PERIOD={}"
        .format(cfg.SOLVER.LOG_PERIOD, cfg.SOLVER.CHECKPOINT_PERIOD, cfg.SOLVER.EVAL_PERIOD)
    )
    if cfg.SOLVER.LOG_PERIOD > len(train_loader):
        logger.warning(
            "LOG_PERIOD ({}) > train iters/epoch ({}). Iteration logs may not appear within an epoch."
            .format(cfg.SOLVER.LOG_PERIOD, len(train_loader))
        )

    # 1. 先创建模型并移到指定设备（关键！先移GPU再加载checkpoint）
    logger.info("[Stage] Building model...")
    t0 = time.time()
    model = make_model(cfg, num_class=num_classes, camera_num=camera_num, view_num = view_num)
    model = model.to(device)  # 核心修改：先把模型移到GPU
    logger.info("[Stage] Model ready on {} in {:.2f}s".format(device, time.time() - t0))

    # 2. 创建loss和optimizer（模型已在GPU，optimizer会关联GPU参数）
    logger.info("[Stage] Building loss/optimizer/scheduler...")
    t0 = time.time()
    loss_func, center_criterion = make_loss(cfg, num_classes=num_classes)
    # 把center_criterion也移到GPU
    if center_criterion is not None:
        center_criterion = center_criterion.to(device)
    
    optimizer, optimizer_center = make_optimizer(cfg, model, center_criterion)
    scheduler = create_scheduler(cfg, optimizer)
    logger.info("[Stage] Solver components ready in {:.2f}s".format(time.time() - t0))
    
    # Safe resume handling: only attempt to load when a valid path is provided
    start_epoch = 0
    resume_file = cfg.MODEL.RESUME if hasattr(cfg.MODEL, 'RESUME') else None
    if resume_file is not None:
        resume_file_str = str(resume_file).strip()
    else:
        resume_file_str = ''

    if resume_file_str:
        if os.path.isfile(resume_file_str):
            logger.info("Loading checkpoint from {}".format(resume_file_str))
            # 加载checkpoint到CPU（避免显存问题）
            checkpoint = torch.load(resume_file_str, map_location='cpu', weights_only=False)

            # load model states（模型已在GPU，加载后自动匹配）
            if 'model' in checkpoint:
                model.load_state_dict(checkpoint['model'])
                logger.info("Model checkpoint loaded to {}".format(device))

            # load optimizer states（模型已在GPU，optimizer参数会自动在GPU）
            if 'optimizer' in checkpoint:
                optimizer.load_state_dict(checkpoint['optimizer'])
                # 强制把optimizer的所有张量移到GPU（兜底修复）
                for state in optimizer.state.values():
                    for k, v in state.items():
                        if isinstance(v, torch.Tensor):
                            state[k] = v.to(device)
                logger.info("Optimizer checkpoint loaded to {}".format(device))

            if 'scheduler' in checkpoint:
                scheduler.load_state_dict(checkpoint['scheduler'])

            if 'center_criterion' in checkpoint and center_criterion is not None:
                center_criterion.load_state_dict(checkpoint['center_criterion'])
                logger.info("Center criterion checkpoint loaded to {}".format(device))
                
            if 'optimizer_center' in checkpoint and optimizer_center is not None:
                optimizer_center.load_state_dict(checkpoint['optimizer_center'])
                # 同样把optimizer_center移到GPU
                for state in optimizer_center.state.values():
                    for k, v in state.items():
                        if isinstance(v, torch.Tensor):
                            state[k] = v.to(device)
                logger.info("Optimizer center resumed to {}".format(device))

            if 'epoch' in checkpoint:
                start_epoch = int(checkpoint['epoch'])
                logger.info("Resume training from epoch {}".format(start_epoch))
            else:
                logger.info("Checkpoint loaded but no epoch found; starting from epoch 0")
        else:
            logger.info("Resume file not found ({}). Training from scratch.".format(resume_file_str))
    else:
        # If no full-state resume is provided, allow model-only warm start from PRETRAIN_PATH.
        pretrain_choice = str(cfg.MODEL.PRETRAIN_CHOICE).lower() if hasattr(cfg.MODEL, 'PRETRAIN_CHOICE') else ''
        pretrain_path = str(cfg.MODEL.PRETRAIN_PATH).strip() if hasattr(cfg.MODEL, 'PRETRAIN_PATH') else ''
        if pretrain_choice in ('self', 'finetune') and pretrain_path:
            if os.path.isfile(pretrain_path):
                logger.info("Loading pretrained model weights from {}".format(pretrain_path))
                t0 = time.time()
                model.load_param(pretrain_path)
                logger.info("Pretrained weights loaded in {:.2f}s".format(time.time() - t0))
            else:
                logger.info("Pretrained model file not found ({}). Training from scratch.".format(pretrain_path))
        else:
            logger.info("No resume file set. Training from scratch.")

    logger.info(
        "[Stage] Start training now | max_epochs={} | batch_size={} | train iters/epoch={}"
        .format(cfg.SOLVER.MAX_EPOCHS, cfg.SOLVER.IMS_PER_BATCH, len(train_loader))
    )

    do_train(
        cfg,
        model,
        center_criterion,
        train_loader,
        val_loader,
        optimizer,
        optimizer_center,
        scheduler,
        loss_func,
        num_query,
        args.local_rank,
        start_epoch
    )