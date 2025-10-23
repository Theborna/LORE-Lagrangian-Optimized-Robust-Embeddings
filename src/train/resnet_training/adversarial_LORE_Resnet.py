import sys
sys.path.append('/YOUR_ROOT_PATH/src') 
sys.path.append('/YOUR_ROOT_PATH/src/train') 
sys.path.append('/YOUR_ROOT_PATH/src/training') 
CHACHE_DIR = '/mnt/raid10/ak-research-01/ak-research-01/codes/.cache'

import numpy as np
np.float_ = np.float64
np.complex_ = np.complex128

from train.datasets import COCOFlickrDataset, ImageNetDataset 

sys.path.append("open_flamingo")
import os
import shutil
import time
import string
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from train.training.scheduler import cosine_lr
from torchvision import transforms
from open_flamingo.eval.classification_utils import IMAGENET_1K_CLASS_ID_TO_LABEL, IMAGENET_100_CLASS_ID_TO_LABEL
from train.pgd_train import pgd
from train.apgd_train import apgd_train as apgd
import wandb
from train.utils import init_wandb, AverageMeter
from train.sam_data import SamData
from open_flamingo.eval.models.utils import unwrap_model
from train.utils import str2bool
import argparse
import torchvision
from typing import Tuple, Dict, Union, Literal
import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR
from torch.nn import functional as F
from torchvision.datasets import CIFAR10, CIFAR100
import torch
import torch.hub
from copy import deepcopy
from tqdm import tqdm 

from lambda_net import LambdaNetworkFactory

parser = argparse.ArgumentParser()
parser.add_argument('--resnet_model', type=str, default='resnet50', help='resnet18, resnet34, resnet50, resnet101, resnet152') 
parser.add_argument('--pretrained', type=str2bool, default=True, help='Use pretrained ResNet model')
parser.add_argument('--dataset', type=str, default='imagenet')
parser.add_argument('--template', type=str, default='std')
parser.add_argument('--imagenet_root', type=str, default='/mnt/datasets/imagenet', help='Imagenet dataset root directory')
parser.add_argument('--output_normalize', type=str2bool, default=False, help='Whether the embedding is normalized')
parser.add_argument('--start_step', type=int, default=0, help='Start step for training')
parser.add_argument('--optimizer_state', type=str, default='', help='Optimizer state file path')
parser.add_argument('--steps', type=int, default=20000, help='Number of training steps')
parser.add_argument('--warmup', type=int, default=14000, help='Warmup steps')
parser.add_argument('--per_device_batch_size', type=int, default=256)
parser.add_argument('--loss', type=str, default='l2', help='ce, l2, linf')
parser.add_argument('--loss_clean', type=str, default='none', help='ce, l2, linf')
parser.add_argument('--clean_weight', type=float, default=0., help='Weight for clean loss')
parser.add_argument('--trades', type=str2bool, default=False, help='Use TRADES')
parser.add_argument('--opt', type=str, default='adamw', help='Optimizer type; sgd, adamw')
parser.add_argument('--momentum_sgd', type=float, default=0.9, help='Momentum for SGD optimizer')
parser.add_argument('--lr', type=float, default=1e-5, help='Learning rate')
parser.add_argument('--wd', type=float, default=1e-4, help='Weight decay')
parser.add_argument('--attack', type=str, default='apgd', help='Adversarial attack type')
parser.add_argument('--inner_loss', type=str, default='l2', help='Inner loss function for adversarial training')
parser.add_argument('--norm', type=str, default='linf', help='Norm for adversarial perturbation')
parser.add_argument('--eps', type=float, default=4, help='Epsilon for adversarial perturbation')
parser.add_argument('--rho', type=float, default=1e-1, help='Final rho value for constraints (scheduled from 0 to this value)')
parser.add_argument('--iterations_adv', type=int, default=10, help='Iterations for adversarial attack')
parser.add_argument('--stepsize_adv', type=float, default=1., help='Step size for adversarial attack (no effect for apgd)')
parser.add_argument('--wandb', type=str2bool, default=True, help='Use Weights & Biases for logging')
parser.add_argument('--experiment_name', type=str, default='')
parser.add_argument('--overwrite', type=str2bool, default=False, help='Overwrite existing directory')
parser.add_argument('--log_freq', type=int, default=1, help='Logging frequency')
parser.add_argument('--eval_freq', type=int, default=50, help='Evaluation frequency')
parser.add_argument('--output_dir', type=str, default='', help='Output directory')
parser.add_argument('--save_checkpoints', type=str2bool, default=True, help='Save 10 training checkpoints')
parser.add_argument('--online', type=str2bool, default=True, help='Attack is done offline')
parser.add_argument('--evaluation', type=str, default='robust', help='Evaluation method')
parser.add_argument('--checkpoint_dir', type=str, default=None, help='checkpoint for previous model')
parser.add_argument('--checkpoint_dir_head', type=str, default=None, help='checkpoint for head model')

# new
parser.add_argument('--kkt_helper', type=str2bool, default=False, help='Help the lambda network via KKT')
parser.add_argument('--lambda_lr', type=float, default=1e-2, help='Learning rate for lamnda function')
parser.add_argument('--k_iter', type=int, default=1, help="How many min steps before nax")
parser.add_argument('--lambda_net', type=str, help='The type of network used for lagrangian', default='simple')
parser.add_argument('--anchor_option', type=str, default='orig', help='option of anchor model')
parser.add_argument('--lambda_optimizer_state', type=str, default='', help='Lambda optimizer state file path')
parser.add_argument('--grad_norm', type=float, default=1.0, help='Gradient norm')
parser.add_argument('--rho_scheduler', type=str, default='const', help='')
parser.add_argument('--return_clean_dis_freq', type=int, default=10, help="")
parser.add_argument('--lagrangian_type', type=str, default='scalar', help='Type of Lagrangian multiplier: scalar or vector')

# parser.add_argument('--lambda_threshold', type=float, default=5e-2, help='The threshold for when we care about lambda')

classes = {}

def main(args):
    # setup wandb
    pin_memory = False
    if args.wandb:
        init_wandb(
            project_name='LORE',
            model_name=args.finetuned_model_name,
            config=vars(args)
        )
    else:
        wandb.init(mode='disabled')

    #######################################################################################
    # Set the total number of steps based on the number of GPUs.
    args.steps = args.steps // torch.cuda.device_count() 
    # NOTE: continue the training of a checkpoint with the same number of GPUs.
    #######################################################################################
    # setup dirs
    if args.overwrite:
        shutil.rmtree(args.output_dir, ignore_errors=True)
    os.makedirs(os.path.join(args.output_dir, 'checkpoints'), exist_ok=False)
    os.makedirs(os.path.join(args.output_dir, 'normalized_dist'), exist_ok=False)

    # write args to file
    with open(os.path.join(args.output_dir, 'args.txt'), 'w') as f:
        f.write(str(args))

    sys.stdout = open(os.path.join(args.output_dir, f'run_{args.experiment_name}.out'), 'w') 
    sys.stderr = open(os.path.join(args.output_dir, f'run_{args.experiment_name}.err'), 'w')
    #######################################################################################
    num_gpus = torch.cuda.device_count()
    if num_gpus > 1:
        print(f'Number of GPUs available: {num_gpus}')
    else:
        print('No multiple GPUs available.')

    # print args
    print(f"Arguments:\n{'-' * 20}")
    for arg, value in vars(args).items():
        print(f"{arg}: {value}")
    print(f"{'-' * 20}")
    #######################################################################################
    main_device = 0
    
    # Load ResNet or Wide ResNet model from torch.hub
    resnet_models = {
        'resnet18': ('resnet18', 512),
        'resnet34': ('resnet34', 512),
        'resnet50': ('resnet50', 2048),
        'resnet101': ('resnet101', 2048),
        'resnet152': ('resnet152', 2048),
        'wide_resnet50_2': ('wide_resnet50_2', 2048),
        'wide_resnet101_2': ('wide_resnet101_2', 2048),
    }

    if args.resnet_model not in resnet_models:
        raise ValueError(f'Unknown ResNet model: {args.resnet_model}')

    model_name, feature_dim = resnet_models[args.resnet_model]
    model_orig = torch.hub.load('pytorch/vision:v0.14.0', model_name, pretrained=args.pretrained)

    
    # Get the final layer weights to use as text embeddings
    final_layer_weights = model_orig.fc.weight.data.clone()  # Shape: [num_classes, feature_dim]
    final_layer_bias    = model_orig.fc.bias.data.clone()
    num_classes = final_layer_weights.shape[0]
    
    # Create transforms for ResNet
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    preprocessor_without_normalize = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor()
    ])
    
    # Create a copy of the model for training
    model = deepcopy(model_orig)
    
    # Remove the final layer for both models
    model_orig_encoder = ResNetEncoder(model_orig)
    model_encoder = ResNetEncoder(model)
    
    if args.optimizer_state != '':
        assert args.start_step > 0
        assert str(args.start_step) in args.optimizer_state
        # Load model from checkpoint if needed
        checkpoint = torch.load(args.pretrained)
        model_encoder.load_state_dict(checkpoint)
    
    print(f'[preprocessor_without_normalize] {preprocessor_without_normalize}')
    print(f'[normalize] {normalize}')
    
    args.batch_size = args.per_device_batch_size * num_gpus

    # get data
    dataset, dataset_eval = get_dataset(args.dataset, preprocessor_without_normalize)

    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=16, drop_last=True, pin_memory=pin_memory) 
    dataloader_eval = DataLoader(dataset_eval, batch_size=args.batch_size, shuffle=True, num_workers=16, drop_last=True, pin_memory=pin_memory)
    
    print('Datasets are loaded!')

    if args.template == 'std':
        template = 'This is a photo of a {}'
    elif args.template == 'blurry':
        template = 'This is a blurry photo of a {}'
    else:
        raise ValueError(f'Unknown template: {args.template}')
    print(f'template: {template}')
    
    # For ResNet, we'll use the final layer weights as text embeddings
    # Transpose to match the format expected by the rest of the code
    # embedding_text_labels_norm = F.normalize(final_layer_weights, dim=1).T.to(main_device)
    embedding_text_labels_norm = final_layer_weights.T.to(main_device)
    final_layer_bias = final_layer_bias.to(main_device)
    assert embedding_text_labels_norm.shape == (feature_dim, num_classes), f"Shape mismatch: {embedding_text_labels_norm.shape}, expected {(feature_dim, num_classes)}"

    final_layer = list(model.children())[-1].to(main_device)
    if args.checkpoint_dir_head is not None:
        ckpt_final = torch.load(args.checkpoint_dir_head)
        final_layer = nn.Linear(2048, 100) # TODO
        final_layer.load_state_dict(ckpt_final)
        final_layer = final_layer.to(main_device)

    print(final_layer)

    embedding_text_labels_norm = (embedding_text_labels_norm, final_layer_bias, final_layer)

    def to_parallel_and_cuda(model):
        if num_gpus > 1:
            model = torch.nn.DataParallel(model)
        return model.cuda()

    model_orig_encoder = to_parallel_and_cuda(ClipVisionModel(model=model_orig_encoder, args=args, normalize=normalize))
    model_encoder = to_parallel_and_cuda(ClipVisionModel(model=model_encoder, args=args, normalize=normalize))
    
    lambda_network = LambdaNetworkFactory.create_network(
        args.lambda_net, 
        model_orig=model_orig_encoder, 
        clip_model_name=args.resnet_model,
        lagrangian_type=args.lagrangian_type
    )
    lambda_network = to_parallel_and_cuda(lambda_network)
        
    # set optimizer (all params have requires_grad=True)
    params = unwrap_model(model_encoder).model.parameters()
    lambda_params = unwrap_model(lambda_network).parameters()

    if args.opt == 'adamw':
        optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
        optimizer_lambda = torch.optim.AdamW(lambda_params, lr=args.lambda_lr, weight_decay=args.wd, maximize=True) # Adam
    elif args.opt == 'sgd':
        optimizer = torch.optim.SGD(
            params,
            lr=args.lr,
            momentum=args.momentum_sgd,
            weight_decay=args.wd
        )
        optimizer_lambda = torch.optim.SGD(
            lambda_params,
            lr=args.lambda_lr,
            momentum=args.momentum_sgd,
            weight_decay=args.wd,
            maximize=True
        )
    else:
        raise ValueError(f'Optimizer {args.optimizer} not supported.')
    if args.optimizer_state != '':
        optimizer.load_state_dict(torch.load(args.optimizer_state))
        optimizer_lambda.load_state_dict(torch.load(args.lambda_optimizer_state))

    # set scheduler
    scheduler = cosine_lr(optimizer, args.lr, args.warmup//num_gpus, args.steps) 
    lambda_scheduler = None # cosine_lr(optimizer_lambda, args.lr, args.warmup, args.steps)

    if args.checkpoint_dir is not None:
        print('*'*50)
        # Construct paths for the model and optimizer checkpoints
        model_dir = os.path.join(args.checkpoint_dir, f'checkpoints/fallback_{args.start_step}.pt')
        lambda_model_dir = os.path.join(args.checkpoint_dir, f'checkpoints/fallback_{args.start_step}_lambda_net.pt')

        opt_dir = os.path.join(args.checkpoint_dir, f'checkpoints/fallback_{args.start_step}_opt.pt')
        lambda_opt_dir = os.path.join(args.checkpoint_dir, f'checkpoints/fallback_{args.start_step}_lambda_opt.pt')

        # Load model checkpoint
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        checkpoint = torch.load(model_dir, map_location=device)
        lambda_checkpoint = torch.load(lambda_model_dir, map_location=device)

        adjusted_state_dict = {f"model.{k}": v for k, v in checkpoint.items()}
        lambda_adjusted_state_dict = {f"{k}": v for k, v in lambda_checkpoint.items()}

        unwrap_model(model_encoder).load_state_dict(adjusted_state_dict)
        unwrap_model(lambda_network).mlp.load_state_dict(lambda_adjusted_state_dict) 

        # Load optimizer checkpoints
        checkpoint_opt = torch.load(opt_dir, map_location=device)
        checkpoint_lambda_opt = torch.load(lambda_opt_dir, map_location=device)
        optimizer.load_state_dict(checkpoint_opt)
        optimizer_lambda.load_state_dict(checkpoint_lambda_opt)
        
        # Update scheduler state
        scheduler(args.start_step)
        # lambda_scheduler(args.start_step)

        print(f"Model restored successfully from {args.checkpoint_dir}")


    # compute amount of epochs 
    total_epochs = args.steps / len(dataloader) 
    print(f'train for {total_epochs} epochs') 
    args.total_epochs = total_epochs 

    # assert False
    
    # finetune
    step_total = args.start_step
    epoch = 0
    print(f'train for ({args.steps} - {args.start_step}) = {args.steps - args.start_step} steps.')
    print('-' * 50)

    delayed_model = None
    ema = None 

    if args.anchor_option == 'EMA':
        decay = 0.990  # Decay rate for EMA
        ema = EMA(model_encoder, decay)
    elif args.anchor_option == 'sg_phi_delayed':
        update_interval = 15 
        delayed_model = DelayedModel(model_encoder, update_interval)
    else:
        pass 

    while step_total < args.steps:
        step_total = train_one_epoch(  
            step_total,
            model=model_encoder,
            model_orig=model_orig_encoder,
            dataloader=dataloader,
            dataloader_eval=dataloader_eval,
            optimizer=optimizer, 
            scheduler=scheduler,
            embedding_text_labels_norm=embedding_text_labels_norm,
            normalize=normalize,
            args=args,
            epoch=epoch, 
            lambda_network=lambda_network,
            optimizer_lambda=optimizer_lambda, 
            lambda_scheduler=lambda_scheduler,
            ema=ema,
            delayed_model=delayed_model,
        )
        print(f'Epoch {epoch} done.')
        epoch += 1

    # save final model
    torch.save(unwrap_model(model_encoder).model.state_dict(), f'{args.output_dir}/checkpoints/final.pt')
    # torch.save(unwrap_model(lambda_network).mlp.state_dict(), f'{args.output_dir}/checkpoints/lambda_net_final.pt') # NOTE
    torch.save(optimizer.state_dict(), f'{args.output_dir}/checkpoints/final_opt.pt')
    torch.save(optimizer_lambda.state_dict(), f'{args.output_dir}/checkpoints/final_lambda_opt.pt')

    if args.output_dir.endswith('_temp'):
        # rename temp dir to final dir
        os.rename(args.output_dir, args.output_dir[:-5])

class ResNetEncoder(nn.Module):
    """
    Generic ResNet encoder that removes the final fully connected (fc) layer.
    """
    def __init__(self, model):
        super().__init__()
        # Extract all layers except the final fc
        print(model)
        # print(model.children())
        self.backbone = nn.Sequential(*list(model.children())[:-1])  # remove the last layer (fc)
        print(self.backbone)

    def forward(self, x):
        x = self.backbone(x)
        x = torch.flatten(x, 1)  # Flatten before the fc layer
        return x


class ClipVisionModel(torch.nn.Module):
    def __init__(self, model, args, normalize):
        super().__init__()
        self.model = model
        self.args = args
        self.normalize = normalize

    def forward(self, vision, output_normalize):
        embedding = self.model(self.normalize(vision))
        if output_normalize:
            embedding = F.normalize(embedding, dim=-1)
        return embedding


class ComputeLossWrapper:
    def __init__(self, embedding_orig,
                  embedding_text_labels_norm, reduction='mean', loss=None,
                 logit_scale=1.): 
        self.embedding_orig = embedding_orig
        self.embedding_text_labels_norm = embedding_text_labels_norm
        self.reduction = reduction
        self.loss_str = loss
        self.logit_scale = logit_scale

    def __call__(self, embedding, targets):
        return compute_loss(
            loss_str=self.loss_str, embedding=embedding, targets=targets,
            embedding_orig=self.embedding_orig, logit_scale=self.logit_scale,
            embedding_text_labels_norm=self.embedding_text_labels_norm, reduction=self.reduction
        )[0]


##############################   NEW  ######################################
class EMA:
    def __init__(self, model, decay):
        self.model = model
        self.decay = decay
        self.ema_model = deepcopy(model)
        for param in self.ema_model.parameters():
            param.detach_()

    def update(self):
        with torch.no_grad():
            model_params = dict(self.model.named_parameters())
            ema_params = dict(self.ema_model.named_parameters())
            for name in model_params.keys():
                ema_params[name].data.mul_(self.decay)
                ema_params[name].data.add_((1 - self.decay) * model_params[name].data)

class DelayedModel:
    def __init__(self, model, update_interval):
        """
        Initializes the DelayedModel with the given model and update interval.

        Args:
            model (torch.nn.Module): The model to be tracked.
            update_interval (int): Number of steps between updates of the delayed model.
        """
        self.model = model
        self.update_interval = update_interval
        self.delayed_model = deepcopy(model)
        self.delayed_model.eval()  # Set the delayed model to evaluation mode
        self.counter = 0

    def update(self):
        """
        Updates the delayed model if the counter reaches the update interval.
        """
        self.counter += 1
        if self.counter >= self.update_interval:
            self.delayed_model.load_state_dict(self.model.state_dict())
            self.counter = 0


def get_anchor_embedding(data, args, model_orig=None, model=None, anchor_option='orig', 
                        ema=None, delayed_model=None, alpha=0.5,
                        time_step=None, total_step=None):
    """
    Computes the anchor embedding based on the specified anchor option.

    Args:
        data (torch.Tensor): Input data.
        args (Namespace): Arguments containing configuration.
        model_orig (torch.nn.Module, optional): Original model for 'orig' option.
        model (torch.nn.Module, optional): Current model for 'sg_phi' option.
        anchor_option (str): Specifies which anchor to use ('orig', 'sg_phi', 'EMA', 'sg_phi_delayed', 'proj_on_org').
        ema (EMA, optional): EMA object for 'EMA' option.
        delayed_model (DelayedModel, optional): DelayedModel object for 'sg_phi_delayed' option.

    Returns:
        torch.Tensor: The anchor embedding.
    """
    with torch.no_grad():
        if anchor_option == 'orig':
            embedding_orig = model_orig(vision=data, output_normalize=args.output_normalize)

        elif anchor_option == 'sg_phi':
            embedding_orig = model(vision=data, output_normalize=args.output_normalize)

        elif anchor_option == 'EMA':
            if ema is None:
                raise ValueError("EMA model is not initialized.")
            embedding_orig = ema.ema_model(vision=data, output_normalize=args.output_normalize)

        elif anchor_option == 'sg_phi_delayed': 
            if delayed_model is None:
                raise ValueError("Delayed model is not initialized.")
            embedding_orig = delayed_model.delayed_model(vision=data, output_normalize=args.output_normalize)
        
        elif anchor_option == 'proj_on_org':
            if model_orig is None:
                raise ValueError("Original model is not provided.")
            embedding_orig = model_orig(vision=data, output_normalize=args.output_normalize)
            embedding_current = model(vision=data, output_normalize=args.output_normalize) 
            # Calculate the difference between current and original embeddings
            difference = embedding_current - embedding_orig
            normalized_difference = F.normalize(difference, p=2, dim=-1)
            scaled_normalized_difference = alpha * normalized_difference
            embedding_orig += scaled_normalized_difference

        elif anchor_option == 'interpolated':
            if model_orig is None:
                raise ValueError("Original model is not provided.")
            embedding_orig = model_orig(vision=data, output_normalize=args.output_normalize)
            embedding_current = model(vision=data, output_normalize=args.output_normalize) 
            t = time_step / total_step
            if not (0 <= t <= 1):
                raise ValueError("Interpolation parameter t must be between 0 and 1.")

            embedding_orig = model_orig(vision=data, output_normalize=args.output_normalize)
            embedding_current = model(vision=data, output_normalize=args.output_normalize)
            # Interpolate between the original and current embeddings
            embedding_orig = t * embedding_orig + (1 - t) * embedding_current 

        else:
            raise ValueError(f"Unknown anchor_option: {anchor_option}") 
    
    return embedding_orig

# Cache for storing precomputed progress values
_rho_scheduler_cache = {} 

def calculate_scheduled_rho(current_step, total_steps, final_rho, increasing=True, scheduler='const'):
    """
    Calculate the scheduled rho value based on the current step.
    Rho starts at 0 and either increases to final_rho or decreases to 0 as training progresses.
    This version supports different scheduling methods: cosine, sqrt, linear, and sin.
    Uses caching for efficient repeated calculations.
    
    Args:
        current_step (int): Current training step
        total_steps (int): Total number of training steps
        final_rho (float): Final value of rho
        increasing (bool): If True, rho increases from 0 to final_rho; if False, it decreases from 
                           final_rho to 0.
        scheduler (str): The type of scheduler to use ('cosine', 'sqrt', 'linear', 'sin').
        
    Returns:
        float: Scheduled rho value for the current step 
    """
    # Create a cache key based on the current step and total steps
    cache_key = (current_step, total_steps, scheduler)

    if scheduler == 'const':
        return final_rho
    
    # Check if we have a cached value
    if cache_key in _rho_scheduler_cache:
        adjusted_progress = _rho_scheduler_cache[cache_key]
    else:
        progress = min(current_step / (0.25 * total_steps), 1.0)
        
        if scheduler == 'cosine':
            adjusted_progress = 1 - np.cos(progress * np.pi / 2)
        elif scheduler == 'sqrt':
            adjusted_progress = progress ** 0.5
        elif scheduler == 'linear':
            adjusted_progress = progress
        elif scheduler == 'sin':
            adjusted_progress = np.sin(progress * np.pi / 2)
        else:
            raise ValueError(f"Unknown scheduler: {scheduler}")
        
        # Store the computed value in cache
        _rho_scheduler_cache[cache_key] = adjusted_progress
    
    if increasing:
        return adjusted_progress * final_rho
    else:
        return final_rho * (1 - adjusted_progress)

def train_one_epoch(
        step_total, model, model_orig, dataloader, optimizer, scheduler, 
        normalize, embedding_text_labels_norm, args, epoch,
        lambda_network, optimizer_lambda,lambda_scheduler, 
        ema,delayed_model,
        dataloader_eval=None,
    ): 
    model_orig.eval()
    model.train()
    lambda_network.train()

    loss_meter = AverageMeter('loss')
    cleanloss_meter = AverageMeter('loss-clean')
    cos_sim_meter = AverageMeter('cos-sim')
    acc_meter = AverageMeter('acc')
    racc_meter = AverageMeter('racc')

    epoch_start_time = time.time()
    for i, (data, targets) in tqdm(enumerate(dataloader)):
        is_classification = isinstance(targets, torch.Tensor)
        data = data.cuda()
        n_samples = data.shape[0]
        if is_classification:
            targets = targets.cuda()


        with torch.no_grad():
            embedding_orig = model_orig(vision=data, output_normalize=args.output_normalize)


        embedding_anchor = get_anchor_embedding(data,args,
                        model_orig=model_orig, model=model,
                        anchor_option=args.anchor_option, 
                        ema=ema, delayed_model=delayed_model,
                        time_step=step_total,total_step=args.steps)

        # loss for the attack
        loss_inner_wrapper = ComputeLossWrapper(
            embedding_anchor, embedding_text_labels_norm,
            reduction='none' if args.attack == 'apgd' else 'mean', loss=args.inner_loss,
            logit_scale=1.
        )
        
        attack_model = model if args.online else model_orig
        attack_model.eval()

        if args.attack == 'pgd':
            loss_targets = targets
            data_adv = pgd(
                forward=attack_model,
                loss_fn=loss_inner_wrapper,
                data_clean=data,
                targets=targets,
                norm=args.norm,
                eps=args.eps,
                iterations=args.iterations_adv,
                stepsize=args.stepsize_adv,
                output_normalize=args.output_normalize,
                perturbation=torch.zeros_like(data).uniform_(-args.eps, args.eps).requires_grad_(True),
                mode='max',
                verbose=False
            )
        elif args.attack == 'apgd':
            # apgd currently always applies output normalization
            loss_targets = targets
            data_adv = apgd(
                model=attack_model,
                loss_fn=loss_inner_wrapper,
                x=data,
                y=targets,
                norm=args.norm,
                eps=args.eps,
                n_iter=args.iterations_adv,
                verbose=True
            )
        elif args.attack == 't_pgd':
            adv_targets = []
            for target in targets:
                classes_kept = list(classes.keys())
                classes_kept.remove(int(target.item()))
                adv_targets.append(int(np.random.choice(classes_kept)))
            adv_targets = torch.tensor(adv_targets).to(targets.device)
            loss_targets = (adv_targets, targets)

            data_adv = pgd( 
                forward=attack_model,
                loss_fn=loss_inner_wrapper,
                data_clean=data,
                targets=adv_targets,
                norm=args.norm,
                eps=args.eps,
                iterations=args.iterations_adv,
                stepsize=args.stepsize_adv,
                output_normalize=args.output_normalize,
                perturbation=torch.zeros_like(data).uniform_(-args.eps, args.eps).requires_grad_(True),
                mode='min',
                verbose=False
            )
        elif args.attack == 'none':
            data_adv = data

        del loss_inner_wrapper
        model.train()

        # FARE

        embedding_clean = model(data, output_normalize=args.output_normalize)
        if args.clean_weight > 0.:
            loss_clean, _ = compute_loss(
                loss_str=args.loss_clean, embedding=embedding_clean, targets=targets,
                embedding_orig=embedding_orig, logit_scale=1., embedding_text_labels_norm=None
                )
        else:
            loss_clean = torch.tensor(0.0, device=embedding_clean.device)

        embedding_adv = model(data_adv, output_normalize=args.output_normalize)

        with torch.no_grad():
            embedding_orig_adv = model_orig(data_adv, output_normalize=args.output_normalize)

        del data, data_adv

        if args.trades:
            embedding_clean_no_grad = embedding_clean.detach().clone()
            embedding_orig.cpu()

        loss, _ = compute_loss(
            loss_str=args.loss, embedding=embedding_adv, targets=targets,
            embedding_orig=embedding_orig if not args.trades else embedding_clean_no_grad,
            logit_scale=1., embedding_text_labels_norm=embedding_text_labels_norm
        )
            
        loss_total = args.clean_weight * loss_clean + (1 - args.clean_weight) * loss
        loss_total.backward()
        optimizer.step()
        optimizer.zero_grad()
        step_total += 1
        scheduler(step_total)

        normalized_difference = None
        current_rho = 0.0
        lambda_weight = 0.0
        
        # LORE

        # if args.lambda_net in ['linear', 'linear_mlp']:
        #     lam = lambda_network(data, args.output_normalize, embedding_orig)
        # else:
        #     lam = lambda_network(data)

        # # Calculate current rho value for this step
        # current_rho = calculate_scheduled_rho(step_total, args.steps, args.rho, args.rho_scheduler)
            
        # for idx in range(args.k_iter):
        #     optimizer.zero_grad()
        #     optimizer_lambda.zero_grad()
        #     embedding_clean = model(data, output_normalize=args.output_normalize)
        
        #     if idx == args.k_iter - 1:
        #         del data
        
        #     embedding_adv = model(data_adv, output_normalize=args.output_normalize)

        #     if idx == args.k_iter - 1:
        #         del data_adv

        #     if args.trades:
        #         embedding_clean_no_grad = embedding_clean.detach().clone()
        #         embedding_orig.cpu()
            
        #     loss, _ = compute_loss(
        #         loss_str=args.loss, embedding=embedding_adv, targets=loss_targets,
        #         embedding_orig=embedding_anchor if not args.trades else embedding_clean_no_grad,
        #         logit_scale=1., embedding_text_labels_norm=embedding_text_labels_norm
        #     )
            
        #     loss_clean, normalized_difference = compute_loss(
        #             loss_str=args.loss_clean, embedding=embedding_clean, targets=targets,
        #             embedding_orig=embedding_orig, logit_scale=1., embedding_text_labels_norm=embedding_text_labels_norm,
        #             rho=current_rho, weights=lam
        #         )

        #     loss_total = loss + loss_clean
            
        #     loss_total.backward(retain_graph=(idx!=args.k_iter-1))
        #     torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_norm)
        #     optimizer.step()

        # optimizer_lambda.step()
        
        # step_total += 1
        # scheduler(step_total)
        # # lambda_scheduler(step_total)

        # if ema is not None:
        #     ema.update()
        # elif delayed_model is not None:
        #     delayed_model.update()

        # # Log average lambda value (different handling for vector vs scalar)
        # lambda_weight = lam.mean().item() if args.lagrangian_type == 'scalar' or lam.dim() <= 2 else lam.mean(dim=(0,1)).item()

        # # NOTE: Add normalized difference to return_distances
        # if (step_total - 1) % args.return_clean_dis_freq == 1000 // args.batch_size:
        #     if normalized_difference is not None:
        #         np.save(f'{args.output_dir}/normalized_dist/normalized_dist_at_{step_total - 1}.npy', normalized_difference.detach().cpu().numpy())  

        # # TODO: an ablation is needed for analysing the change of normalized difference over 'k' iterations. 

        with torch.no_grad():
            # only for logging
            embedding_orig.cuda()
            cos_sim_clean = F.cosine_similarity(embedding_clean, embedding_orig, dim=1).mean()
            cos_sim = F.cosine_similarity(embedding_adv, embedding_orig, dim=1).mean()
            if is_classification:
                embedding_text, final_layer_bias, final_layer = embedding_text_labels_norm
                # logits_adv = embedding_adv @ embedding_text + final_layer_bias
                logits_adv = final_layer(embedding_adv)
                racc = compute_acc(logits_adv, targets)
                embedding_clean_norm = F.normalize(embedding_clean, dim=1)
                # logits_clean = embedding_clean_norm @ embedding_text + final_layer_bias
                logits_clean = final_layer(embedding_clean)
                acc = compute_acc(logits_clean, targets)
                acc_meter.update(acc, n_samples)
                racc_meter.update(racc, n_samples)
                del embedding_clean_norm, embedding_clean
            else:
                acc = None
                racc = None

        loss_meter.update(loss.item(), n_samples)
        cos_sim_meter.update(cos_sim.item(), n_samples)
        # new 
        cleanloss_meter.update(loss_clean.item(), n_samples)

        eval_logs = dict()
        if (step_total-1) % args.eval_freq == 0:
            # we compute acc and racc (against supervised apgd) on validation data
            data_eval, targets_eval = next(iter(dataloader_eval))
            data_eval, targets_eval = data_eval.cuda(), targets_eval.cuda()

            attack_model = model if args.online else model_orig
            model.eval()
            attack_model.eval()
            if args.evaluation == 'robust':
                loss_eval_wrapper = ComputeLossWrapper(
                    embedding_orig=None, embedding_text_labels_norm=embedding_text_labels_norm,
                    reduction='none', loss='ce', logit_scale=1.
                )
                data_eval_adv = apgd(
                    model=attack_model,
                    loss_fn=loss_eval_wrapper,
                    x=data_eval,
                    y=targets_eval,
                    norm=args.norm,
                    eps=args.eps,
                    n_iter=50,
                    initial_stepsize=0.05 * args.eps if args.clean_weight > 0 else None,
                    verbose=False
                )
            elif args.evaluation == 'simple':
                loss_eval_wrapper = ComputeLossWrapper(
                    embedding_orig=None, embedding_text_labels_norm=embedding_text_labels_norm,
                    reduction='none', loss='ce', logit_scale=1.
                )
                eval_adv_targets = []
                for target in targets_eval:
                    classes_kept = list(classes.keys())
                    classes_kept.remove(int(target.item()))
                    eval_adv_targets.append(int(np.random.choice(classes_kept)))
                eval_adv_targets = torch.tensor(eval_adv_targets).to(targets.device)

                data_eval_adv = pgd( 
                    forward=attack_model,
                    loss_fn=loss_inner_wrapper,
                    data_clean=data_eval,
                    targets=eval_adv_targets,
                    norm=args.norm,
                    eps=args.eps,
                    iterations=args.iterations_adv,
                    stepsize=args.stepsize_adv,
                    output_normalize=args.output_normalize,
                    perturbation=torch.zeros_like(data_eval).uniform_(-args.eps, args.eps).requires_grad_(True),
                    mode='min',
                    verbose=False
                )
            else:
                raise ValueError('invalid evaluation mode')
            
            with torch.no_grad():
                embedding_adv_eval_norm = model(data_eval_adv, output_normalize=False)  # we set output_normalize to True
                embedding_text, final_layer_bias, final_layer = embedding_text_labels_norm
                
                # logits_eval_adv = embedding_adv_eval_norm @ embedding_text + final_layer_bias
                logits_eval_adv = final_layer(embedding_adv_eval_norm)
                racc_eval = compute_acc(logits_eval_adv, targets_eval)
                embedding_eval_norm = model(data_eval, output_normalize=False)
                # logits_eval = embedding_eval_norm @ embedding_text + final_layer_bias
                logits_eval = final_layer(embedding_eval_norm)
                acc_eval = compute_acc(logits_eval, targets_eval)
                # note we compute the cosine sim between clean and adv embedding,
                # not between orig and adv embedding as for training
                cos_sim_eval = F.cosine_similarity(embedding_adv_eval_norm, embedding_eval_norm, dim=1).mean() 
                
                embedding_orig_eval_norm = model_orig(vision=data_eval, output_normalize=False)
                cos_sim_eval_clean = F.cosine_similarity(embedding_eval_norm, embedding_orig_eval_norm, dim=1).mean() 

            eval_logs['eval/racc'] = racc_eval
            eval_logs['eval/acc'] = acc_eval
            eval_logs['eval/cos-sim'] = cos_sim_eval
            eval_logs['eval/cos-sim-clean'] = cos_sim_eval_clean
            eval_logs['eval/rho'] = current_rho
            
            print(f'[eval-acc] {acc_eval:.2f} [eval-racc] {racc_eval:.2f} [eval-cos-sim] {cos_sim_eval:.3f} [eval-cos-sim-clean] {cos_sim_eval_clean:.3f} [eval-rho] {current_rho:.6f}\n')
            
            # new
            print(f'[current-lambda] {lambda_weight}')
            eval_logs['current-lambda'] = lambda_weight
            if normalized_difference is not None:
                eval_logs['normalized-difference'] = normalized_difference.mean()
            else:
                eval_logs['normalized-difference'] = None

            model.train()
            del data_eval_adv, data_eval, targets_eval, embedding_adv_eval_norm, logits_eval_adv, embedding_eval_norm, logits_eval, lambda_weight, normalized_difference

        lr_ = optimizer.param_groups[0].get('lr')
        if (step_total-1) % args.log_freq == 0:
            log_str = f'[step] {step_total} [lr] {lr_:.6f} [loss] {loss.item():.6f} [cos-sim] {cos_sim.item():.3f}'
            if is_classification:
                log_str += f' [acc] {acc:.2f} [racc] {racc:.2f}'
            
            log_str += f' [rho] {current_rho:.6f}'
            print(log_str)
            
            log_data = {
                'step': step_total,
                'lr': lr_,
                'rho': current_rho,
                'loss-adv': loss.item(),
                'loss-clean': loss_clean.item(),
                'loss-total': loss_total.item(),
                'cos-sim-clean': cos_sim_clean.item(),
                'cos-sim': cos_sim.item(),
                'acc': acc,
                'racc': racc,
                'avg/loss': loss_meter.avg,
                'avg/loss-clean': cleanloss_meter.avg,
                'avg/cos-sim': cos_sim_meter.avg,
                'avg/acc': acc_meter.avg,
                'avg/racc': racc_meter.avg,
            }
            log_data.update(eval_logs)
            if (step_total-1) % (args.log_freq * 10) == 0:
                # compute expected average epoch time in hours
                batch_average_time = (time.time() - epoch_start_time) / (i + 1) / (60**2)
                epoch_average_time = batch_average_time * len(dataloader)
                this_epoch_remaining = epoch_average_time - \
                                       (time.time() - epoch_start_time) / 60**2
                total_remaining = epoch_average_time * (args.total_epochs - epoch - i / len(dataloader))
                print(f'[epoch average time] {epoch_average_time:.2f} [this epoch remaining] '
                      f'{this_epoch_remaining:.2f} [total remaining] {total_remaining:.2f}')

                log_data.update({
                    'time/total-remaining': total_remaining,
                    'time/this-epoch-remaining': this_epoch_remaining,
                    'time/epoch-average-time': epoch_average_time,
                    'time/batch-average-time': batch_average_time,
                    'other/epoch': epoch + i / len(dataloader),
                })
            wandb.log(log_data)

        # save 10 models over the course of training
        if args.save_checkpoints and (step_total % (args.steps // 10) == 0):
            # save model and optimizer state_dict
            torch.save(unwrap_model(model).model.state_dict(), f'{args.output_dir}/checkpoints/step_{step_total}.pt')
            # torch.save(unwrap_model(lambda_network).mlp.state_dict(), f'{args.output_dir}/checkpoints/step_{step_total}_lambda_net.pt') # NOTE
            torch.save(optimizer.state_dict(), f'{args.output_dir}/checkpoints/step_{step_total}_opt.pt') 
            torch.save(optimizer_lambda.state_dict(), f'{args.output_dir}/checkpoints/step_{step_total}_lambda_opt.pt') 

        # every 200 steps, save a fallback model, which gets overwritten
        if step_total % 200 == 0:
            torch.save(unwrap_model(model).model.state_dict(), f'{args.output_dir}/checkpoints/fallback_{step_total}.pt')
            # torch.save(unwrap_model(lambda_network).mlp.state_dict(), f'{args.output_dir}/checkpoints/fallback_{step_total}_lambda_net.pt') # NOTE
            torch.save(optimizer.state_dict(), f'{args.output_dir}/checkpoints/fallback_{step_total}_opt.pt')
            torch.save(optimizer_lambda.state_dict(), f'{args.output_dir}/checkpoints/fallback_{step_total}_lambda_opt.pt')

            # remove old fallback models
            for file in os.listdir(f'{args.output_dir}/checkpoints'):
                if file.startswith('fallback') and not str(step_total) in file:
                    os.remove(f'{args.output_dir}/checkpoints/{file}')

        if step_total >= args.steps:
            break

        torch.cuda.empty_cache()
    return step_total


@torch.no_grad()
def compute_acc(logits, targets):
    preds_clean = logits.max(dim=1)[1].detach()
    acc = (preds_clean.eq(targets).sum() / targets.shape[0]).item() * 100
    return acc

def compute_loss(loss_str, embedding, targets, embedding_orig, logit_scale, 
                 embedding_text_labels_norm=None, reduction='mean', 
                 rho=0.0, weights=None):
    if loss_str == 'l2':  # For Fair
        assert embedding_orig is not None, "Reference logits must be provided for L2 divergence."
        # Handle tuple input
        embedding = embedding[0] if isinstance(embedding, tuple) else embedding
        embedding_orig = embedding_orig[-1] if isinstance(embedding_orig, tuple) else embedding_orig

        # Compute l2 loss
        loss, normalized_difference = l2(out=embedding, targets=embedding_orig, reduction=reduction, rho=rho, weights=weights)
        # TODO : add for other losses. 

    elif loss_str == 'linf':  # For L-infinity norm
        assert embedding_orig is not None, "Reference logits must be provided for L-infinity divergence."
        # Handle tuple input
        embedding = embedding[0] if isinstance(embedding, tuple) else embedding
        embedding_orig = embedding_orig[-1] if isinstance(embedding_orig, tuple) else embedding_orig

        # Compute l-infinity loss
        loss, normalized_difference = linf(out=embedding, targets=embedding_orig, reduction=reduction, rho=rho, weights=weights)

    elif loss_str == 'ce':  # For TeCoA
        # Handle tuple input
        embedding = embedding[0] if isinstance(embedding, tuple) else embedding
        embedding_orig = embedding_orig[-1] if isinstance(embedding_orig, tuple) else embedding_orig

        # Compute logits and cross-entropy loss
        embedding_text, final_layer_bias, final_layer = embedding_text_labels_norm
        # logits = embedding @ (logit_scale * embedding_text) + final_layer_bias
        logits = final_layer(embedding)
        loss, normalized_difference = ce(
            logits=logits,
            targets=targets,
            reduction=reduction,
            rho=rho,
            weights=weights
        )
    
    elif loss_str == 'kl':  # For KL divergence
        assert embedding_orig is not None, "Reference logits must be provided for KL divergence."
        # Handle tuple input
        embedding = embedding[0] if isinstance(embedding, tuple) else embedding
        embedding_orig = embedding_orig[-1] if isinstance(embedding_orig, tuple) else embedding_orig

        # Compute logits for KL divergence
        embedding_text, final_layer_bias = embedding_text_labels_norm
        logits = embedding @ (logit_scale * embedding_text) + final_layer_bias
        ref_logits = embedding_orig @ (logit_scale * embedding_text) + final_layer_bias

        loss, normalized_difference = kl_div(
            ref_logits=ref_logits,
            out_logits=logits,
            reduction=reduction,
            rho=rho,
            weights=weights
        )
    else:
        raise ValueError(f"Loss type '{loss_str}' not supported.")
    
    return loss, normalized_difference

def l2(out, targets, reduction='none', rho=0.0, weights=None):
    """
    Compute L2 loss according to the equation:
    max_φ min_θ E_x[ max_δ ||φ_θ(x + δ) - φ_ref(x)||_2^2 
                     + λ_φ(x)(||φ_θ(x) - φ_org(x)||_2^2 - ρ ||φ_org(x)||_2^2) ]
    
    Args:
        out: Current model embeddings (φ_θ)
        targets: Original model embeddings (φ_org or φ_ref)
        reduction: Type of reduction to apply ('none', 'mean')
        rho: ρ parameter controlling the regularization term
        weights: λ_φ(x) weights from lambda network
    """
    assert out.shape == targets.shape, f"Shape mismatch: {out.shape} != {targets.shape}"
    assert out.ndim == 2, f"Input tensors must be 2D: {out.shape}"
    assert out.size(0) > 1, "Batch size must be greater than 1."

    normalized_difference = ((out - targets) ** 2).sum(dim=1) / ((targets) ** 2).sum(dim=-1)
    squared_error = (normalized_difference - rho) * ((targets) ** 2).sum(dim=-1)

    if weights is not None:
        assert weights.shape[0] == squared_error.shape[0], f"Weights shape mismatch: {weights.shape} != {squared_error.shape}"
        if args.kkt_helper:
            squared_error = squared_error * squared_error.relu().detach() #squared_error.relu()
        squared_error = squared_error * weights

    # Apply reduction
    if reduction == 'mean':
        return squared_error.mean(), normalized_difference
    elif reduction == 'none':
        return squared_error, normalized_difference
    else:
        raise ValueError(f"Unsupported reduction: {reduction}")

def linf(out, targets, reduction='none', rho=0.0, weights=None):
    """
    Compute L-infinity loss according to the equation:
    max_φ min_θ E_x[ max_δ ||φ_θ(x + δ) - φ_ref(x)||_∞ 
                     + λ_φ(x)(||φ_θ(x) - φ_org(x)||_∞ - ρ ||φ_org(x)||_∞) ]
    
    This can be used with either scalar or vector Lagrangian multipliers.
    
    Args:
        out: Current model embeddings (φ_θ)
        targets: Original model embeddings (φ_org or φ_ref)
        reduction: Type of reduction to apply ('none', 'mean')
        rho: ρ parameter controlling the regularization term
        weights: λ_φ(x) weights from lambda network - can be scalar per sample or vector per feature
    """
    assert out.shape == targets.shape, f"Shape mismatch: {out.shape} != {targets.shape}"
    assert out.ndim == 2, f"Input tensors must be 2D: {out.shape}"
    assert out.size(0) > 1, "Batch size must be greater than 1."

    # Calculate absolute differences for each element in the embedding
    abs_diff = torch.abs(out - targets)
    
    if args.lagrangian_type == 'vector':
        # Compute normalized element-wise differences
        # Each element has its own constraint
        norm_targets = torch.abs(targets)
        # Avoid division by zero
        norm_targets = torch.clamp(norm_targets, min=1e-6)
        normalized_difference = abs_diff / norm_targets
        
        # Calculate element-wise constraints: (|φ_θ - φ_org|/|φ_org| - ρ) * |φ_org|
        element_constraints = (normalized_difference - rho) * norm_targets
        
        if weights is not None:
            # For vector Lagrangian, weights should have shape [batch_size, embedding_dim]
            assert weights.shape == element_constraints.shape, f"Vector weights shape mismatch: {weights.shape} != {element_constraints.shape}"
            
            if args.kkt_helper:
                # Apply KKT helper element-wise
                element_constraints = element_constraints * element_constraints.relu().detach()
            
            # Apply weights element-wise
            element_constraints = element_constraints * weights
            
        # Aggregate across the embedding dimension to get per-sample loss
        if reduction == 'mean':
            return element_constraints.mean(), normalized_difference
        elif reduction == 'none':
            # Sum over the embedding dimension, keeping batch dimension
            return element_constraints.sum(dim=1), normalized_difference
        else:
            raise ValueError(f"Unsupported reduction: {reduction}")
            
    else:  # 'scalar' (default)
        # Find max absolute difference for each sample (l-infinity norm)
        max_abs_diff, _ = torch.max(abs_diff, dim=1)
        
        # Get l-infinity norm of target for normalization
        max_abs_target, _ = torch.max(torch.abs(targets), dim=1)
        max_abs_target = torch.clamp(max_abs_target, min=1e-6)  # Avoid division by zero
        
        # Normalized l-infinity difference
        normalized_difference = max_abs_diff / max_abs_target
        
        # Apply constraint: (||φ_θ - φ_org||_∞/||φ_org||_∞ - ρ) * ||φ_org||_∞
        inf_error = (normalized_difference - rho) * max_abs_target
        
        if weights is not None:
            assert weights.shape[0] == inf_error.shape[0], f"Scalar weights shape mismatch: {weights.shape} != {inf_error.shape}"
            
            if args.kkt_helper:
                inf_error = inf_error * inf_error.relu().detach()
                
            inf_error = inf_error * weights
        
        # Apply reduction
        if reduction == 'mean':
            return inf_error.mean(), normalized_difference
        elif reduction == 'none':
            return inf_error, normalized_difference
        else:
            raise ValueError(f"Unsupported reduction: {reduction}")

def ce(logits, targets, reduction='mean', rho=0.0, weights=None):
    """
    Compute Cross Entropy loss with optional weighting and regularization.
    This is an alternative formulation to KL divergence that directly works with logits.
    
    Args:
        logits: Model output logits
        targets: Ground truth class labels
        reduction: Type of reduction to apply ('none', 'mean', 'sum')
        rho: Regularization parameter
        weights: Optional weights for each sample in the batch
    """
    assert logits.shape[0] == targets.shape[0], f"Shape mismatch: {logits.shape} vs {targets.shape}"
    assert logits.size(0) > 1, "Batch size must be greater than 1."
    assert reduction in ['none', 'mean', 'sum'], f"Unsupported reduction: {reduction}"

    # Compute raw cross-entropy loss
    ce_loss = F.cross_entropy(logits, targets, reduction='none')

    # Apply delta adjustment
    ce_loss = ce_loss - rho

    # Apply weights
    if weights is not None:
        assert weights.shape[0] == ce_loss.shape[0], f"Weights shape mismatch: {weights.shape} != {squared_error.shape}"
        ce_loss = ce_loss * weights

    # Reduce the loss
    if reduction == 'mean':
        ce_loss = ce_loss.mean(), None
    elif reduction == 'sum':
        ce_loss = ce_loss.sum(), None

    return ce_loss, None

def kl_div(ref_logits, out_logits, reduction='mean', rho=0.0, weights=None):
    """
    Compute KL divergence loss according to the equation:
    max_φ min_θ E_x[ max_δ D(p_org(·|x) || p_θ(·|x + δ)) 
                     + λ_φ(x)(D(p_org(·|x) || p_θ(·|x)) - ρ H(p_org(·|x))) ]
    
    Args:
        ref_logits: Original model logits (p_org)
        out_logits: Current model logits (p_θ)
        reduction: Type of reduction to apply
        rho: ρ parameter controlling entropy weight
        weights: λ_φ(x) weights from lambda network
    """
    assert ref_logits.shape == out_logits.shape, f"Shape mismatch: {ref_logits.shape} vs {out_logits.shape}"
    assert ref_logits.size(0) > 1, "Batch size must be greater than 1."
    assert reduction in ['none', 'mean', 'sum'], f"Unsupported reduction: {reduction}"

    # Convert logits to log probabilities and probabilities
    ref_log_probs = F.log_softmax(ref_logits, dim=1)
    out_log_probs = F.log_softmax(out_logits, dim=1)
    ref_probs = ref_log_probs.exp()
    
    # Compute KL divergence: D(p_org || p_θ)
    kl_loss = F.kl_div(out_log_probs, ref_probs, reduction='none', log_target=False).sum(dim=1)
    
    # Compute entropy of original distribution: H(p_org)
    entropy = -(ref_probs * ref_log_probs).sum(dim=1)  # Using log_probs directly
    
    # Compute constrained loss: D(p_org || p_θ) - ρ H(p_org)
    constrained_loss = kl_loss - rho * entropy

    # Apply weights (λ_φ) if provided
    if weights is not None:
        assert weights.shape[0] == constrained_loss.shape[0], f"Weights shape mismatch: {weights.shape} != {constrained_loss.shape}"
        if args.kkt_helper:
            # Apply KKT helper similar to l2 loss
            constrained_loss = constrained_loss * constrained_loss.relu().detach()
        constrained_loss = constrained_loss * weights

    # Apply reduction
    if reduction == 'mean':
        return constrained_loss.mean(), None
    elif reduction == 'sum':
        return constrained_loss.sum(), None
    else:  # 'none'
        return constrained_loss, None

def get_dataset(dataset_name, transform, imagenet_root=None):
    global classes
    if imagenet_root is None:
        imagenet_root = args.imagenet_root

    if dataset_name == 'imagenet':
        dataset = ImageNetDataset(
            root=imagenet_root + '/train',
            transform=transform,
        )
        dataset_eval = ImageNetDataset(
            root=imagenet_root + '/val',
            transform=transform,
        )
        classes = IMAGENET_1K_CLASS_ID_TO_LABEL
    if dataset_name == 'imagenet100':
        dataset = ImageNetDataset(
            root=imagenet_root + '/train',
            transform=transform,
        )
        dataset_eval = ImageNetDataset(
            root=imagenet_root + '/val',
            transform=transform,
        )
        classes = IMAGENET_100_CLASS_ID_TO_LABEL
    elif dataset_name == 'cifar10':
        dataset = CIFAR10(
            root='/mnt/raid10/ak-research-01/ak-research-01/codes/.cache/cifar', train=True, download=True,
            transform=transform,    
        )
        dataset_eval = CIFAR10(
            root='/mnt/raid10/ak-research-01/ak-research-01/codes/.cache/cifar', train=False, download=True,
            transform=transform,    
        )
        classes = dataset.classes  
        classes = dict(
            zip(range(len(classes)), classes))
    elif dataset_name == 'cifar100':
        dataset = CIFAR100(
            root='./cifar', train=True, download=True,
            transform=transform,    
        )
        dataset_eval = CIFAR100(
            root='./cifar', train=False, download=True,
            transform=transform,    
        )
        classes = dataset.classes  
        classes = dict(
            zip(range(len(classes)), classes))
    elif dataset_name == 'segment_anything':
        dataset = SamData('/data/naman_deep_singh/datasets/newSAM', transform=transform)
        print(dataset.__len__())
    elif dataset_name == 'coco':
        if os.path.exists('/mnt/datasets/coco'):
            image_dir_path = '/mnt/datasets/coco/train2017'
            annotations_path = '/mnt/datasets/coco/annotations/captions_train2017.json'
        elif os.path.exists('/mnt/lustre'):
            image_dir_path = '/mnt/lustre/hein/cschlarmann37/datasets/coco/train2017'
            annotations_path = '/mnt/lustre/hein/cschlarmann37/datasets/coco/annotations/captions_train2017.json'
        else:
            raise ValueError('COCO dataset not found')
        dataset = COCOFlickrDataset(
            image_dir_path=image_dir_path,
            annotations_path=annotations_path,
            transform=transform
        )
    elif dataset_name == 'eurosat':
        from torchvision.datasets import EuroSAT
        dataset = EuroSAT(
            root='./eurosat', download=True,
            transform=transform,
        )
        dataset_eval = EuroSAT(
            root='./eurosat', download=False,
            transform=transform,
        )
        classes = dataset.classes
        classes = dict(
            zip(range(len(classes)), classes))
    return dataset, dataset_eval

def cosine_lr(optimizer, base_lr, warmup_length, steps):
    def _lr_adjuster(step):
        if step < warmup_length:
            # linear warmup
            lr = base_lr * step / warmup_length
        else:
            # cosine learning rate decay
            step_progress = (step - warmup_length) / (steps - warmup_length)
            lr = 0.5 * base_lr * (1.0 + np.cos(np.pi * step_progress))
        
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        
        return lr
    
    return _lr_adjuster

if __name__ == '__main__':
    # set seeds
    torch.manual_seed(0)
    np.random.seed(0)

    # Parse command-line arguments
    args = parser.parse_args()
    args.eps /= 255
    args.stepsize_adv /= 255
    # make sure there is no string in args that should be a bool
    assert not any([isinstance(x, str) and x in ['True', 'False'] for x in args.__dict__.values()]), f'args contains a string that should be a bool: {args}'
    assert args.eval_freq % args.log_freq == 0, 'eval_freq must be a multiple of log_freq'

    num_gpus = torch.cuda.device_count()
    if num_gpus > 1:
        print(f'Number of GPUs available: {num_gpus}')
    else:
        print('No multiple GPUs available.')

    # set model name and output dir
    random_str = ''.join(random.choices(string.ascii_letters + string.digits, k=5))
    args.finetuned_model_name = f'{args.resnet_model}_{args.pretrained}_{args.dataset}_{args.loss}_{args.experiment_name}_{random_str}'
    args.finetuned_model_name = args.finetuned_model_name.replace('/', '_')
    args.output_dir = os.path.join(args.output_dir, args.finetuned_model_name) 
    print('output_dir: ', args.output_dir)
    
    # run
    main(args)
    
    sys.stdout.close()
    sys.stderr.close()
