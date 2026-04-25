import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from data_loader import ColorizationDataset, HuggingFaceColorizationDataset, lab_to_rgb
from neural_network import ColorizationDiffusion
from helper_utils import AverageMeter, save_checkpoint
from metrics import EvaluationMetrics
import matplotlib.pyplot as plt
import numpy as np

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)

    if args.dataset_name:
        train_dataset = HuggingFaceColorizationDataset(args.dataset_name, split='train', max_samples=args.max_samples)
        print(f"Using Hugging Face dataset: {args.dataset_name}")
    else:
        train_dataset = ColorizationDataset(args.data_dir, mode='train')
        print(f"Using local dataset from: {args.data_dir}")
        
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False if args.dataset_name else True, pin_memory=True if device.type == 'cuda' else False)
    
    print(f"Found {len(train_dataset)} images for training.")

    model = ColorizationDiffusion(timesteps=args.timesteps).to(device)
    
    if args.resume and os.path.exists(args.resume):
        print(f"Resuming from {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        if 'state_dict_G' in checkpoint:
            model.load_state_dict(checkpoint['state_dict_G'])
        else:
            model.load_state_dict(checkpoint)

    criterion_MSE = nn.MSELoss().to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr, betas=(0.5, 0.999))

    evaluator = EvaluationMetrics(device)

    for epoch in range(args.epochs):
        model.train()
        
        loss_meter = AverageMeter()
        psnr_meter = AverageMeter()
        ssim_meter = AverageMeter()
        perc_dist_meter = AverageMeter()
        dist_corr_meter = AverageMeter()
        
        # When using streaming dataset, we don't have a fixed size per epoch that matches indices
        # but DataLoader with shuffle=False and iterable dataset handles this.
        # Actually our HF dataset is an iterable-like wrapped in a Dataset.
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}", total=len(train_loader))
        
        for i, data in enumerate(pbar):
            L = data['L'].to(device)
            ab = data['ab'].to(device)
            
            optimizer.zero_grad()
            
            noise_pred, noise = model(ab, L)
            loss = criterion_MSE(noise_pred, noise)
            
            loss.backward()
            optimizer.step()
            
            loss_meter.update(loss.item(), L.size(0))
            
            if i % 100 == 0:
                with torch.no_grad():
                    model.eval()
                    sample_L = L[:4]
                    sample_ab = ab[:4]
                    fake_ab = model.sample(sample_L)
                    model.train()
                
                fake_rgb = lab_to_rgb(sample_L, fake_ab)
                real_rgb = lab_to_rgb(sample_L, sample_ab)
                
                fake_rgb_t = torch.from_numpy(np.stack(fake_rgb)).permute(0, 3, 1, 2).to(device).float() / 255.0
                real_rgb_t = torch.from_numpy(np.stack(real_rgb)).permute(0, 3, 1, 2).to(device).float() / 255.0
                
                metrics = evaluator.evaluate_batch(fake_rgb_t, real_rgb_t, fake_ab, sample_ab)
                
                psnr_meter.update(metrics['psnr'], sample_L.size(0))
                ssim_meter.update(metrics['ssim'], sample_L.size(0))
                perc_dist_meter.update(metrics['perceptual_dist'], sample_L.size(0))
                dist_corr_meter.update(metrics['dist_corr'], sample_L.size(0))

            pbar.set_postfix({
                'Loss': f"{loss_meter.avg:.4f}",
                'PSNR': f"{psnr_meter.avg if psnr_meter.count > 0 else 0:.2f}",
                'SSIM': f"{ssim_meter.avg if ssim_meter.count > 0 else 0:.4f}"
            })
            
            # Since we are using streaming dataset, we might want to cap the steps per epoch
            if i >= len(train_loader) - 1:
                break

        save_checkpoint({
            'epoch': epoch + 1,
            'state_dict_G': model.state_dict(),
        }, is_best=False, filename=os.path.join(args.checkpoint_dir, f"checkpoint_epoch_{epoch+1}.pth"))

        with torch.no_grad():
            model.eval()
            sample_L = L[:1]
            sample_fake_ab = model.sample(sample_L)
            sample_real_ab = ab[:1]
            
            real_rgb = lab_to_rgb(sample_L, sample_real_ab)[0]
            fake_rgb = lab_to_rgb(sample_L, sample_fake_ab)[0]
            
            plt.figure(figsize=(10, 5))
            plt.subplot(1, 2, 1)
            plt.imshow(real_rgb)
            plt.axis('off')
            plt.subplot(1, 2, 2)
            plt.imshow(fake_rgb)
            plt.axis('off')
            plt.savefig(os.path.join(args.output_dir, f"sample_epoch_{epoch+1}.png"))
            plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data", help="Root data directory")
    parser.add_argument("--dataset_name", type=str, default="", help="Hugging Face dataset name (e.g. nickpai/coco2017-colorization)")
    parser.add_argument("--max_samples", type=int, default=None, help="Max samples to use from HF dataset")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--timesteps", type=int, default=500, help="Diffusion steps")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--output_dir", type=str, default="outputs", help="Directory to save sample outputs")
    parser.add_argument("--resume", type=str, default="", help="Resume checkpoint")
    
    args = parser.parse_args()
    train(args)
