from config import Config
from dataset import build_dataloader
from model import VisionTransformer, CNNModel
import torch
import torch.nn as nn
from torch import optim
from torch.utils.tensorboard import SummaryWriter
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
import numpy as np

class Trainer(object):
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.train_loader, self.test_loader = build_dataloader(self.cfg)
        if self.cfg.model_type == 'vit':
            self.model = VisionTransformer(
                self.cfg.n_channels,
                self.cfg.image_size,
                self.cfg.embed_dim,
                self.cfg.patch_size,
                self.cfg.n_attention_heads,
                self.cfg.dropout,
                self.cfg.forward_mul,
                self.cfg.n_layers,
                self.cfg.n_classes
            )
        elif self.cfg.model_type == 'cnn':
            self.model = CNNModel(self.cfg.n_channels, self.cfg.n_classes, self.cfg.dropout)
        else:
            raise ValueError("Unsupported model type !!!")
        
        if self.cfg.is_cuda:
            self.model = self.model.cuda()
        self.loss_fn = nn.CrossEntropyLoss()
        self.writer = SummaryWriter('runs/vit_training')

        if self.cfg.model_type == 'cnn':
            self.cam = GradCAM(model=self.model, target_layers=[self.model.conv6])

    def train(self):
        optimizer = optim.AdamW(self.model.parameters(), lr=self.cfg.lr, weight_decay=1e-3)
        for epoch in range(self.cfg.epochs):
            self.model.train()
            
            epoch_loss = 0.0
            epoch_accuracy = 0.0
            num_batches = 0
            
            for x, y in self.train_loader:
                if self.cfg.is_cuda:
                    x, y = x.cuda(), y.cuda()
                logits = self.model(x)
                loss = self.loss_fn(logits, y)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                batch_pred = logits.argmax(dim=1)
                batch_accuracy = (y == batch_pred).float().mean()
                
                epoch_loss += loss.item()
                epoch_accuracy += batch_accuracy.item()
                num_batches += 1
            
            avg_epoch_loss = epoch_loss / num_batches
            avg_epoch_accuracy = epoch_accuracy / num_batches
            
            self.writer.add_scalar('Loss/Train', avg_epoch_loss, epoch)
            self.writer.add_scalar('Accuracy/Train', avg_epoch_accuracy, epoch)
            self.visualize_gradcam(epoch)
                
            print(f"Epoch {epoch}: Loss={avg_epoch_loss:.4f}, Accuracy={avg_epoch_accuracy:.4f}")

    
    def visualize_gradcam(self, epoch):
        if self.cfg.model_type != 'cnn':
            return
        
        self.model.eval()
        with torch.no_grad():
            images, lables = next(iter(self.test_loader))
            if self.cfg.is_cuda:
                images = images.cuda()
        
        num_vis = min(8, images.size(0))
        vis_images = []
        vis_originals = []

        for i in range(num_vis):
            img = images[i:i+1]
            gray_cam = self.cam(img)
            gray_cam = gray_cam[0]
            rgb_img = img[0].cpu().numpy().transpose(1,2,0)
            rgb_img = (rgb_img - rgb_img.min()) / (rgb_img.max() - rgb_img.min())
            cam_image = show_cam_on_image(rgb_img, gray_cam, use_rgb=True)
            vis_images.append(cam_image)
            vis_originals.append(rgb_img)
        
        vis_images = np.stack(vis_images).transpose(0, 3, 1, 2) / 255.0
        vis_originals = np.stack(vis_originals).transpose(0, 3, 1, 2)
        if epoch == 0:
            self.writer.add_images('Original', vis_originals, epoch)
        self.writer.add_images('Heatmap', vis_images, epoch)