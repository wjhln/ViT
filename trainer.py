from config import Config
from dataset import build_dataloader
from model import VisionTransformer, CNNModel
import torch.nn as nn
from torch import optim
from torch.utils.tensorboard import SummaryWriter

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
                
            print(f"Epoch {epoch}: Loss={avg_epoch_loss:.4f}, Accuracy={avg_epoch_accuracy:.4f}")

