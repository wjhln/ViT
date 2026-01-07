from config import Config
from trainer import Trainer

from PIL import Image
Image.ANTIALIAS = Image.Resampling.LANCZOS

def main():
    cfg = Config()
    trainer = Trainer(cfg)
    trainer.train()



if __name__ == '__main__':
    main()