from config import Config
from trainer import Trainer

def main():
    cfg = Config()
    trainer = Trainer(cfg)
    trainer.train()



if __name__ == '__main__':
    main()