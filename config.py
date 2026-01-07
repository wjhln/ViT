class Config:
    # dataset
    data_path = './data'
    dataset = 'CIFAR10'
    n_classes = 10
    image_size = 32 
    
    # model
    n_channels = 3
    embed_dim = 128
    patch_size = 4
    dropout = 0.1

    n_attention_heads = 4
    forward_mul = 2
    n_layers = 6
    
    # training
    model_type = 'cnn'
    num_workers = 4
    batch_size = 128
    epochs = 200
    is_cuda = True
    lr = 5e-4