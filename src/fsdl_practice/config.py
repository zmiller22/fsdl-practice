from dataclasses import dataclass, field

### data_module configs ###
@dataclass(frozen=True)
class MNISTDataConfig:
    data_root: str = "./data"
    batch_size: int = 64
    eval_batch_size: int = 256
    num_workers: int = 0
    val_fraction: float = 0.1
    split_seed: int = 42
    shuffle_seed: int = 42
    pin_memory: bool = True

### data_type configs ###
@dataclass(frozen=True)
class ImageDataConfig:
    input_shape: tuple[int, int, int] # C, H, W
    num_classes: int

### model configs ###
@dataclass(frozen=True)
class CnnModelConfig:
    conv_dim: int = 64
    fc_dim: int = 128
    fc_dropout: float = 0.25
    random_seed: int = 42 #TODO not used... 


### Training configs ###
@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 10
    lr: float = 1e-3


