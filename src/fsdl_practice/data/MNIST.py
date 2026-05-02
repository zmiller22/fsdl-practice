from typing import Optional

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from torchvision.datasets import MNIST

from fsdl_practice.config import MNISTDataConfig, ImageDataConfig

class MNISTDataModule: 
    # MNIST fixed values
    _MEAN = (0.1307,)
    _STD = (0.3081,)
    _INPUT_SHAPE = (1,28,28)
    _NUM_CLASSES = 10



    def __init__(self, config: MNISTDataConfig):
        self.config = config or MNISTDataConfig()
        self._is_setup = False
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

    def setup(self) -> None:
        if self._is_setup:
            raise RuntimeError("setup() has already been called on this data module.")
        
        # Convert MNIST PIL image data into tensors and normalize
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(self._MEAN, self._STD)
        ])

        # Download full 60k train dataset from torchvision MNIST 
        full_train = MNIST(
            root=self.config.data_root,
            train=True,
            download=True,
            transform=transform,
        )

        # Reproducible train/val split from the 60k train set
        val_size = int(len(full_train) * self.config.val_fraction)
        train_size = len(full_train) - val_size

        if val_size > 0:
            split_generator = torch.Generator().manual_seed(self.config.split_seed)
            self.train_dataset, self.val_dataset = random_split(
                full_train, 
                lengths=[train_size, val_size],
                generator=split_generator,
            )
        else:
            self.train_dataset = full_train
            self.val_dataset = None


        # Download 10k test set from torchvision MNIST
        self.test_dataset = MNIST(
            root=self.config.data_root,
            train=False,
            download=True,
            transform=transform,
        )

        self._is_setup = True

    def get_dataloaders(
            self, 
    ) -> tuple[DataLoader, Optional[DataLoader], DataLoader]:
        
        # Check to make sure necessary datasets have been setup
        if not self._is_setup:
            raise RuntimeError("Must call setup() before get_dataloaders().")
        
        assert self.train_dataset is not None
        assert self.test_dataset is not None

        shuffle_generator = torch.Generator().manual_seed(self.config.shuffle_seed)

        train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers, 
            pin_memory=self.config.pin_memory,
        )

        val_loader = None
        if self.val_dataset is not None:
            val_loader = DataLoader(
                self.val_dataset,
                batch_size=self.config.batch_size,
                shuffle=True,
                num_workers=self.config.num_workers, 
                pin_memory=self.config.pin_memory,
            )
        
        test_loader = DataLoader(
            self.test_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers, 
            pin_memory=self.config.pin_memory,
        )

        return train_loader, val_loader, test_loader
    
    # Generate proper image config for MNIST class 
    @property
    def image_config(self) -> ImageDataConfig:
        return ImageDataConfig(
            input_shape = self._INPUT_SHAPE,
            num_classes = self._NUM_CLASSES
        )

