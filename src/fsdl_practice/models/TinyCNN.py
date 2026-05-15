import torch
import torch.nn as nn
import torch.nn.functional as F

from fsdl_practice.config import ImageDataConfig, TinyCNNModelConfig

#TODO update documentation
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.relu = nn.ReLU()

    def forward(self, x):
        """Applies the ConvBlock to x. 
        
        Parameters
        ----------
        x : (B, C,H, W) tensor input to the ConvBlock

        Returns
        -------
        x: torch.tensor (B, C, H, W) tensor output of the ConvBlock
        """
        x = self.conv(x)
        x = self.relu(x)
        return x

#TODO update documentation
class TinyCNN(nn.Module):
    def __init__(self, model_config: TinyCNNModelConfig, data_config: ImageDataConfig):
        super().__init__()
        
        # Use configs
        self.model_config = model_config
        self.data_config = data_config # No default allowed here

        # Set input shape, should be a (C, H, W) tuple
        c, h, w = self.data_config.input_shape
        assert (
            h == w
        ), f"input height and width must be the same, got {h} and {w}"

        num_classes = self.data_config.num_classes

        # Architectural hyperparameters
        kernel_size = self.model_config.kernel_size
        padding = (kernel_size - 1) // 2 # same padding for odd kernels
        ch1 = self.model_config.conv1_channels
        ch2 = self.model_config.conv2_channels
        pool_size = self.model_config.pool_size

        self.features = nn.Sequential(
            nn.Conv2d(c, ch1, kernel_size=kernel_size, padding=padding),
            nn.MaxPool2d(pool_size, pool_size),
            nn.Conv2d(ch1, ch2, kernel_size=kernel_size, padding=padding),
            nn.MaxPool2d(pool_size, pool_size),
        )

        # Use dummy input to find the flattened feature size after conv layers
        with torch.no_grad():
            dummy_input = torch.zeros(1, c, h, w)
            n_features = self.features(dummy_input).flatten(1).shape[1]

        self.classifier = nn.Linear(n_features, num_classes)


    def forward(self, x):
        """Applies the CNN to x. 
        
        Parameters
        ----------
        x : (B, C, H, W) tensor input to the CNN, H and W should be equal

        Returns
        -------
        x: torch.tensor (B, num_classes) tensor output of the CNN
        """
        # x = (B, C, H, W)
        x = self.features(x)
        x = x.flatten(1) # flatten all dimensions except batch
        x = self.classifier(x)
        return x



