import torch
import torch.nn as nn
import torch.nn.functional as F

from fsdl_practice.config import ImageDataConfig, CnnModelConfig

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
class CNN(nn.Module):
    def __init__(self, model_config: CnnModelConfig, data_config: ImageDataConfig):
        super().__init__()
        
        # Accept passed configs, otherwise set to default
        self.model_config = model_config or CnnModelConfig()
        self.data_config = data_config # No default allowed here

        #TODO think about number of channels to accept?
        # Set input shape, should be a (C, H, W) tuple
        c, h, w = self.data_config.input_shape
        assert (
            h == w
        ), f"input height and width must be the same, got {h} and {w}"

        num_classes = self.data_config.num_classes

        # Architectural hyperparameters
        conv_dim = self.model_config.conv_dim
        fc_dim = self.model_config.fc_dim
        fc_dropout = self.model_config.fc_dropout

        # Define the convolutional layers
        self.conv1 = ConvBlock(c, conv_dim)
        self.conv2 = ConvBlock(conv_dim, conv_dim)
        self.dropout = nn.Dropout(fc_dropout)
        self.max_pool = nn.MaxPool2d(2)

        # Because our 3x3 convs have padding size 1, they leave the input size unchanged.
        # The 2x2 max-pool divides the input size by 2.
        conv_output_h, conv_output_w = h // 2, w // 2
        self.fc_input_dim = int(conv_output_h * conv_output_w * conv_dim)
        self.fc1 = nn.Linear(self.fc_input_dim, fc_dim)
        self.fc2 = nn.Linear(fc_dim, num_classes)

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
        x = self.conv1(x) # (B, conv_dim H, W)
        x = self.conv2(x) # (B, conv_dim, H, W)
        x = self.max_pool(x) # (B, conv_dim, H//2, W//2)
        x = x.view(-1, self.fc_input_dim) # (B * conv_dim, H, W)
        x = self.dropout(x) # B, fc_dim
        x = F.relu(self.fc1(x)) # B, fc_dim
        x = self.fc2(x) # B, num_classes
        return x



