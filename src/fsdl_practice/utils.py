from torch.utils.data import DataLoader


def inspect_dataloader(dataloader: DataLoader) -> None:
    """Inspects a dataloader by printing the shapes of the first batch of data and labels. 
    Also prints the number of batches in the dataloader.

    Parameters
    ----------
    dataloader : torch.utils.data.DataLoader
        The dataloader to inspect.
    """

    print("Number of batches in dataloader: ", len(dataloader))
    
    features, labels = next(iter(dataloader))
    print(f"Features shape: {features.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Sample label: {labels[0]}")