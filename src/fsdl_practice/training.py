from typing import Optional, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from fsdl_practice.config import TrainingConfig

class Trainer:
    def __init__(
            self,
            model: nn.Module,
            train_loader: DataLoader,
            val_loader: Optional[DataLoader],
            test_loader: DataLoader,
            optimizer: torch.optim.Optimizer,
            loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
            config: TrainingConfig,
            device: Optional[str] = None,
    ):
        
        self.config = config
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.optimizer = optimizer
        self.loss_fn = loss_fn

        # Set training state
        self.current_epoch = 0
        self.history: dict[str, list[float]] = {
            "train_loss": [],
            "val_loss": [],
            "val_acc": [],
        }

    def fit(self) -> None:
        for epoch in range(self.config.epochs):
            self.current_epoch = epoch
            
            train_loss = self._train_one_epoch()
            self.history["train_loss"].append(train_loss)

            log_msg = f"Epoch {epoch+1}/{self.config.epochs} | train_los={train_loss:.4f}"

            if self.val_loader is not None:
                val_loss, val_acc = self._evaluate(self.val_loader)
                self.history["val_loss"].append(val_loss)
                self.history["val_acc"].append(val_acc)
                log_msg += f" | val_loss={val_loss:.4f} | val_acc={val_acc:.4f}"


    def test(self) -> tuple[float, float]:
        test_loss, test_acc = self._evaluate(self.test_loader)
        print(f"Test | loss={test_loss:.4f} | acc={test_acc:.4f}")
        return test_loss, test_acc


    def _train_one_epoch(self) -> float:
        
        self.model.train() # recall that this is built into nn.Module
        total_loss = 0.0
        num_samples = 0

        for images, labels in self.train_loader:
            # Move each batch to device
            images = images.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(images)
            loss = self.loss_fn(logits, labels)
            loss.backward()
            self.optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            num_samples += batch_size

        return total_loss/num_samples
    
    @torch.no_grad
    def _evaluate(self, loader: DataLoader) -> tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        num_correct = 0
        num_samples = 0

        for images, labels in loader:
            labels = labels.to(self.device)
            images = images.to(self.device)

            logits = self.model(images)
            loss = self.loss_fn(logits, labels)

            total_loss = loss.item() * labels.size(0)
            num_correct += (logits.argmax(dim=1) == labels).sum().item()
            num_samples += labels.size(0)

        return total_loss/num_samples, num_correct/num_samples


