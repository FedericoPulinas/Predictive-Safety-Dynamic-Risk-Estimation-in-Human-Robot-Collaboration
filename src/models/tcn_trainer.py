import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np
from pathlib import Path

class TCNTrainer:
    """
    Training loop for TCN model with early stopping and learning rate scheduling
    """

    def __init__(self,
                 model,
                 train_loader,
                 val_loader,
                 class_weights=None,
                 learning_rate=0.001,
                 weight_decay=0.0,
                 device='cuda',
                 patience=30,
                 checkpoint_dir='results/models',
                 log_dir='results/logs/tcn'):
        """
        Args:
            model: TCN model instance
            train_loader: DataLoader for training set
            val_loader: DataLoader for validation set
            class_weights: List/array of class weights for loss function
            learning_rate: Initial learning rate
            weight_decay: L2 regularization strength (default: 0.0)
            device: 'cuda' or 'cpu'
            patience: Early stopping patience (default: 30)
            checkpoint_dir: Directory to save model checkpoints
            log_dir: Directory for TensorBoard logs
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device

        # Create directories
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir = Path(checkpoint_dir)

        # Loss function with class weights
        if class_weights is not None:
            # Handle both tensor and array inputs
            if isinstance(class_weights, torch.Tensor):
                weights = class_weights.to(device)
            else:
                weights = torch.FloatTensor(class_weights).to(device)
            self.criterion = nn.CrossEntropyLoss(weight=weights)
            print(f"Using weighted loss with weights: {weights.cpu().numpy()}")
        else:
            self.criterion = nn.CrossEntropyLoss()
            print("Using unweighted loss")

        # Optimizer: Adam with weight decay
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=weight_decay
        )

        # Learning rate scheduler: reduce by 50% when val loss plateaus
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',           # Minimize validation loss
            factor=0.5,           # Reduce LR by 50%
            patience=5,           # Wait 3 epochs before reducing
            verbose=True,
            min_lr=1e-5          # Don't go below this LR
        )

        # TensorBoard logging
        self.writer = SummaryWriter(log_dir)

        # Early stopping parameters
        self.best_val_loss = float('inf')
        self.best_val_acc = 0.0
        self.patience = patience
        self.patience_counter = 0

        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rates': []
        }

    def train_epoch(self, epoch):
        """
        Train for one epoch

        Returns:
            avg_loss: Average training loss
            accuracy: Training accuracy (%)
        """
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0

        # Progress bar
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch} [Train]')

        for sequences, labels in pbar:
            # Move to device
            sequences = sequences.to(self.device)
            labels = labels.to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            logits = self.model(sequences)
            loss = self.criterion(logits, labels)

            # Backward pass
            loss.backward()

            # Gradient clipping (prevent exploding gradients)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            # Optimizer step
            self.optimizer.step()

            # Statistics
            total_loss += loss.item() * sequences.size(0)
            _, predicted = torch.max(logits, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

            # Update progress bar
            current_acc = 100 * correct / total
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{current_acc:.2f}%'
            })

        avg_loss = total_loss / total
        accuracy = 100 * correct / total

        return avg_loss, accuracy

    def validate(self, epoch):
        """
        Validate on validation set

        Returns:
            avg_loss: Average validation loss
            accuracy: Validation accuracy (%)
            all_preds: All predictions
            all_labels: All ground truth labels
        """
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0

        all_preds = []
        all_labels = []
        all_probs = []

        # Progress bar
        pbar = tqdm(self.val_loader, desc=f'Epoch {epoch} [Val]  ')

        with torch.no_grad():
            for sequences, labels in pbar:
                # Move to device
                sequences = sequences.to(self.device)
                labels = labels.to(self.device)

                # Forward pass
                logits = self.model(sequences)
                loss = self.criterion(logits, labels)

                # Get predictions and probabilities
                probs = torch.softmax(logits, dim=1)
                _, predicted = torch.max(logits, 1)

                # Statistics
                total_loss += loss.item() * sequences.size(0)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)

                # Store predictions
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())

                # Update progress bar
                current_acc = 100 * correct / total
                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{current_acc:.2f}%'
                })

        avg_loss = total_loss / total
        accuracy = 100 * correct / total

        return avg_loss, accuracy, np.array(all_preds), np.array(all_labels), np.array(all_probs)

    def train(self, n_epochs=100):
        """
        Full training loop with early stopping

        Args:
            n_epochs: Maximum number of epochs

        Returns:
            model: Best model (with lowest validation loss)
        """
        print("\n" + "="*70)
        print("Starting TCN Training")
        print("="*70)
        print(f"Device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Validation samples: {len(self.val_loader.dataset)}")
        print(f"Batch size: {self.train_loader.batch_size}")
        print(f"Max epochs: {n_epochs}")
        print(f"Early stopping patience: {self.patience}")
        print("="*70 + "\n")

        for epoch in range(1, n_epochs + 1):
            # Train
            train_loss, train_acc = self.train_epoch(epoch)

            # Validate
            val_loss, val_acc, val_preds, val_labels, val_probs = self.validate(epoch)

            # Learning rate scheduling
            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]['lr']

            # Store history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rates'].append(current_lr)

            # TensorBoard logging
            self.writer.add_scalars('Loss', {
                'train': train_loss,
                'val': val_loss
            }, epoch)
            self.writer.add_scalars('Accuracy', {
                'train': train_acc,
                'val': val_acc
            }, epoch)
            self.writer.add_scalar('Learning_Rate', current_lr, epoch)

            # Print epoch summary
            print(f"\n{'='*70}")
            print(f"Epoch {epoch}/{n_epochs} Summary:")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
            print(f"  Learning Rate: {current_lr:.6f}")

            # Early stopping and checkpointing
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_val_acc = val_acc
                self.patience_counter = 0

                # Save best model
                checkpoint_path = self.checkpoint_dir / 'tcn_best.pth'
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_loss': val_loss,
                    'val_acc': val_acc,
                    'train_loss': train_loss,
                    'train_acc': train_acc
                }, checkpoint_path)

                print(f"  ✓ New best model saved (val_loss: {val_loss:.4f})")
            else:
                self.patience_counter += 1
                print(f"  No improvement ({self.patience_counter}/{self.patience})")

                if self.patience_counter >= self.patience:
                    print(f"\n{'='*70}")
                    print(f"Early stopping triggered after {epoch} epochs")
                    print(f"Best validation loss: {self.best_val_loss:.4f}")
                    print(f"Best validation accuracy: {self.best_val_acc:.2f}%")
                    print(f"{'='*70}\n")
                    break

            print(f"{'='*70}\n")

        # Close TensorBoard writer
        self.writer.close()

        # Load best model
        print("Loading best model...")
        checkpoint = torch.load(self.checkpoint_dir / 'tcn_best.pth')
        self.model.load_state_dict(checkpoint['model_state_dict'])

        print("\nTraining completed!")
        print(f"Best epoch: {checkpoint['epoch']}")
        print(f"Best val loss: {checkpoint['val_loss']:.4f}")
        print(f"Best val acc: {checkpoint['val_acc']:.2f}%")

        return self.model

    def save_history(self, filepath='results/tcn_training_history.npz'):
        """Save training history to file"""
        np.savez(filepath, **self.history)
        print(f"Training history saved to {filepath}")