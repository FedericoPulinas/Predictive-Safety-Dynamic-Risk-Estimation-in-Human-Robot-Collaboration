import torch
import numpy as np
from torch.utils.data import Dataset

class TCNSequenceDataset(Dataset):
    """
    PyTorch Dataset for TCN training with temporal sequences and future prediction

    Converts windowed features into sequences and applies temporal label shifting
    for prediction horizon.
    """

    def __init__(self,
                 features: np.ndarray,
                 labels: np.ndarray,
                 sequence_length: int = 20,
                 prediction_horizon_frames: int = 1,
                 stride: int = 1,
                 scenario_ids: np.ndarray = None):
        """
        Args:
            features: Feature array (n_windows, n_features)
                     These are the windowed features from FeatureExtractor
            labels: Label array (n_windows,)
                   Safety labels (0=Safe, 1=Warning, 2=Critical)
            sequence_length: Number of past windows to use as input (default: 20)
                           With 50% overlap (2 windows/sec), 20 windows = 10 seconds of history
            prediction_horizon_frames: Number of windows into future to predict (default: 1)
                                      With 2 windows/sec, 1 window = 0.5 seconds
            stride: Stride for creating sequences (default: 1)
                   stride=1: Create sequence every window (dense)
                   stride=2: Create sequence every 1.0s (sparse)
            scenario_ids: Optional array of scenario identifiers for each window
                         Used to ensure sequences don't span across different scenarios
        """
        self.features = torch.FloatTensor(features)
        self.labels = torch.LongTensor(labels)
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon_frames
        self.stride = stride
        self.scenario_ids = scenario_ids

        # Create valid sequence indices
        self.valid_indices = self._create_sequence_indices()

        # Calculate actual time coverage
        window_freq = 2.0  # 2 windows per second with 50% overlap
        history_seconds = sequence_length / window_freq
        prediction_seconds = prediction_horizon_frames / window_freq

        print(f"TCNSequenceDataset initialized:")
        print(f"  Total windows: {len(features)}")
        print(f"  Sequence length: {sequence_length} windows ({history_seconds:.1f} seconds history)")
        print(f"  Prediction horizon: {prediction_horizon_frames} window(s) ({prediction_seconds:.1f} seconds)")
        print(f"  Window frequency: {window_freq} windows/second (50% overlap)")
        print(f"  Valid sequences: {len(self.valid_indices)}")

    def _create_sequence_indices(self):
        """
        Create indices for valid sequences with future prediction labels

        For each sequence:
          - Input: features[i:i+sequence_length]  (e.g., 20 windows = 10 seconds)
          - Output: labels[i+sequence_length+prediction_horizon-1]  (e.g., 1 window = 0.5s into future)

        Returns:
            List of valid starting indices
        """
        n_windows = len(self.features)
        valid_indices = []

        for i in range(0, n_windows, self.stride):
            # Check if we have enough past data
            if i + self.sequence_length >= n_windows:
                break

            # Check if we have enough future data for the label
            label_idx = i + self.sequence_length + self.prediction_horizon - 1
            if label_idx >= n_windows:
                break

            # If scenario_ids provided, ensure sequence doesn't span scenarios
            if self.scenario_ids is not None:
                seq_scenarios = self.scenario_ids[i:label_idx+1]
                if len(np.unique(seq_scenarios)) > 1:
                    continue  # Skip sequences that cross scenario boundaries

            valid_indices.append(i)

        return valid_indices

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        """
        Get a single sequence and its future label

        Returns:
            sequence: (sequence_length, n_features) tensor
            label: scalar tensor (class index)
        """
        start_idx = self.valid_indices[idx]
        end_idx = start_idx + self.sequence_length

        # Label is from the future (0.5 seconds ahead)
        label_idx = end_idx + self.prediction_horizon - 1

        # Extract sequence and label
        # Clone to create independent tensor with own storage (needed for DataLoader multiprocessing)
        sequence = self.features[start_idx:end_idx].clone()  # (sequence_length, n_features)
        label = self.labels[label_idx].clone()                # scalar

        return sequence, label

    def get_sequence_with_metadata(self, idx):
        """
        Get sequence with additional metadata for debugging/visualization

        Returns:
            sequence, label, start_idx, end_idx, label_idx
        """
        start_idx = self.valid_indices[idx]
        end_idx = start_idx + self.sequence_length
        label_idx = end_idx + self.prediction_horizon - 1

        sequence = self.features[start_idx:end_idx]
        label = self.labels[label_idx]

        return sequence, label, start_idx, end_idx, label_idx