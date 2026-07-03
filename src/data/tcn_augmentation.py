"""
Data Augmentation Techniques for Temporal Sequences

This module implements augmentation strategies specifically designed for
temporal convolutional networks processing safety prediction sequences.

Key improvements over previous version:
1. Selective Gaussian Noise - Only on sensor measurements (distance, velocity, force)
2. Removed Temporal Jitter - Breaks temporal causality
3. Added Feature Dropout (Temporal Masking) - Improves robustness
4. Dynamic feature selection - Robust to feature engineering changes
"""

import torch
import numpy as np


def get_sensor_feature_indices(feature_names):
    """
    Identify sensor measurement features by name patterns.

    This function dynamically identifies which features represent physical sensor
    measurements (distance, velocity, acceleration, force) based on their names.

    Args:
        feature_names: List of feature names (strings)

    Returns:
        numpy array of indices corresponding to sensor features

    Examples:
        >>> names = ['dist_head_mean', 'ttc_head_min', 'ee_vel_x']
        >>> get_sensor_feature_indices(names)
        array([0, 2])  # dist and vel are sensors, ttc is derived
    """
    # Keywords that identify sensor measurements
    sensor_keywords = [
        'dist',           # Distance measurements
        'vel',            # Velocity (linear and angular)
        'accel',          # Acceleration
        'force',          # External forces
        'torque'          # External torques
    ]

    sensor_indices = []
    sensor_names = []

    for idx, name in enumerate(feature_names):
        name_lower = name.lower()

        # Check if any sensor keyword appears in the feature name
        is_sensor = any(keyword in name_lower for keyword in sensor_keywords)

        if is_sensor:
            sensor_indices.append(idx)
            sensor_names.append(name)

    print(f"\n=== Sensor Feature Detection ===")
    print(f"Total features: {len(feature_names)}")
    print(f"Sensor features detected: {len(sensor_indices)}")
    print(f"Example sensor features:")
    for name in sensor_names[:10]:
        print(f"  - {name}")
    if len(sensor_names) > 10:
        print(f"  ... and {len(sensor_names) - 10} more")

    return np.array(sensor_indices)


class SelectiveGaussianNoise:
    """
    Add Gaussian noise ONLY to sensor measurements (distance, velocity, force).

    This is more realistic than adding noise to all features because:
    - Sensor measurements have inherent noise (measurement error, calibration drift)
    - Derived features (e.g., TTC, flags) should remain logically consistent
    - Preserves temporal causality while adding realistic variability
    """

    def __init__(self, noise_std=0.02, apply_prob=0.5, sensor_indices=None):
        """
        Initialize selective Gaussian noise augmentation.

        Args:
            noise_std: Standard deviation of Gaussian noise (relative to feature scale)
                      Default 0.02 = 2% noise (realistic sensor noise level)
            apply_prob: Probability of applying augmentation to a sequence
            sensor_indices: numpy array of feature indices to apply noise to.
                          If None, will be set later via set_sensor_indices()
        """
        self.noise_std = noise_std
        self.apply_prob = apply_prob
        self.sensor_indices = sensor_indices

    def set_sensor_indices(self, sensor_indices):
        """
        Set sensor feature indices after initialization.

        Args:
            sensor_indices: numpy array of feature indices
        """
        self.sensor_indices = sensor_indices

    def __call__(self, sequence, label):
        """
        Apply Gaussian noise to sensor features only.

        Args:
            sequence: (seq_len, n_features) tensor
            label: scalar tensor

        Returns:
            Augmented sequence and unchanged label
        """
        if self.sensor_indices is None:
            raise ValueError("sensor_indices not set. Call set_sensor_indices() first.")

        if torch.rand(1).item() < self.apply_prob:
            # Clone sequence to avoid in-place modification
            augmented = sequence.clone()

            # Apply noise only to sensor features
            for idx in self.sensor_indices:
                if idx < sequence.shape[1]:  # Safety check
                    noise = torch.randn(sequence.shape[0]) * self.noise_std
                    augmented[:, idx] = augmented[:, idx] + noise

            return augmented, label

        return sequence, label

    def __repr__(self):
        n_features = len(self.sensor_indices) if self.sensor_indices is not None else 0
        return f"SelectiveGaussianNoise(std={self.noise_std}, prob={self.apply_prob}, n_sensor_features={n_features})"


class TemporalMasking:
    """
    Feature Dropout (Temporal Masking) - randomly zero out entire features for some timesteps.

    This encourages the model to:
    - Not rely on any single feature too heavily
    - Learn robust representations that work even with missing data
    - Handle sensor failures gracefully

    Unlike spatial dropout (drop entire feature across time), we drop features
    at specific timesteps to maintain temporal structure.
    """

    def __init__(self, mask_prob=0.1, apply_prob=0.5, max_mask_ratio=0.3):
        """
        Initialize temporal masking augmentation.

        Args:
            mask_prob: Probability of masking each feature at each timestep
            apply_prob: Probability of applying this augmentation
            max_mask_ratio: Maximum ratio of timesteps to mask (prevents over-masking)
        """
        self.mask_prob = mask_prob
        self.apply_prob = apply_prob
        self.max_mask_ratio = max_mask_ratio

    def __call__(self, sequence, label):
        """
        Apply temporal masking to sequence.

        Args:
            sequence: (seq_len, n_features) tensor
            label: scalar tensor

        Returns:
            Masked sequence and unchanged label
        """
        if torch.rand(1).item() < self.apply_prob:
            seq_len, n_features = sequence.shape

            # Create mask: 1 = keep, 0 = drop
            mask = (torch.rand(seq_len, n_features) > self.mask_prob).float()

            # Ensure we don't mask too many timesteps (safety constraint)
            timesteps_masked = (mask.sum(dim=1) == 0).sum().item()
            if timesteps_masked > int(seq_len * self.max_mask_ratio):
                # If too many timesteps fully masked, don't apply this augmentation
                return sequence, label

            # Apply mask (element-wise multiplication)
            augmented = sequence * mask

            return augmented, label

        return sequence, label

    def __repr__(self):
        return f"TemporalMasking(mask_prob={self.mask_prob}, apply_prob={self.apply_prob}, max_mask_ratio={self.max_mask_ratio})"


class FeatureDropout:
    """
    Randomly drop entire features (across all timesteps) to prevent over-reliance.

    This is complementary to TemporalMasking:
    - TemporalMasking: Drop features at specific timesteps
    - FeatureDropout: Drop entire features for the whole sequence

    Encourages the model to learn redundant representations.
    """

    def __init__(self, dropout_prob=0.1, apply_prob=0.5):
        """
        Initialize feature dropout augmentation.

        Args:
            dropout_prob: Probability of dropping each feature
            apply_prob: Probability of applying this augmentation
        """
        self.dropout_prob = dropout_prob
        self.apply_prob = apply_prob

    def __call__(self, sequence, label):
        """
        Apply feature dropout to sequence.

        Args:
            sequence: (seq_len, n_features) tensor
            label: scalar tensor

        Returns:
            Augmented sequence and unchanged label
        """
        if torch.rand(1).item() < self.apply_prob:
            seq_len, n_features = sequence.shape

            # Create feature mask: 1 = keep, 0 = drop
            # Shape: (1, n_features) - broadcast across all timesteps
            mask = (torch.rand(1, n_features) > self.dropout_prob).float()

            # Ensure at least some features remain
            if mask.sum() < n_features * 0.5:  # Keep at least 50% of features
                return sequence, label

            # Apply mask
            augmented = sequence * mask

            return augmented, label

        return sequence, label

    def __repr__(self):
        return f"FeatureDropout(dropout_prob={self.dropout_prob}, apply_prob={self.apply_prob})"


class AugmentedTCNDataset(torch.utils.data.Dataset):
    """
    Wrapper dataset that applies augmentations to minority classes.

    This dataset selectively augments Warning and Critical sequences while
    leaving Safe sequences unchanged, creating more diverse training examples
    for minority classes without exact duplication.
    """

    def __init__(self, base_dataset, augmentations=None, augment_classes=[1, 2],
                 feature_names=None):
        """
        Initialize augmented dataset wrapper.

        Args:
            base_dataset: Original TCNSequenceDataset
            augmentations: List of augmentation functions to apply
            augment_classes: List of class indices to augment
                           Default [1, 2] = Warning and Critical only
            feature_names: List of feature names for sensor detection (optional)
                          If provided, will automatically configure SelectiveGaussianNoise
        """
        self.base_dataset = base_dataset
        self.augmentations = augmentations or []
        self.augment_classes = augment_classes

        # If feature names provided, configure sensor-based augmentations
        if feature_names is not None:
            sensor_indices = get_sensor_feature_indices(feature_names)

            # Set sensor indices for any SelectiveGaussianNoise augmentations
            for aug in self.augmentations:
                if isinstance(aug, SelectiveGaussianNoise):
                    aug.set_sensor_indices(sensor_indices)

        print(f"\n=== Augmented Dataset Configuration ===")
        print(f"Base dataset size: {len(base_dataset)} sequences")
        print(f"Augmentations: {len(self.augmentations)}")
        for aug in self.augmentations:
            print(f"  - {aug}")
        print(f"Augment classes: {[['Safe', 'Warning', 'Critical'][c] for c in augment_classes]}")

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        """
        Get sequence and apply augmentations if applicable.

        Args:
            idx: Index of sequence to retrieve

        Returns:
            (sequence, label) tuple, potentially augmented
        """
        sequence, label = self.base_dataset[idx]

        # Only augment minority classes (Warning, Critical)
        if label.item() in self.augment_classes:
            for aug in self.augmentations:
                sequence, label = aug(sequence, label)

        return sequence, label


def create_augmentation_pipeline(noise_std=0.02, noise_prob=0.3,
                                 mask_prob=0.1, mask_apply_prob=0.3,
                                 feature_dropout_prob=0.1, feature_dropout_apply_prob=0.2):
    """
    Create augmentation pipeline with improved techniques for time-series data.

    Note: If using SelectiveGaussianNoise, you must pass feature_names to
    AugmentedTCNDataset for automatic sensor feature detection.

    Args:
        noise_std: Standard deviation for selective Gaussian noise
        noise_prob: Probability of applying noise augmentation
        mask_prob: Probability of masking each feature at each timestep
        mask_apply_prob: Probability of applying temporal masking
        feature_dropout_prob: Probability of dropping each feature entirely
        feature_dropout_apply_prob: Probability of applying feature dropout

    Returns:
        List of augmentation functions
    """
    augmentations = [
        SelectiveGaussianNoise(noise_std=noise_std, apply_prob=noise_prob),
        TemporalMasking(mask_prob=mask_prob, apply_prob=mask_apply_prob),
        FeatureDropout(dropout_prob=feature_dropout_prob, apply_prob=feature_dropout_apply_prob)
    ]

    return augmentations
