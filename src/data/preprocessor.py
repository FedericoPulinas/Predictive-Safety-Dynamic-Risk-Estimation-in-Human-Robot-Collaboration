import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

class DataPreprocessor:
    """Preprocess features and create train/val/test splits"""

    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_names = None

    def handle_missing_values(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values based on semantic meaning

        Categories:
        1. Human not detected → Large distance, zero velocity
        2. Robot not moving → Zero velocity/acceleration
        3. No forces → Zero force/torque
        4. Invalid computations → Zero rate/change
        5. Empty aggregations → Zero std/percentage
        6. Remaining → Median (last resort)
        """
        print(f"\n=== Semantic Missing Value Handling ===")
        print(f"Total missing values: {X.isnull().sum().sum()}")

        # First pass: Replace inf with large number (invalid computations)
        X = X.replace([np.inf, -np.inf], 999.0)
        print(f"After inf replacement: {X.isnull().sum().sum()} missing")

        # Category 1: Human position/distance features → Large distance (human not present)
        human_dist_patterns = ['dist_', 'distance_', 'torso_to_base']
        human_dist_cols = [col for col in X.columns
                           if any(p in col for p in human_dist_patterns)]
        if human_dist_cols:
            X[human_dist_cols] = X[human_dist_cols].fillna(999.0)
            print(f"Filled {len(human_dist_cols)} distance features with 999.0 (human not present)")

        # Category 2: TTC features → Infinite (no collision risk)
        ttc_cols = [col for col in X.columns if 'ttc' in col.lower()]
        if ttc_cols:
            X[ttc_cols] = X[ttc_cols].fillna(999.0)
            print(f"Filled {len(ttc_cols)} TTC features with 999.0 (no collision risk)")

        # Category 3: Velocity/acceleration features → Zero (stationary/no change)
        velocity_patterns = ['_vel_', 'velocity', 'accel', '_rate']
        velocity_cols = [col for col in X.columns
                         if any(p in col for p in velocity_patterns)]
        if velocity_cols:
            X[velocity_cols] = X[velocity_cols].fillna(0.0)
            print(f"Filled {len(velocity_cols)} velocity/rate features with 0.0 (stationary)")

        # Category 4: Force/torque features → Zero (no contact)
        force_cols = [col for col in X.columns
                      if 'force' in col.lower() or 'torque' in col.lower()]
        if force_cols:
            X[force_cols] = X[force_cols].fillna(0.0)
            print(f"Filled {len(force_cols)} force/torque features with 0.0 (no contact)")

        # Category 5: Standard deviation features → Zero (no variation)
        std_cols = [col for col in X.columns if '_std' in col]
        if std_cols:
            X[std_cols] = X[std_cols].fillna(0.0)
            print(f"Filled {len(std_cols)} std features with 0.0 (no variation)")

        # Category 6: Percentage features → Zero (no events)
        pct_cols = [col for col in X.columns if 'pct_' in col or '_ratio' in col]
        if pct_cols:
            X[pct_cols] = X[pct_cols].fillna(0.0)
            print(f"Filled {len(pct_cols)} percentage features with 0.0 (no events)")

        # Category 7: Remaining features → Median (last resort for positions, etc.)
        remaining_missing = X.isnull().sum()
        if remaining_missing.sum() > 0:
            print(f"\nRemaining features with missing values:")
            print(remaining_missing[remaining_missing > 0])

            # Use median only as last resort for absolute positions
            X = X.fillna(X.median())
            print(f"Filled remaining with median (fallback)")

        print(f"\nFinal missing values: {X.isnull().sum().sum()}")

        return X

    def remove_metadata_columns(self, X: pd.DataFrame) -> pd.DataFrame:
        """Remove non-feature columns (metadata)"""
        metadata_cols = ['window_center_time', 'scenario', 'window_duration']
        cols_to_drop = [col for col in metadata_cols if col in X.columns]

        if cols_to_drop:
            print(f"\nRemoving metadata columns: {cols_to_drop}")
            X = X.drop(columns=cols_to_drop)

        return X

    def normalize_features(self, X: pd.DataFrame, fit: bool = True) -> np.ndarray:
        """
        Normalize features using StandardScaler

        Args:
            X: Features DataFrame
            fit: If True, fit scaler on data. If False, use existing scaler.
        """
        if fit:
            X_scaled = self.scaler.fit_transform(X)
            print(f"\nFitted scaler on {X.shape[0]} samples")
        else:
            X_scaled = self.scaler.transform(X)

        return X_scaled

    def create_scenario_based_splits(self, X: pd.DataFrame, y: np.ndarray,
                                     scenario_labels: np.ndarray,
                                     train_scenarios: list,
                                     val_scenarios: list,
                                     test_scenarios: list) -> dict:
        """
        Create train/val/test splits based on scenarios (NO data leakage)

        Each scenario is assigned entirely to one split. This prevents temporal
        leakage from overlapping windows and ensures true generalization to
        unseen interaction types.

        Args:
            X: Features DataFrame
            y: Labels array
            scenario_labels: Scenario name for each sample
            train_scenarios: List of scenario names for training
            val_scenarios: List of scenario names for validation
            test_scenarios: List of scenario names for testing

        Returns:
            Dictionary with train/val/test splits
        """
        print(f"\n=== Scenario-Based Data Splits ===")
        print(f"Train scenarios: {train_scenarios}")
        print(f"Val scenarios:   {val_scenarios}")
        print(f"Test scenarios:  {test_scenarios}")

        # Create boolean masks for each split
        train_mask = np.isin(scenario_labels, train_scenarios)
        val_mask = np.isin(scenario_labels, val_scenarios)
        test_mask = np.isin(scenario_labels, test_scenarios)

        # Split data
        X_train = X[train_mask]
        X_val = X[val_mask]
        X_test = X[test_mask]

        y_train = y[train_mask]
        y_val = y[val_mask]
        y_test = y[test_mask]

        # Print split sizes
        total = len(X)
        print(f"\nSplit sizes:")
        print(f"Train: {len(X_train)} samples ({100*len(X_train)/total:.1f}%)")
        print(f"Val:   {len(X_val)} samples ({100*len(X_val)/total:.1f}%)")
        print(f"Test:  {len(X_test)} samples ({100*len(X_test)/total:.1f}%)")

        # Check class distribution for each split
        for split_name, split_labels, split_scenarios in [
            ('Train', y_train, train_scenarios),
            ('Val', y_val, val_scenarios),
            ('Test', y_test, test_scenarios)
        ]:
            unique, counts = np.unique(split_labels, return_counts=True)
            print(f"\n{split_name} class distribution (from {split_scenarios}):")
            for label, count in zip(unique, counts):
                print(f"  Class {label}: {count} ({100*count/len(split_labels):.2f}%)")

        return {
            'X_train': X_train,
            'X_val': X_val,
            'X_test': X_test,
            'y_train': y_train,
            'y_val': y_val,
            'y_test': y_test
        }

    def oversample_minority_classes(self, X: np.ndarray, y: np.ndarray,
                                     critical_factor: int = 4,
                                     warning_factor: int = 2,
                                     random_state: int = 42) -> tuple:
        """
        Oversample minority classes (Critical and Warning) in training set.

        Instead of extreme class weighting (41× for Critical), this method
        physically replicates minority samples to balance the distribution
        without making rare classes artificially dominant.

        Args:
            X: Training features
            y: Training labels
            critical_factor: How many times to replicate Critical samples (default: 4)
            warning_factor: How many times to replicate Warning samples (default: 2)
            random_state: Random seed for reproducibility

        Returns:
            Tuple of (X_resampled, y_resampled)
        """
        np.random.seed(random_state)

        print(f"\n=== Controlled Oversampling ===")
        print(f"Original class distribution:")
        unique, counts = np.unique(y, return_counts=True)
        for label, count in zip(unique, counts):
            class_name = ['Safe', 'Warning', 'Critical'][label]
            print(f"  {class_name} (label={label}): {count} samples ({100*count/len(y):.2f}%)")

        # Separate classes
        safe_mask = (y == 0)
        warning_mask = (y == 1)
        critical_mask = (y == 2)

        X_safe = X[safe_mask]
        y_safe = y[safe_mask]

        X_warning = X[warning_mask]
        y_warning = y[warning_mask]

        X_critical = X[critical_mask]
        y_critical = y[critical_mask]

        # Convert factors to integers to ensure compatibility with np.tile
        warning_factor = int(warning_factor)
        critical_factor = int(critical_factor)

        # Replicate Warning samples
        if len(X_warning) > 0 and warning_factor > 1:
            X_warning_replicated = np.tile(X_warning, (warning_factor, 1))
            y_warning_replicated = np.tile(y_warning, warning_factor)
            print(f"\nWarning: {len(X_warning)} → {len(X_warning_replicated)} samples ({warning_factor}× replication)")
        else:
            X_warning_replicated = X_warning
            y_warning_replicated = y_warning

        # Replicate Critical samples
        if len(X_critical) > 0 and critical_factor > 1:
            X_critical_replicated = np.tile(X_critical, (critical_factor, 1))
            y_critical_replicated = np.tile(y_critical, critical_factor)
            print(f"Critical: {len(X_critical)} → {len(X_critical_replicated)} samples ({critical_factor}× replication)")
        else:
            X_critical_replicated = X_critical
            y_critical_replicated = y_critical

        # Combine all classes
        X_resampled = np.vstack([X_safe, X_warning_replicated, X_critical_replicated])
        y_resampled = np.concatenate([y_safe, y_warning_replicated, y_critical_replicated])

        # Shuffle to mix classes
        shuffle_idx = np.random.permutation(len(X_resampled))
        X_resampled = X_resampled[shuffle_idx]
        y_resampled = y_resampled[shuffle_idx]

        print(f"\nResampled class distribution:")
        unique, counts = np.unique(y_resampled, return_counts=True)
        for label, count in zip(unique, counts):
            class_name = ['Safe', 'Warning', 'Critical'][label]
            print(f"  {class_name} (label={label}): {count} samples ({100*count/len(y_resampled):.2f}%)")

        print(f"\nTotal samples: {len(y)} → {len(y_resampled)} (+{len(y_resampled)-len(y)} from oversampling)")

        return X_resampled, y_resampled

    def augment_data(self, X: np.ndarray, y: np.ndarray,
                    feature_names: list,
                    augmentation_factor: float = 0.3,
                    velocity_noise: float = 0.05,
                    distance_noise: float = 0.03,
                    random_state: int = 42) -> tuple:
        """
        Apply physics-aware data augmentation to training samples

        Applies domain-specific augmentation techniques:
        - Time jittering: ±5% noise on velocity features
        - Distance perturbation: ±3% on distance features

        Args:
            X: Training features (numpy array)
            y: Training labels
            feature_names: List of feature names to identify velocity/distance features
            augmentation_factor: Fraction of samples to augment (0.0 to 1.0)
            velocity_noise: Noise level for velocity features (default: ±5%)
            distance_noise: Noise level for distance features (default: ±3%)
            random_state: Random seed for reproducibility

        Returns:
            Tuple of (X_augmented, y_augmented) with original + augmented samples
        """
        np.random.seed(random_state)

        print(f"\n=== Physics-Aware Data Augmentation ===")
        print(f"Original samples: {len(X)}")
        print(f"Augmentation factor: {augmentation_factor:.1%}")
        print(f"Time jittering (velocities): ±{velocity_noise:.1%}")
        print(f"Distance perturbation: ±{distance_noise:.1%}")

        # Calculate number of augmented samples to create
        n_augmented = int(len(X) * augmentation_factor)

        if n_augmented == 0:
            print("No augmentation applied (factor too low)")
            return X, y

        # Identify velocity and distance feature indices
        velocity_indices = []
        distance_indices = []

        for i, name in enumerate(feature_names):
            name_lower = name.lower()
            if 'vel' in name_lower or 'velocity' in name_lower or 'rate' in name_lower:
                velocity_indices.append(i)
            elif 'dist' in name_lower or 'distance' in name_lower or 'ttc' in name_lower:
                distance_indices.append(i)

        print(f"\nIdentified {len(velocity_indices)} velocity features")
        print(f"Identified {len(distance_indices)} distance features")

        # Randomly select samples to augment
        augment_indices = np.random.choice(len(X), size=n_augmented, replace=True)

        # Create augmented samples
        X_to_augment = X[augment_indices].copy()
        y_to_augment = y[augment_indices]

        # Apply velocity noise (±5% multiplicative noise)
        if len(velocity_indices) > 0:
            for idx in velocity_indices:
                # Multiplicative noise: value * (1 + noise)
                noise = np.random.uniform(-velocity_noise, velocity_noise, size=n_augmented)
                X_to_augment[:, idx] *= (1.0 + noise)

        # Apply distance noise (±3% multiplicative noise)
        if len(distance_indices) > 0:
            for idx in distance_indices:
                # Multiplicative noise: value * (1 + noise)
                noise = np.random.uniform(-distance_noise, distance_noise, size=n_augmented)
                X_to_augment[:, idx] *= (1.0 + noise)
                # Ensure distances remain non-negative
                X_to_augment[:, idx] = np.maximum(X_to_augment[:, idx], 0.0)

        # Combine original and augmented data
        X_combined = np.vstack([X, X_to_augment])
        y_combined = np.concatenate([y, y_to_augment])

        # Shuffle to mix original and augmented samples
        shuffle_idx = np.random.permutation(len(X_combined))
        X_combined = X_combined[shuffle_idx]
        y_combined = y_combined[shuffle_idx]

        print(f"\nAugmented samples created: {n_augmented}")
        print(f"Total samples after augmentation: {len(X_combined)}")

        # Show class distribution
        print(f"\nClass distribution after augmentation:")
        unique, counts = np.unique(y_combined, return_counts=True)
        for label, count in zip(unique, counts):
            class_name = ['Safe', 'Warning', 'Critical'][label]
            print(f"  {class_name} (label={label}): {count} samples ({100*count/len(y_combined):.2f}%)")

        return X_combined, y_combined

    def create_splits(self, X: pd.DataFrame, y: np.ndarray,
                     scenario_labels: np.ndarray = None,
                     test_size: float = 0.1, val_size: float = 0.1,
                     random_state: int = 42) -> dict:
        """
        Create train/val/test splits (DEPRECATED - use create_scenario_based_splits)

        Args:
            X: Features
            y: Labels
            scenario_labels: Scenario identifier for each sample (for stratified split)
            test_size: Fraction of data for testing
            val_size: Fraction of training data for validation
            random_state: Random seed

        Returns:
            Dictionary with train/val/test splits
        """
        # First split: train+val vs test
        X_trainval, X_test, y_trainval, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        # Second split: train vs val
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_trainval, y_trainval, test_size=val_size_adjusted,
            random_state=random_state, stratify=y_trainval
        )

        print(f"\n=== Data Splits ===")
        print(f"Train: {len(X_train)} samples ({100*len(X_train)/len(X):.1f}%)")
        print(f"Val:   {len(X_val)} samples ({100*len(X_val)/len(X):.1f}%)")
        print(f"Test:  {len(X_test)} samples ({100*len(X_test)/len(X):.1f}%)")

        # Check class distribution
        for split_name, split_labels in [('Train', y_train), ('Val', y_val), ('Test', y_test)]:
            unique, counts = np.unique(split_labels, return_counts=True)
            print(f"\n{split_name} class distribution:")
            for label, count in zip(unique, counts):
                print(f"  Class {label}: {count} ({100*count/len(split_labels):.2f}%)")

        return {
            'X_train': X_train,
            'X_val': X_val,
            'X_test': X_test,
            'y_train': y_train,
            'y_val': y_val,
            'y_test': y_test
        }

    def preprocess_and_split(self, features_df: pd.DataFrame, labels: np.ndarray,
                            test_size: float = 0.1, val_size: float = 0.1,
                            random_state: int = 42,
                            scenario_based: bool = True,
                            train_scenarios: list = None,
                            val_scenarios: list = None,
                            test_scenarios: list = None,
                            oversample: bool = False,
                            critical_factor: int = 4,
                            warning_factor: int = 2,
                            augment: bool = False,
                            augmentation_factor: float = 0.3,
                            velocity_noise: float = 0.05,
                            distance_noise: float = 0.03) -> dict:
        """
        Complete preprocessing pipeline

        Args:
            features_df: DataFrame with features (must include 'scenario' column if scenario_based=True)
            labels: Array of labels
            test_size: Fraction for test set (ignored if scenario_based=True)
            val_size: Fraction for validation set (ignored if scenario_based=True)
            random_state: Random seed (ignored if scenario_based=True)
            scenario_based: If True, use scenario-based splitting (prevents data leakage)
            train_scenarios: List of scenario names for training (required if scenario_based=True)
            val_scenarios: List of scenario names for validation (required if scenario_based=True)
            test_scenarios: List of scenario names for testing (required if scenario_based=True)
            oversample: If True, oversample minority classes in training set only
            critical_factor: Replication factor for Critical class (default: 4)
            warning_factor: Replication factor for Warning class (default: 2)
            augment: If True, apply data augmentation to training set
            augmentation_factor: Fraction of training samples to augment (default: 0.3)
            velocity_noise: Noise level for velocity features (default: ±5%)
            distance_noise: Noise level for distance features (default: ±3%)

        Returns:
            Dictionary with preprocessed train/val/test splits
        """
        # Save scenario labels before removing metadata
        scenario_labels = features_df['scenario'].values if 'scenario' in features_df.columns else None

        # 1. Handle missing values
        features_df = self.handle_missing_values(features_df)

        # 2. Remove metadata columns (but keep scenario temporarily if needed)
        if scenario_based and scenario_labels is not None:
            # Keep scenario column for splitting
            features_df_with_scenario = features_df.copy()

        features_df = self.remove_metadata_columns(features_df)

        # 3. Store feature names
        self.feature_names = features_df.columns.tolist()
        print(f"\nFinal feature count: {len(self.feature_names)}")

        # 4. Create splits
        if scenario_based:
            if scenario_labels is None:
                raise ValueError("scenario_based=True requires 'scenario' column in features_df")
            if train_scenarios is None or val_scenarios is None or test_scenarios is None:
                raise ValueError("scenario_based=True requires train_scenarios, val_scenarios, and test_scenarios")

            splits = self.create_scenario_based_splits(
                features_df, labels, scenario_labels,
                train_scenarios, val_scenarios, test_scenarios
            )
        else:
            splits = self.create_splits(features_df, labels, scenario_labels,
                                        test_size, val_size, random_state)

        # 5. Oversample minority classes (training set only)
        if oversample:
            X_train_os, y_train_os = self.oversample_minority_classes(
                splits['X_train'], splits['y_train'],
                critical_factor=critical_factor,
                warning_factor=warning_factor,
                random_state=random_state
            )
        else:
            X_train_os = splits['X_train']
            y_train_os = splits['y_train']

        # 6. Apply data augmentation (training set only, after oversampling)
        if augment:
            X_train_aug, y_train_aug = self.augment_data(
                X_train_os, y_train_os,
                feature_names=self.feature_names,
                augmentation_factor=augmentation_factor,
                velocity_noise=velocity_noise,
                distance_noise=distance_noise,
                random_state=random_state
            )
        else:
            X_train_aug = X_train_os
            y_train_aug = y_train_os

        # 7. Normalize features (fit on train, transform all)
        X_train_scaled = self.normalize_features(pd.DataFrame(X_train_aug,
                                                              columns=self.feature_names),
                                                 fit=True)
        X_val_scaled = self.normalize_features(pd.DataFrame(splits['X_val'],
                                                            columns=self.feature_names),
                                               fit=False)
        X_test_scaled = self.normalize_features(pd.DataFrame(splits['X_test'],
                                                             columns=self.feature_names),
                                                fit=False)

        return {
            'X_train': X_train_scaled,
            'X_val': X_val_scaled,
            'X_test': X_test_scaled,
            'y_train': y_train_aug,  # Use augmented/d labels if applied
            'y_val': splits['y_val'],
            'y_test': splits['y_test'],
            'feature_names': self.feature_names
        }

    def save_scaler(self, filepath: str):
        """Save fitted scaler"""
        joblib.dump(self.scaler, filepath)
        print(f"Saved scaler to {filepath}")

    def load_scaler(self, filepath: str):
        """Load fitted scaler"""
        self.scaler = joblib.load(filepath)
        print(f"Loaded scaler from {filepath}")