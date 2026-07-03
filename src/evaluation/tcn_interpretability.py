import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

class TCNInterpreter:
    """Interpretability tools for TCN"""

    def __init__(self, model, device='cuda'):
        self.model = model.to(device)
        self.device = device
        self.model.eval()

    def compute_saliency(self, sequence, target_class=None):
        """
        Compute gradient-based saliency map

        Args:
            sequence: (sequence_length, n_features) numpy array
            target_class: Class to compute gradients for (None = predicted class)

        Returns:
            saliency: (sequence_length, n_features) gradient magnitudes
        """
        # Prepare input
        sequence_tensor = torch.FloatTensor(sequence).unsqueeze(0).to(self.device)
        sequence_tensor.requires_grad = True

        # Forward pass
        logits = self.model(sequence_tensor)

        # Select target class
        if target_class is None:
            target_class = logits.argmax(dim=1).item()

        # Backward pass
        self.model.zero_grad()
        target_score = logits[0, target_class]
        target_score.backward()

        # Get gradients
        gradients = sequence_tensor.grad.data.cpu().numpy()[0]

        # Compute saliency (absolute value of gradients)
        saliency = np.abs(gradients)

        return saliency, target_class

    def plot_saliency_heatmap(self, sequence, feature_names,
                              target_class=None, save_path=None):
        """Plot saliency heatmap (time x features)"""
        saliency, pred_class = self.compute_saliency(sequence, target_class)

        plt.figure(figsize=(14, 8))
        sns.heatmap(
            saliency.T,
            xticklabels=[f't-{9-i}' for i in range(10)],
            yticklabels=feature_names,
            cmap='hot',
            cbar_kws={'label': 'Saliency (Importance)'}
        )
        plt.xlabel('Time Step (past → present)')
        plt.ylabel('Feature')
        plt.title(f'Temporal Saliency Map (Predicted: {["Safe", "Warning", "Critical"][pred_class]})')

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def analyze_temporal_attention(self, dataset, n_samples=100):
        """
        Analyze which timesteps are most important across multiple samples

        Returns:
            temporal_importance: (sequence_length,) average saliency per timestep
        """
        temporal_saliency = []

        for i in range(min(n_samples, len(dataset))):
            sequence, label = dataset[i]
            sequence = sequence.numpy()

            saliency, _ = self.compute_saliency(sequence)

            # Average across features for each timestep
            timestep_saliency = saliency.mean(axis=1)
            temporal_saliency.append(timestep_saliency)

        # Average across all samples
        avg_temporal_saliency = np.mean(temporal_saliency, axis=0)

        return avg_temporal_saliency

    def plot_temporal_attention(self, avg_saliency, save_path=None):
        """Plot average temporal attention"""
        plt.figure(figsize=(10, 6))
        timesteps = [f't-{9-i}' for i in range(len(avg_saliency))]
        plt.bar(timesteps, avg_saliency, color='steelblue', alpha=0.7)
        plt.xlabel('Time Step')
        plt.ylabel('Average Saliency')
        plt.title('Temporal Attention: Which Past Moments Matter Most?')
        plt.grid(True, alpha=0.3, axis='y')

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def compute_feature_importance(self, dataset, feature_names, n_samples=None):
        """
        Compute aggregated feature importance across the entire dataset.

        Similar to Random Forest feature importance, this aggregates gradient-based
        saliency across all samples to identify the most influential features.

        Args:
            dataset: TCNSequenceDataset with test samples
            feature_names: List of feature names
            n_samples: Number of samples to analyze (None = all samples)

        Returns:
            importance_dict: Dictionary mapping feature_name -> importance score
            importance_array: (n_features,) array of importance scores
        """
        n_samples = n_samples or len(dataset)
        n_features = len(feature_names)

        # Accumulate saliency across all samples
        feature_saliency = np.zeros(n_features)

        print(f"\nComputing feature importance across {n_samples} samples...")

        for i in range(min(n_samples, len(dataset))):
            sequence, label = dataset[i]
            sequence = sequence.numpy()

            # Compute saliency for this sample
            saliency, _ = self.compute_saliency(sequence)

            # Average saliency across time for each feature
            # (sequence_length, n_features) -> (n_features,)
            feature_saliency += saliency.mean(axis=0)

        # Normalize by number of samples
        feature_saliency /= n_samples

        # Create importance dictionary
        importance_dict = {
            name: importance
            for name, importance in zip(feature_names, feature_saliency)
        }

        return importance_dict, feature_saliency

    def compute_per_class_feature_importance(self, dataset, feature_names,
                                            class_names=['Safe', 'Warning', 'Critical'],
                                            n_samples=None):
        """
        Compute feature importance separately for each safety class.

        This reveals which features are most important for predicting each specific
        safety state (Safe vs Warning vs Critical).

        Args:
            dataset: TCNSequenceDataset with test samples
            feature_names: List of feature names
            class_names: List of class names
            n_samples: Number of samples to analyze (None = all samples)

        Returns:
            per_class_importance: Dict[class_name -> Dict[feature_name -> importance]]
            per_class_arrays: Dict[class_name -> importance_array]
        """
        n_samples = n_samples or len(dataset)
        n_features = len(feature_names)
        n_classes = len(class_names)

        # Accumulate saliency per class
        class_saliency = {class_name: np.zeros(n_features) for class_name in class_names}
        class_counts = {class_name: 0 for class_name in class_names}

        print(f"\nComputing per-class feature importance across {n_samples} samples...")

        for i in range(min(n_samples, len(dataset))):
            sequence, label = dataset[i]
            sequence = sequence.numpy()
            label_idx = int(label.item())

            if label_idx >= len(class_names):
                continue

            class_name = class_names[label_idx]

            # Compute saliency for the true class
            saliency, _ = self.compute_saliency(sequence, target_class=label_idx)

            # Average saliency across time for each feature
            class_saliency[class_name] += saliency.mean(axis=0)
            class_counts[class_name] += 1

        # Normalize by class counts
        per_class_importance = {}
        per_class_arrays = {}

        for class_name in class_names:
            if class_counts[class_name] > 0:
                importance_array = class_saliency[class_name] / class_counts[class_name]
            else:
                importance_array = class_saliency[class_name]

            per_class_importance[class_name] = {
                name: importance
                for name, importance in zip(feature_names, importance_array)
            }
            per_class_arrays[class_name] = importance_array

            print(f"  {class_name}: {class_counts[class_name]} samples")

        return per_class_importance, per_class_arrays

    def get_top_features(self, importance_dict, top_n=20):
        """
        Get top N most important features.

        Args:
            importance_dict: Dictionary mapping feature_name -> importance
            top_n: Number of top features to return

        Returns:
            List of (feature_name, importance) tuples, sorted by importance
        """
        sorted_features = sorted(
            importance_dict.items(),
            key=lambda x: x[1],
            reverse=True
        )
        return sorted_features[:top_n]

    def plot_feature_importance(self, importance_dict, top_n=20,
                               title='TCN Feature Importance',
                               save_path=None):
        """
        Plot feature importance ranking (similar to Random Forest).

        Args:
            importance_dict: Dictionary mapping feature_name -> importance
            top_n: Number of top features to plot
            title: Plot title
            save_path: Path to save figure
        """
        # Get top N features
        top_features = self.get_top_features(importance_dict, top_n)
        features, importances = zip(*top_features)

        # Plot
        plt.figure(figsize=(10, 8))
        plt.barh(range(len(features)), importances, color='steelblue', alpha=0.7)
        plt.yticks(range(len(features)), features)
        plt.xlabel('Importance (Average Gradient Magnitude)')
        plt.ylabel('Feature')
        plt.title(title)
        plt.gca().invert_yaxis()
        plt.grid(True, alpha=0.3, axis='x')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved feature importance plot to {save_path}")

        plt.show()

    def plot_per_class_feature_importance(self, per_class_importance,
                                         class_names=['Safe', 'Warning', 'Critical'],
                                         top_n=15,
                                         save_path=None):
        """
        Plot feature importance for each class side-by-side.

        Args:
            per_class_importance: Dict[class_name -> Dict[feature_name -> importance]]
            class_names: List of class names
            top_n: Number of top features per class
            save_path: Path to save figure
        """
        fig, axes = plt.subplots(1, len(class_names), figsize=(18, 8))

        if len(class_names) == 1:
            axes = [axes]

        for idx, class_name in enumerate(class_names):
            if class_name not in per_class_importance:
                continue

            # Get top features for this class
            top_features = self.get_top_features(per_class_importance[class_name], top_n)
            features, importances = zip(*top_features)

            # Plot
            axes[idx].barh(range(len(features)), importances,
                          color=['#2ecc71', '#f39c12', '#e74c3c'][idx],
                          alpha=0.7)
            axes[idx].set_yticks(range(len(features)))
            axes[idx].set_yticklabels(features)
            axes[idx].set_xlabel('Importance')
            axes[idx].set_title(f'{class_name} Class')
            axes[idx].invert_yaxis()
            axes[idx].grid(True, alpha=0.3, axis='x')

        plt.suptitle('Per-Class Feature Importance Ranking', fontsize=14, y=1.02)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved per-class feature importance plot to {save_path}")

        plt.show()

    def compare_with_random_forest(self, tcn_importance, rf_importance,
                                  top_n=20, save_path=None):
        """
        Compare TCN feature importance with Random Forest feature importance.

        Args:
            tcn_importance: Dict[feature_name -> importance] from TCN
            rf_importance: Dict[feature_name -> importance] from Random Forest
            top_n: Number of top features to compare
            save_path: Path to save figure
        """
        # Get common features
        common_features = set(tcn_importance.keys()) & set(rf_importance.keys())

        # Get top features from each model
        tcn_top = self.get_top_features(tcn_importance, top_n)
        rf_top = self.get_top_features(rf_importance, top_n)

        # Get union of top features from both models
        all_top_features = set([f for f, _ in tcn_top] + [f for f, _ in rf_top])

        # Prepare data for comparison
        features = sorted(all_top_features,
                         key=lambda f: tcn_importance.get(f, 0),
                         reverse=True)[:top_n]

        tcn_values = [tcn_importance.get(f, 0) for f in features]
        rf_values = [rf_importance.get(f, 0) for f in features]

        # Normalize to [0, 1] for comparison
        tcn_max = max(tcn_values) if tcn_values else 1
        rf_max = max(rf_values) if rf_values else 1
        tcn_normalized = [v / tcn_max for v in tcn_values]
        rf_normalized = [v / rf_max for v in rf_values]

        # Plot side-by-side comparison
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

        # TCN importance
        ax1.barh(range(len(features)), tcn_normalized, color='steelblue', alpha=0.7)
        ax1.set_yticks(range(len(features)))
        ax1.set_yticklabels(features)
        ax1.set_xlabel('Normalized Importance')
        ax1.set_title('TCN (Gradient-Based Saliency)')
        ax1.invert_yaxis()
        ax1.grid(True, alpha=0.3, axis='x')

        # Random Forest importance
        ax2.barh(range(len(features)), rf_normalized, color='forestgreen', alpha=0.7)
        ax2.set_yticks(range(len(features)))
        ax2.set_yticklabels(features)
        ax2.set_xlabel('Normalized Importance')
        ax2.set_title('Random Forest (Gini Importance)')
        ax2.invert_yaxis()
        ax2.grid(True, alpha=0.3, axis='x')

        plt.suptitle('Feature Importance Comparison: TCN vs Random Forest',
                    fontsize=14, y=1.02)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved comparison plot to {save_path}")

        plt.show()

        # Print agreement statistics
        print("\n" + "="*70)
        print("Feature Importance Agreement Analysis")
        print("="*70)

        tcn_top_features = set([f for f, _ in tcn_top])
        rf_top_features = set([f for f, _ in rf_top])

        agreement = len(tcn_top_features & rf_top_features)
        print(f"\nTop-{top_n} overlap: {agreement}/{top_n} features ({100*agreement/top_n:.1f}%)")
        print(f"\nFeatures important in both models:")
        for feature in sorted(tcn_top_features & rf_top_features):
            print(f"  - {feature}")

        print(f"\nFeatures unique to TCN (top-{top_n}):")
        for feature in sorted(tcn_top_features - rf_top_features):
            print(f"  - {feature}")

        print(f"\nFeatures unique to Random Forest (top-{top_n}):")
        for feature in sorted(rf_top_features - tcn_top_features):
            print(f"  - {feature}")
