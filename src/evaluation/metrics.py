import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, precision_recall_fscore_support,
    accuracy_score
)

class SafetyEvaluator:
    """Evaluation metrics and visualization for safety models"""

    def __init__(self, class_names=['Safe', 'Warning', 'Critical']):
        self.class_names = class_names

    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray,
                y_proba: np.ndarray = None, set_name: str = "Test") -> dict:
        """
        Comprehensive evaluation

        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Prediction probabilities (optional)
            set_name: Name of the dataset (e.g., "Test", "Validation")

        Returns:
            Dictionary with evaluation metrics
        """
        results = {}

        print(f"\n{'='*60}")
        print(f"  Evaluation Results - {set_name} Set")
        print(f"{'='*60}")

        # 1. Overall accuracy
        accuracy = accuracy_score(y_true, y_pred)
        results['accuracy'] = accuracy
        print(f"\nOverall Accuracy: {accuracy:.4f}")

        # 2. Classification report
        # Explicitly specify labels to handle cases where test set doesn't have all classes
        all_labels = list(range(len(self.class_names)))
        report = classification_report(
            y_true, y_pred,
            labels=all_labels,
            target_names=self.class_names,
            output_dict=True,
            zero_division=0
        )
        results['classification_report'] = report

        print(f"\n{'-'*60}")
        print("Classification Report:")
        print(f"{'-'*60}")
        print(classification_report(y_true, y_pred,
                                   labels=all_labels,
                                   target_names=self.class_names,
                                   zero_division=0))

        # 3. Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        results['confusion_matrix'] = cm

        # 4. Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average=None, zero_division=0
        )
        results['per_class'] = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'support': support
        }

        # 5. Weighted metrics
        results['weighted_f1'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        results['macro_f1'] = f1_score(y_true, y_pred, average='macro', zero_division=0)

        print(f"\nWeighted F1 Score: {results['weighted_f1']:.4f}")
        print(f"Macro F1 Score: {results['macro_f1']:.4f}")

        # 6. Miss rates for critical classes
        print(f"\n{'-'*60}")
        print("Miss Rates (False Negative Rate):")
        print(f"{'-'*60}")
        for class_idx, class_name in enumerate(self.class_names):
            if class_idx < len(recall):
                miss_rate = 1 - recall[class_idx]
                results[f'miss_rate_{class_name.lower()}'] = miss_rate
                print(f"{class_name:12s}: {miss_rate:.4f} ({miss_rate*100:.2f}%)")

        return results

    def plot_confusion_matrix(self, cm: np.ndarray,
                             normalize: bool = False,
                             save_path: str = None):
        """
        Plot confusion matrix heatmap with safety-colored diagonal
        (Safe=green, Warning=yellow, Critical=red for true positives)

        Args:
            cm: Confusion matrix
            normalize: Whether to normalize by true labels
            save_path: Path to save figure
        """
        if normalize:
            cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            cm_display = cm_normalized
            fmt = '.2f'
            title = 'Normalized Confusion Matrix'
        else:
            cm_display = cm
            fmt = 'd'
            title = 'Confusion Matrix'

        # Create figure with custom coloring for diagonal elements
        fig, ax = plt.subplots(figsize=(8, 6))

        # Define colors for true positives: Safe=green, Warning=yellow, Critical=red
        tp_colors = ['#90EE90', '#FFD700', '#FF6B6B']  # Light green, gold, light red

        # Create a custom colormap for the background (blues for off-diagonal)
        from matplotlib.colors import LinearSegmentedColormap
        blues = plt.cm.Blues(np.linspace(0.2, 0.9, 256))

        # Plot the heatmap without annotations first
        im = ax.imshow(cm_display, cmap='Blues', aspect='auto')

        # Overlay colored rectangles on diagonal elements
        for i in range(min(len(cm), len(tp_colors))):
            # Create a rectangle for the diagonal cell
            rect = plt.Rectangle((i - 0.5, i - 0.5), 1, 1,
                                facecolor=tp_colors[i],
                                edgecolor='black',
                                linewidth=2)
            ax.add_patch(rect)

        # Add text annotations
        for i in range(cm_display.shape[0]):
            for j in range(cm_display.shape[1]):
                value = cm_display[i, j]
                if fmt == 'd':
                    text = f'{int(value)}'
                else:
                    text = f'{value:.2f}'

                # Make diagonal text bold and larger
                if i == j:
                    ax.text(j, i, text, ha='center', va='center',
                           fontsize=14, fontweight='bold', color='black')
                else:
                    ax.text(j, i, text, ha='center', va='center',
                           fontsize=12, color='black')

        # Set tick labels
        ax.set_xticks(np.arange(len(self.class_names)))
        ax.set_yticks(np.arange(len(self.class_names)))
        ax.set_xticklabels(self.class_names, fontsize=11)
        ax.set_yticklabels(self.class_names, fontsize=11)

        # Labels and title
        ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
        ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold', pad=15)

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Count' if not normalize else 'Proportion', fontsize=11)

        # Add legend for diagonal colors
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=tp_colors[0], edgecolor='black', label='Safe (TP)'),
            Patch(facecolor=tp_colors[1], edgecolor='black', label='Warning (TP)'),
            Patch(facecolor=tp_colors[2], edgecolor='black', label='Critical (TP)')
        ]
        ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.15, 1),
                 frameon=True, fontsize=10)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved confusion matrix to {save_path}")

        # plt.show()

    def compare_train_val_performance(self, train_results: dict, val_results: dict):
        """
        Compare training and validation performance to detect overfitting

        Args:
            train_results: Results dictionary from training set evaluation
            val_results: Results dictionary from validation set evaluation
        """
        print(f"\n{'='*60}")
        print("  Overfitting Analysis: Train vs Validation")
        print(f"{'='*60}")

        train_acc = train_results['accuracy']
        val_acc = val_results['accuracy']
        acc_gap = train_acc - val_acc

        print(f"\nAccuracy:")
        print(f"  Training:   {train_acc:.4f} ({train_acc*100:.2f}%)")
        print(f"  Validation: {val_acc:.4f} ({val_acc*100:.2f}%)")
        print(f"  Gap:        {acc_gap:.4f} ({acc_gap*100:.2f}%)")

        if acc_gap > 0.10:
            print(f"  ⚠️  WARNING: Significant overfitting detected (gap > 10%)")
        elif acc_gap > 0.05:
            print(f"  ⚠️  CAUTION: Moderate overfitting (gap > 5%)")
        else:
            print(f"  ✓  Good generalization (gap ≤ 5%)")

        # Compare F1 scores
        train_f1 = train_results['weighted_f1']
        val_f1 = val_results['weighted_f1']
        f1_gap = train_f1 - val_f1

        print(f"\nWeighted F1 Score:")
        print(f"  Training:   {train_f1:.4f}")
        print(f"  Validation: {val_f1:.4f}")
        print(f"  Gap:        {f1_gap:.4f}")

        # Per-class comparison
        print(f"\n{'-'*60}")
        print("Per-Class F1 Comparison:")
        print(f"{'-'*60}")
        print(f"{'Class':<12} {'Train F1':<12} {'Val F1':<12} {'Gap':<12}")
        print(f"{'-'*60}")

        for i, class_name in enumerate(self.class_names):
            # Handle cases where validation set doesn't contain all classes
            train_class_f1 = train_results['per_class']['f1'][i] if i < len(train_results['per_class']['f1']) else 0.0
            val_class_f1 = val_results['per_class']['f1'][i] if i < len(val_results['per_class']['f1']) else 0.0
            class_gap = train_class_f1 - val_class_f1

            # Add status indicator if class is missing in validation set
            status = " (missing in val)" if i >= len(val_results['per_class']['f1']) else ""
            print(f"{class_name:<12} {train_class_f1:<12.4f} {val_class_f1:<12.4f} {class_gap:<12.4f}{status}")

        print(f"{'='*60}\n")

    def plot_feature_importance(self, importance_dict: dict,
                               top_n: int = 20,
                               save_path: str = None):
        """
        Plot top N feature importances

        Args:
            importance_dict: Dictionary mapping feature -> importance
            top_n: Number of top features to plot
            save_path: Path to save figure
        """
        # Sort and get top N
        sorted_items = sorted(
            importance_dict.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_n]

        features, importances = zip(*sorted_items)

        # Plot
        plt.figure(figsize=(10, 8))
        plt.barh(range(len(features)), importances, color='steelblue')
        plt.yticks(range(len(features)), features)
        plt.xlabel('Importance')
        plt.title(f'Top {top_n} Feature Importances')
        plt.gca().invert_yaxis()
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved feature importance plot to {save_path}")

        # plt.show()

    def plot_class_distribution(self, y: np.ndarray,
                               title: str = "Class Distribution",
                               save_path: str = None):
        """
        Plot class distribution

        Args:
            y: Labels
            title: Plot title
            save_path: Path to save figure
        """
        unique, counts = np.unique(y, return_counts=True)

        # Map indices to class names safely
        class_labels = []
        for idx in unique:
            if 0 <= idx < len(self.class_names):
                class_labels.append(self.class_names[int(idx)])
            else:
                class_labels.append(f'Class_{int(idx)}')

        plt.figure(figsize=(8, 6))
        plt.bar(class_labels, counts, color='steelblue')
        plt.xlabel('Class')
        plt.ylabel('Count')
        plt.title(title)

        # Add count labels on bars
        for i, count in enumerate(counts):
            plt.text(i, count, f'{count}\n({100*count/len(y):.1f}%)',
                    ha='center', va='bottom')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved class distribution to {save_path}")

        # plt.show()