"""
Train Temporal Convolutional Network (TCN) for Safety Prediction

This script:
1. Loads windowed features from Random Forest feature extraction
2. Creates temporal sequences with 0.5s prediction horizon
3. Trains TCN with weighted loss and early stopping
4. Evaluates on test set
5. Saves model and results
"""

import numpy as np
import pandas as pd
import torch
from sklearn.utils.class_weight import compute_class_weight
from pathlib import Path

from src.data.sequence_dataset import TCNSequenceDataset
from src.data.tcn_augmentation import AugmentedTCNDataset, create_augmentation_pipeline
from src.models.tcn import create_tcn_model
from src.models.tcn_trainer import TCNTrainer
from src.evaluation.metrics import SafetyEvaluator
from src.evaluation.tcn_interpretability import TCNInterpreter
from src.data.lihra_loader import LiHRALoader
from src.data.feature_extractor import SlidingWindowFeatureExtractor

# Configuration
RANDOM_STATE = 42
BATCH_SIZE = 8#16
MAX_EPOCHS = 100
LEARNING_RATE = 0.007#0.005
SEQUENCE_LENGTH = 10  # 10 windows = 5 seconds (2 windows/sec with 50% overlap)
PREDICTION_HORIZON = 1  # 1 window = 0.5 seconds (2 windows/sec with 50% overlap)
N_CHANNELS = 64#32 
DROPOUT = 0.3

# Data Augmentation Configuration (Improved for time-series)
AUGMENT_DATA = True  # Set to True to enable augmentation
NOISE_STD = 0.01  # 2% Gaussian noise on sensor features only
NOISE_PROB = 0.2  # 30% chance of applying noise
FD_PROB = 0.1 # 10% feature dropout on sensor features only
FD_APPLY_PROB = 0.05 #0.2 # 20% chance of applying feature dropout
AUGMENT_CLASSES = [1, 2]  # Warning and Critical only (not Safe)

# Set random seeds
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)
if torch.cuda.is_available():
    torch.cuda.manual_seed(RANDOM_STATE)

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\nUsing device: {device}")
if device.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")

def main():
    print("\n" + "="*80)
    print("TCN Training Pipeline for Safety Prediction")
    print("="*80)

    # ========== Step 1: Load Windowed Features ==========
    print("\n" + "="*80)
    print("STEP 1: Loading Windowed Features")
    print("="*80)

    # These are the features extracted by FeatureExtractor (from Random Forest)
    # Assume they are saved in a standardized format

    print("Loading feature data...")
    # Example: Load from saved files
    # splits = np.load('data/processed/rf_splits.npz', allow_pickle=True)
    # For now, assume you have:
    # - X_train, y_train: Training features and labels
    # - X_val, y_val: Validation features and labels
    # - X_test, y_test: Test features and labels
    # - scenario_ids_train, scenario_ids_val, scenario_ids_test: Scenario identifiers

    # Load from your saved data
    

    loader = LiHRALoader(
        data_root='data/lihra',
        cache_dir='data/cache',
        use_dynamic_labeling=True,
        save_thresholds_to='dynamic_thresholds.json'
    )

    print("Loading all scenarios...")
    df = loader.load_all_scenarios(use_cache=False)

    print(f"\nDataset loaded:")
    print(f"  Total samples: {len(df)}")
    print(f"  Features: {df.shape[1]} columns")

    # Extract features
    print("\nExtracting features...")
    extractor = SlidingWindowFeatureExtractor(
        window_size=1.0,
        overlap=0.5,
        fps=30
    )

    features_df, labels = extractor.process_all_scenarios(df)
    
    print(f"Features extracted:")
    print(f"  Feature windows: {len(features_df)}")
    print(f"  Features per window: {len(features_df.columns)}")

    # ========== Step 2: Create Train/Val/Test Splits ==========
    print("\n" + "="*80)
    print("STEP 2: Creating Train/Val/Test Splits (Scenario-Based)")
    print("="*80)

    # Use same scenario-based splitting as Random Forest for fair comparison
    train_scenarios = ['coexistence', 'coexistence_danger', 'collaboration', 'handover']
    val_scenarios = ['collaboration_danger']
    test_scenarios = ['handover_danger']

    # Extract scenario IDs before dropping non-numeric columns
    scenario_ids = features_df['scenario'].values

    # Drop non-numeric columns (scenario, window_center_time)
    feature_columns = features_df.select_dtypes(include=[np.number]).columns
    X = features_df[feature_columns].values
    y = labels

    print(f"Using {len(feature_columns)} numeric features (dropped non-numeric columns)")

    # ========== Data Validation ==========
    print(f"\nData validation:")
    print(f"  NaN values in X: {np.isnan(X).sum()}")
    print(f"  Inf values in X: {np.isinf(X).sum()}")
    print(f"  Min value: {np.nanmin(X):.4f}")
    print(f"  Max value: {np.nanmax(X):.4f}")

    # Check feature statistics
    feature_means = np.nanmean(X, axis=0)
    feature_stds = np.nanstd(X, axis=0)
    print(f"  Feature means: min={np.nanmin(feature_means):.4f}, max={np.nanmax(feature_means):.4f}")
    print(f"  Feature stds: min={np.nanmin(feature_stds):.4f}, max={np.nanmax(feature_stds):.4f}")

    # If NaN/Inf found, handle them
    if np.isnan(X).sum() > 0 or np.isinf(X).sum() > 0:
        print(f"\n  WARNING: Found NaN/Inf values! Replacing with 0...")
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        print(f"  After cleaning - NaN: {np.isnan(X).sum()}, Inf: {np.isinf(X).sum()}")

    # ========== Feature Normalization ==========
    print(f"\nNormalizing features (standardization)...")
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    print(f"  After normalization:")
    print(f"    Mean: {np.mean(X):.6f} (should be ~0)")
    print(f"    Std: {np.std(X):.6f} (should be ~1)")
    print(f"    Min: {np.min(X):.4f}, Max: {np.max(X):.4f}")

    # Create masks for each split based on scenario membership
    train_mask = np.isin(scenario_ids, train_scenarios)
    val_mask = np.isin(scenario_ids, val_scenarios)
    test_mask = np.isin(scenario_ids, test_scenarios)

    # Split data by scenario
    X_train, y_train, sid_train = X[train_mask], y[train_mask], scenario_ids[train_mask]
    X_val, y_val, sid_val = X[val_mask], y[val_mask], scenario_ids[val_mask]
    X_test, y_test, sid_test = X[test_mask], y[test_mask], scenario_ids[test_mask]

    print(f"Scenario-based splits:")
    print(f"  Train scenarios: {train_scenarios}")
    print(f"  Val scenarios:   {val_scenarios}")
    print(f"  Test scenarios:  {test_scenarios}")
    print(f"\nData splits created:")
    print(f"  Train: {len(X_train)} windows")
    print(f"  Val:   {len(X_val)} windows")
    print(f"  Test:  {len(X_test)} windows")

    # Print class distribution
    print(f"\nClass distribution:")
    for split_name, split_labels in [('Train', y_train), ('Val', y_val), ('Test', y_test)]:
        unique, counts = np.unique(split_labels, return_counts=True)
        print(f"  {split_name}:")
        for cls, count in zip(unique, counts):
            cls_name = ['Safe', 'Warning', 'Critical'][cls]
            print(f"    {cls_name}: {count} ({100*count/len(split_labels):.1f}%)")

    # ========== Step 3: Create Sequence Datasets ==========
    print("\n" + "="*80)
    print("STEP 3: Creating Temporal Sequence Datasets")
    print("="*80)

    print(f"Sequence parameters:")
    print(f"  Sequence length: {SEQUENCE_LENGTH} windows (5 seconds)")
    print(f"  Prediction horizon: {PREDICTION_HORIZON} frames (0.5 seconds)")
    print(f"  Stride: 1 (dense sequences)")

    train_dataset = TCNSequenceDataset(
        features=X_train,
        labels=y_train,
        sequence_length=SEQUENCE_LENGTH,
        prediction_horizon_frames=PREDICTION_HORIZON,
        stride=1,
        scenario_ids=sid_train
    )

    val_dataset = TCNSequenceDataset(
        features=X_val,
        labels=y_val,
        sequence_length=SEQUENCE_LENGTH,
        prediction_horizon_frames=PREDICTION_HORIZON,
        stride=1,
        scenario_ids=sid_val
    )

    test_dataset = TCNSequenceDataset(
        features=X_test,
        labels=y_test,
        sequence_length=SEQUENCE_LENGTH,
        prediction_horizon_frames=PREDICTION_HORIZON,
        stride=1,
        scenario_ids=sid_test
    )

    print(f"\nSequence datasets created:")
    print(f"  Train: {len(train_dataset)} sequences")
    print(f"  Val:   {len(val_dataset)} sequences")
    print(f"  Test:  {len(test_dataset)} sequences")

    # ========== Step 3B: Apply Data Augmentation ==========
    print("\n" + "="*80)
    print("STEP 3B: Applying Data Augmentation to Training Set")
    print("="*80)

    if AUGMENT_DATA:
        augmentations = create_augmentation_pipeline(
            noise_std=NOISE_STD,
            noise_prob=NOISE_PROB,
            mask_prob=0.1,
            mask_apply_prob=0.3,
            feature_dropout_prob=FD_PROB,
            feature_dropout_apply_prob=FD_APPLY_PROB
        )
        

        # Get feature names for dynamic sensor detection
        feature_names = feature_columns.tolist()

        train_dataset = AugmentedTCNDataset(
            base_dataset=train_dataset,
            augmentations=augmentations,
            augment_classes=AUGMENT_CLASSES,
            feature_names=feature_names  # Pass feature names for sensor detection
        )

        print(f"\nAugmentation applied to training set!")
        print(f"  Augmented classes: {[['Safe', 'Warning', 'Critical'][c] for c in AUGMENT_CLASSES]}")
    else:
        print("Data augmentation disabled (AUGMENT_DATA=False)")

    # Print class distribution in training sequences
    train_seq_labels = []
    for _, label in train_dataset:
        train_seq_labels.append(label.item())
    train_seq_labels = np.array(train_seq_labels)

    print(f"\nClass distribution in training sequences:")
    unique, counts = np.unique(train_seq_labels, return_counts=True)
    for label, count in zip(unique, counts):
        class_name = ['Safe', 'Warning', 'Critical'][label]
        print(f"  {class_name}: {count} sequences ({100*count/len(train_seq_labels):.1f}%)")

    # Create DataLoaders
    # Note: num_workers=0 to avoid multiprocessing issues with tensor storage
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,  # Shuffle for random batching
        num_workers=0,
        pin_memory=True
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    print(f"\nDataLoaders created:")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    print(f"  Test batches: {len(test_loader)}")

    # ========== Step 4: Compute Class Weights with Asymmetric Safety Weighting ==========
    print("\n" + "="*80)
    print("STEP 4: Computing Class Weights with Asymmetric Safety Focus")
    print("="*80)

    # Get labels from sequences (after temporal shifting)
    sequence_labels = []
    for _, label in train_dataset:
        sequence_labels.append(label.item())
    sequence_labels = np.array(sequence_labels)

    classes = np.unique(sequence_labels)

    # Start with inverse-frequency balanced weights
    base_weights = compute_class_weight(
        class_weight='balanced',
        classes=classes,
        y=sequence_labels
    )
    base_weights_dict = dict(zip(classes, base_weights))

    # Apply asymmetric multipliers for safety-critical application
    # Philosophy: Missing a dangerous situation is MUCH worse than a false alarm
    asymmetric_multipliers = {
        0: 1.6,   # Safe: Keep base weight (false positives are acceptable)
        1: 1.9,   # Warning: Moderate boost (important early alerts)
        2: 2.3    # Critical: Heavy boost (NEVER miss critical situations)
    }

    # Compute final asymmetric weights
    class_weights = [
        base_weights_dict.get(cls, 1.0) * asymmetric_multipliers.get(cls, 1.0)
        for cls in classes
    ]

    print(f"\nAsymmetric safety-focused class weights:")
    print(f"  Strategy: Heavily penalize missing dangerous situations")
    for cls, weight in zip(classes, class_weights):
        cls_name = ['Safe', 'Warning', 'Critical'][cls]
        base = base_weights_dict.get(cls, 1.0)
        mult = asymmetric_multipliers.get(cls, 1.0)
        print(f"  {cls_name} (class {cls}): {weight:.2f} (base: {base:.2f} × {mult:.1f})")

    # ========== Step 5: Create TCN Model ==========
    print("\n" + "="*80)
    print("STEP 5: Creating TCN Model")
    print("="*80)

    n_features = X_train.shape[1]

    model = create_tcn_model(
        n_features=n_features,
        n_classes=3,
        n_channels=N_CHANNELS,
        kernel_size=2,
        num_levels=4,
        dropout=DROPOUT
    )

    # ========== Step 6: Train Model ==========
    print("\n" + "="*80)
    print("STEP 6: Training TCN")
    print("="*80)

    trainer = TCNTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        class_weights=class_weights,
        weight_decay=0.00018,
        learning_rate=LEARNING_RATE,
        device=device,
        checkpoint_dir='results/models',
        log_dir='results/logs/tcn'
    )

    # Train
    trained_model = trainer.train(n_epochs=MAX_EPOCHS)

    # Save training history
    trainer.save_history('results/tcn_training_history.npz')

    # ========== Step 7: Evaluate on Test Set ==========
    print("\n" + "="*80)
    print("STEP 7: Evaluating on Test Set")
    print("="*80)

    trained_model.eval()
    test_preds = []
    test_labels_list = []
    test_probs = []

    with torch.no_grad():
        for sequences, labels in test_loader:
            sequences = sequences.to(device)
            logits = trained_model(sequences)
            probs = torch.softmax(logits, dim=1)
            _, predicted = torch.max(logits, 1)

            test_preds.extend(predicted.cpu().numpy())
            test_labels_list.extend(labels.cpu().numpy())
            test_probs.extend(probs.cpu().numpy())

    test_preds = np.array(test_preds)
    test_labels_list = np.array(test_labels_list)
    test_probs = np.array(test_probs)

    # Evaluate
    evaluator = SafetyEvaluator(class_names=['Safe', 'Warning', 'Critical'])
    results = evaluator.evaluate(test_labels_list, test_preds, test_probs)

    print("\n" + "="*80)
    print("Test Set Results")
    print("="*80)
    print(f"\nOverall Accuracy: {results['weighted_f1']:.4f}")
    print(f"\nClassification Report:")
    print(pd.DataFrame(results['classification_report']).transpose())

    # Plot confusion matrix
    evaluator.plot_confusion_matrix(
        results['confusion_matrix'],
        normalize=False,
        save_path='results/figures/tcn_confusion_matrix.png'
    )

    evaluator.plot_confusion_matrix(
        results['confusion_matrix'],
        normalize=True,
        save_path='results/figures/tcn_confusion_matrix_normalized.png'
    )

    # ========== Step 8: Model Interpretability Analysis ==========
    print("\n" + "="*80)
    print("STEP 8: Model Interpretability Analysis")
    print("="*80)

    try:
        # Create interpreter
        interpreter = TCNInterpreter(trained_model, device=device)

        # Get feature names from the dataset
        feature_names = feature_columns.tolist()
        print(f"\nAnalyzing {len(feature_names)} features across test set...")

        # 1. Compute overall feature importance (aggregated across all samples)
        print("\n" + "-"*70)
        print("1. Computing Overall Feature Importance")
        print("-"*70)

        tcn_importance_dict, tcn_importance_array = interpreter.compute_feature_importance(
            test_dataset,
            feature_names,
            n_samples=len(test_dataset)  # Use all test samples
        )

        # Print top 20 features
        top_features = interpreter.get_top_features(tcn_importance_dict, top_n=20)
        print("\nTop 20 Most Important Features (TCN):")
        print(f"{'Rank':<6} {'Feature':<40} {'Importance':<12}")
        print("-"*70)
        for rank, (feature, importance) in enumerate(top_features, 1):
            print(f"{rank:<6} {feature:<40} {importance:<12.6f}")

        # Plot overall feature importance
        interpreter.plot_feature_importance(
            tcn_importance_dict,
            top_n=20,
            title='TCN Feature Importance (Gradient-Based)',
            save_path='results/figures/tcn_feature_importance.png'
        )
        print("\nFeature importance plot saved to: results/figures/tcn_feature_importance.png")

        # 2. Compute per-class feature importance
        print("\n" + "-"*70)
        print("2. Computing Per-Class Feature Importance")
        print("-"*70)

        per_class_importance, per_class_arrays = interpreter.compute_per_class_feature_importance(
            test_dataset,
            feature_names,
            class_names=['Safe', 'Warning', 'Critical'],
            n_samples=len(test_dataset)
        )

        # Print top features per class
        for class_name in ['Safe', 'Warning', 'Critical']:
            if class_name in per_class_importance:
                top_class_features = interpreter.get_top_features(
                    per_class_importance[class_name],
                    top_n=10
                )
                print(f"\nTop 10 Features for {class_name} Class:")
                print(f"{'Rank':<6} {'Feature':<40} {'Importance':<12}")
                print("-"*70)
                for rank, (feature, importance) in enumerate(top_class_features, 1):
                    print(f"{rank:<6} {feature:<40} {importance:<12.6f}")

        # Plot per-class feature importance
        interpreter.plot_per_class_feature_importance(
            per_class_importance,
            class_names=['Safe', 'Warning', 'Critical'],
            top_n=15,
            save_path='results/figures/tcn_per_class_importance.png'
        )
        print("\nPer-class importance plot saved to: results/figures/tcn_per_class_importance.png")

        # 3. Analyze temporal attention across test set
        print("\n" + "-"*70)
        print("3. Analyzing Temporal Attention Patterns")
        print("-"*70)

        avg_temporal_saliency = interpreter.analyze_temporal_attention(
            test_dataset,
            n_samples=min(200, len(test_dataset))
        )

        # Plot temporal attention
        interpreter.plot_temporal_attention(
            avg_temporal_saliency,
            save_path='results/figures/tcn_temporal_attention.png'
        )
        print("\nTemporal attention plot saved to: results/figures/tcn_temporal_attention.png")

        # Print temporal importance
        print("\nTemporal Importance (most recent to oldest):")
        for i, saliency in enumerate(avg_temporal_saliency[::-1]):
            timestep_label = f"t-{i}" if i > 0 else "t (current)"
            print(f"  {timestep_label:<15}: {saliency:.6f}")

        # 4. Compare with Random Forest feature importance (if available)
        print("\n" + "-"*70)
        print("4. Comparing TCN with Random Forest Feature Importance")
        print("-"*70)

        try:
            import joblib
            from pathlib import Path

            rf_results_path = Path('results/random_forest_results.pkl')
            if rf_results_path.exists():
                rf_results = joblib.load(rf_results_path)
                rf_importance = rf_results.get('feature_importance', None)

                if rf_importance:
                    interpreter.compare_with_random_forest(
                        tcn_importance_dict,
                        rf_importance,
                        top_n=20,
                        save_path='results/figures/tcn_vs_rf_importance.png'
                    )
                    print("\nComparison plot saved to: results/figures/tcn_vs_rf_importance.png")
                else:
                    print("\nRandom Forest feature importance not found in results file.")
            else:
                print(f"\nRandom Forest results not found at {rf_results_path}")
                print("Skipping comparison. Train Random Forest first to enable comparison.")
        except Exception as e:
            print(f"\nCould not load Random Forest results: {e}")
            print("Skipping comparison.")

        # 5. Generate example saliency heatmaps
        print("\n" + "-"*70)
        print("5. Generating Example Saliency Heatmaps")
        print("-"*70)

        # Find examples of each class in test set
        for target_class in [0, 1, 2]:
            class_name = ['Safe', 'Warning', 'Critical'][target_class]

            # Find first occurrence of this class
            for idx in range(len(test_dataset)):
                sequence, label = test_dataset[idx]
                if label.item() == target_class:
                    print(f"\nGenerating saliency heatmap for {class_name} example...")

                    # Plot saliency heatmap (only for first 20 features for readability)
                    interpreter.plot_saliency_heatmap(
                        sequence.cpu().numpy(),
                        feature_names[:20] if len(feature_names) > 20 else feature_names,
                        target_class=target_class,
                        save_path=f'results/figures/tcn_saliency_{class_name.lower()}.png'
                    )
                    print(f"Saliency heatmap saved to: results/figures/tcn_saliency_{class_name.lower()}.png")
                    break

        print("\n" + "="*80)
        print("Interpretability Analysis Complete!")
        print("="*80)
        print("\nKey Findings:")
        print("1. Overall feature importance ranking (similar to Random Forest)")
        print("2. Per-class feature importance (what matters for each safety state)")
        print("3. Temporal attention patterns (which past moments matter most)")
        print("4. Example saliency heatmaps (individual prediction explanations)")
        print("5. Comparison with Random Forest (if available)")

        # Save feature importance for later analysis
        import joblib
        Path('results').mkdir(parents=True, exist_ok=True)
        joblib.dump({
            'overall_importance': tcn_importance_dict,
            'per_class_importance': per_class_importance,
            'temporal_attention': avg_temporal_saliency,
            'feature_names': feature_names
        }, 'results/tcn_interpretability_results.pkl')
        print("\nInterpretability results saved to: results/tcn_interpretability_results.pkl")

    except Exception as e:
        print(f"\nWarning: Interpretability analysis failed with error: {e}")
        import traceback
        traceback.print_exc()
        print("Continuing with model saving...")

    # ========== Step 9: Save Final Model ==========
    print("\n" + "="*80)
    print("STEP 9: Saving Final Model")
    print("="*80)

    torch.save({
        'model_state_dict': trained_model.state_dict(),
        'n_features': n_features,
        'n_classes': 3,
        'n_channels': N_CHANNELS,
        'sequence_length': SEQUENCE_LENGTH,
        'prediction_horizon': PREDICTION_HORIZON,
        'test_accuracy': results['weighted_f1']
    }, 'results/models/tcn_final.pth')

    print("Model saved to results/models/tcn_final.pth")

    # Save scaler for future inference
    import joblib
    joblib.dump(scaler, 'results/models/feature_scaler.pkl')
    print("Feature scaler saved to results/models/feature_scaler.pkl")

    print("\n" + "="*80)
    print("TCN Training Pipeline Completed!")
    print("="*80)

if __name__ == '__main__':
    main()