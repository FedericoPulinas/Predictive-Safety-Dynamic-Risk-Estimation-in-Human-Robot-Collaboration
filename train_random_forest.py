import numpy as np
import pandas as pd
from pathlib import Path

# Import custom modules
from src.data.lihra_loader import LiHRALoader
from src.data.feature_extractor import SlidingWindowFeatureExtractor
from src.data.preprocessor import DataPreprocessor
from src.models.random_forest import SafetyRandomForest
from src.evaluation.metrics import SafetyEvaluator

def main():
    """Complete Random Forest training pipeline"""

    # Configuration
    WINDOW_SIZE = 1.0  # seconds
    OVERLAP = 0.5  # 50%
    FPS = 30  # Hz
    RANDOM_STATE = 42

    # Create results directory
    Path('results/models').mkdir(parents=True, exist_ok=True)
    Path('results/figures').mkdir(parents=True, exist_ok=True)

    print("="*80)
    print("  Random Forest with Sliding Window - Training Pipeline")
    print("="*80)

    # ========== Step 1: Load Data ==========
    print("\n" + "="*80)
    print("STEP 1: Loading LiHRA Dataset")
    print("="*80)

    loader = LiHRALoader(data_root='data/lihra', cache_dir='data/cache')
    df = loader.load_all_scenarios(use_cache=False)

    # Save dynamic labeling thresholds to JSON
    if loader.dynamic_labeler is not None:
        loader.dynamic_labeler.save_thresholds()

    print(f"\nLoaded {len(df)} total samples from {df['scenario'].nunique()} scenarios")

    # ========== Step 2: Feature Extraction ==========
    print("\n" + "="*80)
    print("STEP 2: Feature Extraction with Sliding Windows")
    print("="*80)

    extractor = SlidingWindowFeatureExtractor(
        window_size=WINDOW_SIZE,
        overlap=OVERLAP,
        fps=FPS
    )

    features_df, labels = extractor.process_all_scenarios(df)

    # Save raw features
    features_df.to_csv('results/features_raw.csv', index=False)
    np.save('results/labels.npy', labels)
    print(f"\nSaved raw features to results/features_raw.csv")

    # ========== Step 3: Preprocessing and Splitting ==========
    print("\n" + "="*80)
    print("STEP 3: Preprocessing and Data Splitting")
    print("="*80)

    # Scenario-based split assignment (prevents data leakage)
    # Strategy: Balance interaction types and safety levels across splits
    # - Train: 4 scenarios (66.7%) - mixed interaction types and safety levels
    # - Val: 1 scenario (16.7%) - for hyperparameter tuning
    # - Test: 1 scenario (16.7%) - for final evaluation

    train_scenarios = ['coexistence', 'coexistence_danger', 'collaboration', 'handover']
    val_scenarios = ['collaboration_danger']
    test_scenarios = ['handover_danger']

    preprocessor = DataPreprocessor()
    splits = preprocessor.preprocess_and_split(
        features_df, labels,
        scenario_based=True,
        train_scenarios=train_scenarios,
        val_scenarios=val_scenarios,
        test_scenarios=test_scenarios,
        oversample=True,
        critical_factor=2,  # Replicate Critical samples (reduced from 3)
        warning_factor=2,    # Replicate Warning samples
        augment=True,        # Enable data augmentation
        augmentation_factor=0.3,  # Augment 30% of training samples
        velocity_noise=0.05,      # ±5% noise on velocities
        distance_noise=0.03,      # ±3% noise on distances
        random_state=RANDOM_STATE
    )

    # Save preprocessor
    preprocessor.save_scaler('results/models/scaler.pkl')

    # Save feature names
    with open('results/feature_names.txt', 'w') as f:
        for name in splits['feature_names']:
            f.write(f"{name}\n")

    # ========== Step 4A: Train Random Forest ==========
    print("\n" + "="*80)
    print("STEP 4: Training Random Forest")
    print("="*80)

    rf_model = SafetyRandomForest(
        n_estimators=200,
        random_state=RANDOM_STATE
    )

    # Train model with asymmetric safety-focused weights
    # Options:
    #   - 'balanced': Standard inverse-frequency weighting
    #   - 'asymmetric_safety': Safety-focused weights (3× boost for Critical)
    #   - {0: 1.0, 1: 10.0, 2: 50.0}: Custom weights dictionary
    rf_model.train(
        splits['X_train'], splits['y_train'],
        splits['X_val'], splits['y_val'],
        weighting_strategy='asymmetric_safety'  # ← Change this to test different strategies
    )

    # Save model
    rf_model.save('results/models/random_forest.pkl')

    # # ========== Step 4B: Random Forest Hyperparameters Tuning ==========
    # print("\n" + "="*80)
    # print("STEP 4: Hyperparameter Tuning (this may take 30-60 minutes)")
    # print("="*80)

    # rf_model = SafetyRandomForest(
    #     n_estimators=300,
    #     random_state=RANDOM_STATE
    # )

    # # Perform grid search with results saving
    # best_params = rf_model.hyperparameter_tuning(
    #     splits['X_train'], splits['y_train'],
    #     cv=5,
    #     tune_class_weights=True,  # Test different weighting strategies
    #     save_results=True,  # Save all trial results to JSON
    #     results_path='results/rf_grid_search_results.json'
    # )

    # print(f"\nBest hyperparameters found: {best_params}")
    # # Model is already trained with best parameters
    # rf_model.save('results/models/random_forest_tuned.pkl')

    # ========== Step 5: Evaluation ==========
    print("\n" + "="*80)
    print("STEP 5: Model Evaluation")
    print("="*80)

    # Determine class names based on actual unique labels
    unique_labels = np.unique(labels)
    if len(unique_labels) == 2:
        class_names = ['Safe', 'Hazard']
    elif len(unique_labels) == 3:
        class_names = ['Safe', 'Warning', 'Critical']
    else:
        class_names = [f'Class_{i}' for i in range(len(unique_labels))]

    print(f"Detected {len(unique_labels)} classes: {class_names}")
    evaluator = SafetyEvaluator(class_names=class_names)

    # Evaluate on training set (to check for overfitting)
    y_train_pred = rf_model.predict(splits['X_train'])
    y_train_proba = rf_model.predict_proba(splits['X_train'])

    train_results = evaluator.evaluate(
        splits['y_train'], y_train_pred, y_train_proba,
        set_name="Training"
    )

    # Evaluate on validation set
    y_val_pred = rf_model.predict(splits['X_val'])
    y_val_proba = rf_model.predict_proba(splits['X_val'])

    val_results = evaluator.evaluate(
        splits['y_val'], y_val_pred, y_val_proba,
        set_name="Validation"
    )

    # Compare training vs validation to detect overfitting
    evaluator.compare_train_val_performance(train_results, val_results)

    # Evaluate on test set
    y_test_pred = rf_model.predict(splits['X_test'])
    y_test_proba = rf_model.predict_proba(splits['X_test'])

    test_results = evaluator.evaluate(
        splits['y_test'], y_test_pred, y_test_proba,
        set_name="Test"
    )

    # ========== Step 6: Visualizations ==========
    print("\n" + "="*80)
    print("STEP 6: Generating Visualizations")
    print("="*80)

    # Plot confusion matrices
    evaluator.plot_confusion_matrix(
        test_results['confusion_matrix'],
        normalize=False,
        save_path='results/figures/rf_confusion_matrix.png'
    )

    evaluator.plot_confusion_matrix(
        test_results['confusion_matrix'],
        normalize=True,
        save_path='results/figures/rf_confusion_matrix_normalized.png'
    )

    # Plot feature importance
    importance_dict = rf_model.get_feature_importance(splits['feature_names'])
    evaluator.plot_feature_importance(
        importance_dict,
        top_n=20,
        save_path='results/figures/rf_feature_importance.png'
    )

    # Plot class distributions
    evaluator.plot_class_distribution(
        labels,
        title="Overall Class Distribution",
        save_path='results/figures/rf_class_distribution_all.png'
    )

    evaluator.plot_class_distribution(
        splits['y_test'],
        title="Test Set Class Distribution",
        save_path='results/figures/rf_class_distribution_test.png'
    )

    # ========== Step 7: Save Results ==========
    print("\n" + "="*80)
    print("STEP 7: Saving Results")
    print("="*80)

    # Save evaluation results
    results_summary = {
        'validation': val_results,
        'test': test_results,
        'feature_importance': importance_dict
    }

    import json
    with open('results/evaluation_results.json', 'w') as f:
        # Convert numpy types to Python types for JSON serialization
        def convert(o):
            if isinstance(o, np.integer):
                return int(o)
            if isinstance(o, np.floating):
                return float(o)
            if isinstance(o, np.ndarray):
                return o.tolist()
            return o

        json.dump(results_summary, f, indent=2, default=convert)

    print("\nSaved evaluation results to results/evaluation_results.json")

    print("\n" + "="*80)
    print("  Training Complete!")
    print("="*80)
    print("\nGenerated files:")
    print("  - results/models/random_forest.pkl")
    print("  - results/models/scaler.pkl")
    print("  - results/features_raw.csv")
    print("  - results/labels.npy")
    print("  - results/feature_names.txt")
    print("  - results/evaluation_results.json")
    print("  - results/figures/*.png")

if __name__ == '__main__':
    main()