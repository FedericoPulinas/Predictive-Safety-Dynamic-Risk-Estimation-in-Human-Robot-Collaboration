from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.utils.class_weight import compute_class_weight
import joblib
import numpy as np

class SafetyRandomForest:
    """Random Forest classifier for safety prediction"""

    def __init__(self, n_estimators=200, random_state=42):
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.model = None
        self.class_weights = None

    def compute_class_weights(self, y_train, weighting_strategy='balanced',
                             asymmetric_multipliers=None):
        """
        Compute class weights for imbalanced safety data

        Args:
            y_train: Training labels
            weighting_strategy: One of:
                - 'balanced': Inverse-frequency weighting (default sklearn behavior)
                - 'asymmetric_safety': Custom weights that heavily penalize
                  missing dangerous situations
                - dict: Custom weight dictionary {0: weight_safe, 1: weight_warning, 2: weight_critical}
            asymmetric_multipliers: Dict with multipliers for asymmetric_safety strategy
                Default: {0: 1.0, 1: 1.5, 2: 3.0}

        Returns:
            Dictionary mapping class labels to weights
        """
        classes = np.unique(y_train)

        if isinstance(weighting_strategy, dict):
            # Use custom weights directly
            self.class_weights = weighting_strategy
            print(f"\nUsing custom class weights: {self.class_weights}")

        elif weighting_strategy == 'balanced':
            # Standard inverse-frequency weighting
            weights = compute_class_weight(
                class_weight='balanced',
                classes=classes,
                y=y_train
            )
            self.class_weights = dict(zip(classes, weights))
            print(f"\nUsing balanced (inverse-frequency) class weights:")
            for cls, weight in self.class_weights.items():
                class_name = ['Safe', 'Warning', 'Critical'][cls]
                print(f"  {class_name} (class {cls}): {weight:.2f}")

        elif weighting_strategy == 'asymmetric_safety':
            # Custom asymmetric weights for safety-critical application
            # Philosophy: Missing a dangerous situation is MUCH worse than a false alarm

            # Start with inverse-frequency weights
            weights = compute_class_weight(
                class_weight='balanced',
                classes=classes,
                y=y_train
            )
            base_weights = dict(zip(classes, weights))

            # Apply asymmetric multipliers (use provided or defaults)
            if asymmetric_multipliers is None:
                asymmetric_multipliers = {
                    0: 1.0,   # Safe: Reduce weight (false positives are OK)
                    1: 2.0,   # Warning: Moderate boost
                    2: 4.0    # Critical: Heavy boost (never miss critical situations)
                }

            self.class_weights = {
                cls: base_weights.get(cls, 1.0) * asymmetric_multipliers.get(cls, 1.0)
                for cls in classes
            }

            print(f"\nUsing asymmetric safety-focused class weights:")
            print(f"  Strategy: Heavily penalize missing dangerous situations")
            for cls, weight in self.class_weights.items():
                class_name = ['Safe', 'Warning', 'Critical'][cls]
                base = base_weights.get(cls, 1.0)
                mult = asymmetric_multipliers.get(cls, 1.0)
                print(f"  {class_name} (class {cls}): {weight:.2f} (base: {base:.2f} × {mult:.1f})")

        else:
            raise ValueError(f"Unknown weighting_strategy: {weighting_strategy}")

        return self.class_weights

    def train(self, X_train, y_train, X_val=None, y_val=None,
              weighting_strategy='balanced', asymmetric_multipliers=None):
        """
        Train Random Forest with class weighting

        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
            weighting_strategy: One of 'balanced', 'asymmetric_safety', or custom dict
                - 'balanced': Standard inverse-frequency weighting
                - 'asymmetric_safety': Safety-focused asymmetric weights
                - dict: Custom weights like {0: 1.0, 1: 5.0, 2: 20.0}
            asymmetric_multipliers: Dict with multipliers for asymmetric_safety strategy
                Default: {0: 1.0, 1: 1.5, 2: 3.0}

        Returns:
            Trained model
        """
        # Compute class weights
        self.compute_class_weights(y_train, weighting_strategy=weighting_strategy,
                                   asymmetric_multipliers=asymmetric_multipliers)

        # Initialize model
        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=10,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features='sqrt',
            class_weight=self.class_weights,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=1
        )

        # Train
        print("\nTraining Random Forest...")
        self.model.fit(X_train, y_train)

        # Evaluate on validation if provided
        if X_val is not None:
            val_score = self.model.score(X_val, y_val)
            print(f"Validation accuracy: {val_score:.4f}")

        return self.model

    def hyperparameter_tuning(self, X_train, y_train, cv=5, tune_class_weights=True,
                             save_results=True, results_path='results/rf_grid_search_results.json'):
        """
        Perform grid search for hyperparameter tuning

        Args:
            X_train: Training features
            y_train: Training labels
            cv: Number of cross-validation folds
            tune_class_weights: If True, also search over weighting strategies and multipliers
            save_results: If True, save all trial results to JSON
            results_path: Path to save results JSON file

        Returns:
            Dictionary of best parameters found
        """

        # Define model hyperparameter grid
        model_param_grid = {
            'n_estimators': [200, 300, 400, 500],
            'max_depth': [10, 20, 30, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2', None]
        }

        # Storage for all results
        all_results = {
            'metadata': {
                'cv_folds': cv,
                'tune_class_weights': tune_class_weights,
                'model_param_grid': {k: [str(v) for v in vals] for k, vals in model_param_grid.items()},
                'total_trials': 0
            },
            'weighting_configs': [],
            'best_overall': {}
        }

        if tune_class_weights:
            print("\n" + "="*70)
            print("Hyperparameter Tuning with Class Weight Optimization")
            print("="*70)

            # Define weighting strategies to test
            weighting_configs = [
                {'strategy': 'balanced', 'multipliers': None},
                {'strategy': 'asymmetric_safety', 'multipliers': {0: 1.0, 1: 1.5, 2: 3.0}},
                {'strategy': 'asymmetric_safety', 'multipliers': {0: 1.0, 1: 2.0, 2: 4.0}},
                {'strategy': 'asymmetric_safety', 'multipliers': {0: 0.8, 1: 1.5, 2: 3.5}},
                {'strategy': 'asymmetric_safety', 'multipliers': {0: 1.0, 1: 1.2, 2: 2.0}},
            ]

            best_score = -np.inf
            best_weight_config = None
            best_model_params = None

            print(f"\nTesting {len(weighting_configs)} weighting strategies")
            print(f"Each with model hyperparameter grid search\n")

            for idx, weight_config in enumerate(weighting_configs):
                strategy = weight_config['strategy']
                multipliers = weight_config['multipliers']

                print(f"\n{'='*70}")
                print(f"Weighting config {idx + 1}/{len(weighting_configs)}")
                print(f"  Strategy: {strategy}")
                if multipliers:
                    print(f"  Multipliers: Safe={multipliers[0]}, Warning={multipliers[1]}, Critical={multipliers[2]}")
                print(f"{'='*70}")

                # Compute class weights for this strategy
                self.compute_class_weights(y_train, weighting_strategy=strategy,
                                          asymmetric_multipliers=multipliers)

                # Grid search over model hyperparameters with these class weights
                base_model = RandomForestClassifier(
                    class_weight=self.class_weights,
                    random_state=self.random_state,
                    n_jobs=-1
                )

                grid_search = GridSearchCV(
                    base_model,
                    model_param_grid,
                    cv=cv,
                    scoring='f1_weighted',
                    n_jobs=-1,
                    verbose=1
                )

                grid_search.fit(X_train, y_train)

                print(f"\nBest model params: {grid_search.best_params_}")
                print(f"Best CV F1 score: {grid_search.best_score_:.4f}")

                # Save results for this weighting config
                config_results = {
                    'config_id': idx,
                    'strategy': strategy,
                    'multipliers': multipliers,
                    'computed_class_weights': {int(k): float(v) for k, v in self.class_weights.items()},
                    'best_model_params': {k: str(v) if v is None else v for k, v in grid_search.best_params_.items()},
                    'best_cv_score': float(grid_search.best_score_),
                    'all_trials': []
                }

                # Extract all trial results from cv_results_
                cv_results = grid_search.cv_results_
                n_trials = len(cv_results['mean_test_score'])

                for trial_idx in range(n_trials):
                    trial_result = {
                        'trial_id': trial_idx,
                        'rank': int(cv_results['rank_test_score'][trial_idx]),
                        'params': {
                            k.replace('param_', ''): (str(cv_results[k][trial_idx]) if cv_results[k][trial_idx] is None
                                                      else cv_results[k][trial_idx])
                            for k in cv_results.keys() if k.startswith('param_')
                        },
                        'mean_test_score': float(cv_results['mean_test_score'][trial_idx]),
                        'std_test_score': float(cv_results['std_test_score'][trial_idx]),
                        'mean_fit_time': float(cv_results['mean_fit_time'][trial_idx]),
                        'mean_score_time': float(cv_results['mean_score_time'][trial_idx])
                    }

                    # Add individual fold scores
                    fold_scores = {}
                    for fold in range(cv):
                        fold_key = f'split{fold}_test_score'
                        if fold_key in cv_results:
                            fold_scores[f'fold_{fold}'] = float(cv_results[fold_key][trial_idx])
                    trial_result['fold_scores'] = fold_scores

                    config_results['all_trials'].append(trial_result)

                all_results['weighting_configs'].append(config_results)

                # Track overall best configuration
                if grid_search.best_score_ > best_score:
                    best_score = grid_search.best_score_
                    best_weight_config = weight_config
                    best_model_params = grid_search.best_params_
                    print("  ✓ New best overall configuration!")

            # Print final best configuration
            print(f"\n{'='*70}")
            print("BEST CONFIGURATION FOUND:")
            print(f"{'='*70}")
            print(f"Weighting strategy: {best_weight_config['strategy']}")
            if best_weight_config['multipliers']:
                m = best_weight_config['multipliers']
                print(f"Multipliers: Safe={m[0]}, Warning={m[1]}, Critical={m[2]}")
            print(f"Model params: {best_model_params}")
            print(f"CV F1 score: {best_score:.4f}")
            print(f"{'='*70}\n")

            # Update metadata with total trials count
            total_trials = sum(len(config['all_trials']) for config in all_results['weighting_configs'])
            all_results['metadata']['total_trials'] = total_trials
            all_results['metadata']['total_weighting_configs'] = len(weighting_configs)

            # Store best overall configuration
            all_results['best_overall'] = {
                'weighting_strategy': best_weight_config['strategy'],
                'asymmetric_multipliers': best_weight_config['multipliers'],
                'model_params': {k: str(v) if v is None else v for k, v in best_model_params.items()},
                'cv_f1_score': float(best_score)
            }

            # Save results to JSON
            if save_results:
                import json
                from pathlib import Path

                # Ensure directory exists
                Path(results_path).parent.mkdir(parents=True, exist_ok=True)

                with open(results_path, 'w') as f:
                    json.dump(all_results, f, indent=2)

                print(f"\n✓ Saved grid search results to {results_path}")
                print(f"  Total trials: {total_trials}")
                print(f"  Weighting configs tested: {len(weighting_configs)}")

            # Train final model with best configuration
            self.compute_class_weights(
                y_train,
                weighting_strategy=best_weight_config['strategy'],
                asymmetric_multipliers=best_weight_config['multipliers']
            )

            self.model = RandomForestClassifier(
                class_weight=self.class_weights,
                random_state=self.random_state,
                n_jobs=-1,
                **best_model_params
            )

            print("Training final model with best configuration...")
            self.model.fit(X_train, y_train)

            # Return all best parameters
            return {
                'weighting_strategy': best_weight_config['strategy'],
                'asymmetric_multipliers': best_weight_config['multipliers'],
                **best_model_params,
                'cv_f1_score': best_score
            }

        else:
            # Standard grid search without class weight tuning
            print("\n" + "="*70)
            print("Hyperparameter Tuning (model params only)")
            print("="*70)

            base_model = RandomForestClassifier(
                class_weight=self.class_weights,
                random_state=self.random_state,
                n_jobs=-1
            )

            grid_search = GridSearchCV(
                base_model,
                model_param_grid,
                cv=cv,
                scoring='f1_weighted',
                n_jobs=-1,
                verbose=2
            )

            print("\nRunning hyperparameter tuning...")
            grid_search.fit(X_train, y_train)

            print(f"\nBest parameters: {grid_search.best_params_}")
            print(f"Best CV score: {grid_search.best_score_:.4f}")

            # Save results to JSON
            if save_results:
                import json
                from pathlib import Path

                cv_results = grid_search.cv_results_
                n_trials = len(cv_results['mean_test_score'])

                all_trials = []
                for trial_idx in range(n_trials):
                    trial_result = {
                        'trial_id': trial_idx,
                        'rank': int(cv_results['rank_test_score'][trial_idx]),
                        'params': {
                            k.replace('param_', ''): (str(cv_results[k][trial_idx]) if cv_results[k][trial_idx] is None
                                                      else cv_results[k][trial_idx])
                            for k in cv_results.keys() if k.startswith('param_')
                        },
                        'mean_test_score': float(cv_results['mean_test_score'][trial_idx]),
                        'std_test_score': float(cv_results['std_test_score'][trial_idx]),
                        'mean_fit_time': float(cv_results['mean_fit_time'][trial_idx]),
                        'mean_score_time': float(cv_results['mean_score_time'][trial_idx])
                    }

                    # Add individual fold scores
                    fold_scores = {}
                    for fold in range(cv):
                        fold_key = f'split{fold}_test_score'
                        if fold_key in cv_results:
                            fold_scores[f'fold_{fold}'] = float(cv_results[fold_key][trial_idx])
                    trial_result['fold_scores'] = fold_scores

                    all_trials.append(trial_result)

                results = {
                    'metadata': {
                        'cv_folds': cv,
                        'tune_class_weights': False,
                        'model_param_grid': {k: [str(v) for v in vals] for k, vals in model_param_grid.items()},
                        'total_trials': n_trials,
                        'class_weights_used': {int(k): float(v) for k, v in self.class_weights.items()} if self.class_weights else None
                    },
                    'best_overall': {
                        'model_params': {k: str(v) if v is None else v for k, v in grid_search.best_params_.items()},
                        'cv_f1_score': float(grid_search.best_score_)
                    },
                    'all_trials': all_trials
                }

                # Ensure directory exists
                Path(results_path).parent.mkdir(parents=True, exist_ok=True)

                with open(results_path, 'w') as f:
                    json.dump(results, f, indent=2)

                print(f"\n✓ Saved grid search results to {results_path}")
                print(f"  Total trials: {n_trials}")

            self.model = grid_search.best_estimator_
            return grid_search.best_params_

    def predict(self, X):
        """Make predictions"""
        return self.model.predict(X)

    def predict_proba(self, X):
        """Get class probabilities"""
        return self.model.predict_proba(X)

    def get_feature_importance(self, feature_names):
        """Extract feature importance scores"""
        importances = self.model.feature_importances_
        indices = np.argsort(importances)[::-1]

        importance_dict = {
            feature_names[i]: importances[i]
            for i in indices
        }
        return importance_dict

    def save(self, path):
        """Save model to disk"""
        joblib.dump(self.model, path)

    def load(self, path):
        """Load model from disk"""
        self.model = joblib.load(path)