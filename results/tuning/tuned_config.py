# Auto-generated configuration from hyperparameter tuning
# Generated from: results/tuning/best_hyperparameters.json

# Training Configuration
RANDOM_STATE = 42
BATCH_SIZE = 8
MAX_EPOCHS = 100
LEARNING_RATE = 0.000497
WEIGHT_DECAY = 0.000018

# Sequence Configuration
PREDICTION_HORIZON = 1

# Model Architecture
N_CHANNELS = 128
KERNEL_SIZE = 5
NUM_LEVELS = 4
DROPOUT = 0.30000000000000004

# Data Augmentation (Improved for time-series)
AUGMENT_DATA = True
NOISE_STD = 0.01  # Gaussian noise on sensor features only
NOISE_PROB = 0.4
MASK_PROB = 0.10  # Temporal masking
MASK_APPLY_PROB = 0.3
AUGMENT_CLASSES = [1, 2]  # Warning and Critical only

# Asymmetric Class Weights
ASYMMETRIC_MULTIPLIERS = {
    0: 2.1,   # Safe
    1: 1.9,   # Warning
    2: 2.6    # Critical
}