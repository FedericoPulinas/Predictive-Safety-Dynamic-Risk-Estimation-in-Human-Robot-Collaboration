import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from scipy.spatial.distance import euclidean

class SlidingWindowFeatureExtractor:
    """
    Extract features from LiHRA data using sliding windows

    Parameters:
        window_size: Window duration in seconds (default: 1.0)
        overlap: Overlap ratio between windows (default: 0.5 = 50%)
        fps: Sampling frequency in Hz (default: 10)
    """

    def __init__(self, window_size=1.0, overlap=0.5, fps=10):
        self.window_size = window_size
        self.overlap = overlap
        self.fps = fps

        # Calculate window parameters
        self.window_samples = int(window_size * fps)  # 1s * 10Hz = 10 samples
        self.stride = int(self.window_samples * (1 - overlap))  # 50% overlap = 5 samples

        print(f"Window configuration:")
        print(f"  Window size: {window_size}s ({self.window_samples} samples)")
        print(f"  Overlap: {overlap*100}% ({self.window_samples - self.stride} samples)")
        print(f"  Stride: {self.stride} samples")

    def create_windows(self, df: pd.DataFrame) -> List[pd.DataFrame]:
        """
        Create sliding windows from DataFrame

        Returns:
            List of DataFrame windows
        """
        windows = []
        n_samples = len(df)

        # Calculate number of windows
        n_windows = (n_samples - self.window_samples) // self.stride + 1

        for i in range(n_windows):
            start_idx = i * self.stride
            end_idx = start_idx + self.window_samples

            if end_idx <= n_samples:
                window = df.iloc[start_idx:end_idx].copy()
                windows.append(window)

        return windows

    def extract_spatial_features(self, window: pd.DataFrame) -> Dict:
        """Extract spatial features from a window"""
        features = {}

        # 1. Distance features (mean, min, max, std, final value)
        distance_cols = ['dist_right_hand', 'dist_head', 'dist_left_shoulder',
                        'dist_left_hand', 'dist_right_shoulder', 'min_distance']

        for col in distance_cols:
            if col in window.columns:
                values = window[col].dropna()
                if len(values) > 0:
                    features[f'{col}_mean'] = values.mean()
                    features[f'{col}_min'] = values.min()
                    features[f'{col}_max'] = values.max()
                    features[f'{col}_std'] = values.std()
                    features[f'{col}_final'] = values.iloc[-1]  # Last value in window
                else:
                    features[f'{col}_mean'] = np.nan
                    features[f'{col}_min'] = np.nan
                    features[f'{col}_max'] = np.nan
                    features[f'{col}_std'] = np.nan
                    features[f'{col}_final'] = np.nan

        # 2. Rate of change in distances
        if 'min_distance' in window.columns:
            dist_values = window['min_distance'].dropna()
            if len(dist_values) > 1:
                # Linear regression slope as rate of change
                x = np.arange(len(dist_values))
                features['min_distance_rate'] = np.polyfit(x, dist_values, 1)[0]
            else:
                features['min_distance_rate'] = 0.0

        # 3. End-effector position features
        ee_pos_cols = ['ee_pos_x', 'ee_pos_y', 'ee_pos_z']
        for col in ee_pos_cols:
            if col in window.columns:
                values = window[col].dropna()
                if len(values) > 0:
                    features[f'{col}_mean'] = values.mean()
                    features[f'{col}_std'] = values.std()
                else:
                    features[f'{col}_mean'] = np.nan
                    features[f'{col}_std'] = np.nan

        # 4. Human torso to robot base distance (from instruction.md Phase 1)
        if 'left_shoulder_x' in window.columns and 'right_shoulder_x' in window.columns:
            # Calculate torso center as midpoint of shoulders
            torso_x = (window['left_shoulder_x'] + window['right_shoulder_x']) / 2
            torso_y = (window['left_shoulder_y'] + window['right_shoulder_y']) / 2
            torso_z = (window['left_shoulder_z'] + window['right_shoulder_z']) / 2

            # Robot base is at origin (0, 0, 0) in robot frame
            torso_to_base_dist = np.sqrt(torso_x**2 + torso_y**2 + torso_z**2)

            # Extract statistical features
            features['torso_to_base_distance_mean'] = torso_to_base_dist.mean()
            features['torso_to_base_distance_min'] = torso_to_base_dist.min()
            features['torso_to_base_distance_max'] = torso_to_base_dist.max()
            features['torso_to_base_distance_std'] = torso_to_base_dist.std()
            features['torso_to_base_distance_final'] = torso_to_base_dist.iloc[-1]
        else:
            features['torso_to_base_distance_mean'] = np.nan
            features['torso_to_base_distance_min'] = np.nan
            features['torso_to_base_distance_max'] = np.nan
            features['torso_to_base_distance_std'] = np.nan
            features['torso_to_base_distance_final'] = np.nan

        # 5. Workspace zone indicators - Distance-based features REMOVED
        # Reason: These features used the same thresholds (0.4m, 1.0m) as the label definition,
        # creating data leakage where the model could deterministically predict labels
        # from these features rather than learning actual safety patterns.
        # The model will now rely on:
        # - Raw distance statistics (min, max, mean, std from section 1)
        # - TTC-based workspace zones (different thresholds: 1.5s, 3.0s)
        # - Velocity and acceleration patterns
        # - Robot motion features

        # 6. Workspace zone indicators - TTC-based (multi-point)
        # COMMENTED OUT: Testing if TTC-based workspace zones cause similar leakage issues
        # as distance-based workspace zones. TTC uses different thresholds (1.0s, 2.5s)
        # than labels (0.4m, 1.0m), but may still encode label information.

        # body_parts = ['head', 'right_hand', 'left_hand', 'left_shoulder', 'right_shoulder']
        # robot_links = [1, 3, 4, 5, 7, 8]

        # TTC_CRITICAL = 1.0
        # TTC_WARNING = 2.5

        # timestep_in_critical = []
        # timestep_in_warning = []
        # timestep_in_safe = []

        # for idx in range(len(window)):
        #     if idx == 0:
        #         continue

        #     min_ttc_at_timestep = 999.0

        #     for body_part in body_parts:
        #         for link_num in robot_links:
        #             dist_col = f'dist_{body_part}_link{link_num}'

        #             if dist_col in window.columns:
        #                 dist = window.iloc[idx][dist_col]
        #                 prev_dist = window.iloc[idx-1][dist_col]

        #                 if not pd.isna(dist) and not pd.isna(prev_dist):
        #                     dt = 0.1
        #                     dist_rate = (dist - prev_dist) / dt

        #                     if dist_rate < 0:
        #                         ttc = dist / abs(dist_rate)
        #                         min_ttc_at_timestep = min(min_ttc_at_timestep, ttc)

        #     timestep_in_critical.append(min_ttc_at_timestep < TTC_CRITICAL)
        #     timestep_in_warning.append(TTC_CRITICAL <= min_ttc_at_timestep < TTC_WARNING)
        #     timestep_in_safe.append(min_ttc_at_timestep >= TTC_WARNING)

        # if timestep_in_critical:
        #     features['pct_in_critical_ttc'] = np.mean(timestep_in_critical)
        #     features['pct_in_warning_ttc'] = np.mean(timestep_in_warning)
        #     features['pct_in_safe_ttc'] = np.mean(timestep_in_safe)
        #     features['entered_critical_ttc'] = int(any(timestep_in_critical))
        #     features['entered_warning_ttc'] = int(any(timestep_in_warning))

        return features

    def extract_kinematic_features(self, window: pd.DataFrame) -> Dict:
        """Extract kinematic (velocity) features from a window"""
        features = {}

        # 1. End-effector linear velocity
        ee_vel_linear_cols = ['ee_vel_linear_x', 'ee_vel_linear_y', 'ee_vel_linear_z']
        for col in ee_vel_linear_cols:
            if col in window.columns:
                values = window[col].dropna()
                if len(values) > 0:
                    features[f'{col}_mean'] = values.mean()
                    features[f'{col}_max'] = values.max()
                    features[f'{col}_std'] = values.std()
                else:
                    features[f'{col}_mean'] = np.nan
                    features[f'{col}_max'] = np.nan
                    features[f'{col}_std'] = np.nan

        # 2. End-effector velocity magnitude
        if all(col in window.columns for col in ee_vel_linear_cols):
            vel_mag = np.sqrt(
                window['ee_vel_linear_x']**2 +
                window['ee_vel_linear_y']**2 +
                window['ee_vel_linear_z']**2
            )
            features['ee_vel_magnitude_mean'] = vel_mag.mean()
            features['ee_vel_magnitude_max'] = vel_mag.max()
            features['ee_vel_magnitude_std'] = vel_mag.std()

        # 3. End-effector angular velocity
        ee_vel_angular_cols = ['ee_vel_angular_x', 'ee_vel_angular_y', 'ee_vel_angular_z']
        for col in ee_vel_angular_cols:
            if col in window.columns:
                values = window[col].dropna()
                if len(values) > 0:
                    features[f'{col}_mean'] = values.mean()
                    features[f'{col}_max'] = values.max()
                else:
                    features[f'{col}_mean'] = np.nan
                    features[f'{col}_max'] = np.nan

        # 4. Joint velocities (max across all joints)
        joint_vel_cols = [f'joint_vel_{i}' for i in range(1, 8)]
        if all(col in window.columns for col in joint_vel_cols):
            joint_vels = window[joint_vel_cols].abs()
            features['max_joint_vel_mean'] = joint_vels.max(axis=1).mean()
            features['max_joint_vel_max'] = joint_vels.max(axis=1).max()

        # 5. Human center-of-mass velocity (NEWLY ADDED)
        human_com_cols = ['human_com_x', 'human_com_y', 'human_com_z']
        if all(col in window.columns for col in human_com_cols):
            com_data = window[human_com_cols].dropna()

            if len(com_data) > 1:
                # Calculate velocity from position changes (finite differences)
                # At 10 Hz sampling: velocity = position_change / dt, where dt = 0.1s
                dt = 0.1  # seconds between samples at 10 Hz

                com_vel_x = np.diff(com_data['human_com_x'].values) / dt
                com_vel_y = np.diff(com_data['human_com_y'].values) / dt
                com_vel_z = np.diff(com_data['human_com_z'].values) / dt

                # Velocity magnitude at each timestep
                com_vel_mag = np.sqrt(com_vel_x**2 + com_vel_y**2 + com_vel_z**2)

                # Extract velocity features
                features['human_com_velocity_mean'] = com_vel_mag.mean()
                features['human_com_velocity_max'] = com_vel_mag.max()
                features['human_com_velocity_std'] = com_vel_mag.std()
                features['human_com_velocity_final'] = com_vel_mag[-1] if len(com_vel_mag) > 0 else 0.0

                # Velocity components (for directional analysis)
                features['human_com_vel_x_mean'] = com_vel_x.mean()
                features['human_com_vel_y_mean'] = com_vel_y.mean()
                features['human_com_vel_z_mean'] = com_vel_z.mean()

                # Acceleration (rate of velocity change)
                if len(com_vel_mag) > 1:
                    com_acc = np.diff(com_vel_mag) / dt
                    features['human_com_acceleration_mean'] = com_acc.mean()
                    features['human_com_acceleration_max'] = abs(com_acc).max()
                else:
                    features['human_com_acceleration_mean'] = 0.0
                    features['human_com_acceleration_max'] = 0.0
            else:
                # Not enough data points to compute velocity
                features['human_com_velocity_mean'] = 0.0
                features['human_com_velocity_max'] = 0.0
                features['human_com_velocity_std'] = 0.0
                features['human_com_velocity_final'] = 0.0
                features['human_com_vel_x_mean'] = 0.0
                features['human_com_vel_y_mean'] = 0.0
                features['human_com_vel_z_mean'] = 0.0
                features['human_com_acceleration_mean'] = 0.0
                features['human_com_acceleration_max'] = 0.0

        # 6. Relative velocity projected along human-robot vector (from instruction.md Phase 1)
        # This captures whether human and robot are approaching or receding
        ee_pos_cols = ['ee_pos_x', 'ee_pos_y', 'ee_pos_z']
        com_pos_cols = ['human_com_x', 'human_com_y', 'human_com_z']
        ee_vel_cols = ['ee_vel_linear_x', 'ee_vel_linear_y', 'ee_vel_linear_z']

        if (all(col in window.columns for col in ee_pos_cols + com_pos_cols + ee_vel_cols) and
            len(window) > 1):

            relative_vel_proj_list = []

            for idx in range(len(window) - 1):
                # Skip if any position data is NaN
                if (pd.isna(window.iloc[idx]['human_com_x']) or
                    pd.isna(window.iloc[idx]['ee_pos_x'])):
                    continue

                # Human-robot vector (pointing from robot end-effector to human COM)
                hr_vec = np.array([
                    window.iloc[idx]['human_com_x'] - window.iloc[idx]['ee_pos_x'],
                    window.iloc[idx]['human_com_y'] - window.iloc[idx]['ee_pos_y'],
                    window.iloc[idx]['human_com_z'] - window.iloc[idx]['ee_pos_z']
                ])

                # Normalize vector (unit direction)
                hr_vec_norm_val = np.linalg.norm(hr_vec)
                if hr_vec_norm_val < 1e-6:  # Avoid division by zero
                    continue
                hr_vec_norm = hr_vec / hr_vec_norm_val

                # Robot velocity vector
                robot_vel = np.array([
                    window.iloc[idx]['ee_vel_linear_x'],
                    window.iloc[idx]['ee_vel_linear_y'],
                    window.iloc[idx]['ee_vel_linear_z']
                ])

                # Human velocity (estimated from position change)
                if (idx < len(window) - 1 and
                    not pd.isna(window.iloc[idx+1]['human_com_x'])):

                    dt = 0.1  # 10 Hz sampling
                    human_vel = np.array([
                        (window.iloc[idx+1]['human_com_x'] - window.iloc[idx]['human_com_x']) / dt,
                        (window.iloc[idx+1]['human_com_y'] - window.iloc[idx]['human_com_y']) / dt,
                        (window.iloc[idx+1]['human_com_z'] - window.iloc[idx]['human_com_z']) / dt
                    ])

                    # Relative velocity (human velocity - robot velocity)
                    # Positive component = human approaching robot faster than robot receding
                    rel_vel = human_vel - robot_vel

                    # Project onto human-robot vector
                    # Positive = approaching, Negative = receding
                    rel_vel_proj = np.dot(rel_vel, hr_vec_norm)
                    relative_vel_proj_list.append(rel_vel_proj)

            if len(relative_vel_proj_list) > 0:
                rel_vel_proj_arr = np.array(relative_vel_proj_list)
                features['relative_velocity_projected_mean'] = rel_vel_proj_arr.mean()
                features['relative_velocity_projected_max'] = rel_vel_proj_arr.max()
                features['relative_velocity_projected_min'] = rel_vel_proj_arr.min()
                features['relative_velocity_projected_std'] = rel_vel_proj_arr.std()
                features['relative_velocity_projected_final'] = rel_vel_proj_arr[-1]

                # Additional feature: is predominantly approaching?
                features['is_approaching'] = int(rel_vel_proj_arr.mean() > 0)
            else:
                features['relative_velocity_projected_mean'] = 0.0
                features['relative_velocity_projected_max'] = 0.0
                features['relative_velocity_projected_min'] = 0.0
                features['relative_velocity_projected_std'] = 0.0
                features['relative_velocity_projected_final'] = 0.0
                features['is_approaching'] = 0
        else:
            features['relative_velocity_projected_mean'] = 0.0
            features['relative_velocity_projected_max'] = 0.0
            features['relative_velocity_projected_min'] = 0.0
            features['relative_velocity_projected_std'] = 0.0
            features['relative_velocity_projected_final'] = 0.0
            features['is_approaching'] = 0

        return features

    def extract_temporal_features(self, window: pd.DataFrame) -> Dict:
        """Extract temporal aggregation features"""
        features = {}

        # Time window statistics
        if 'timestamp' in window.columns:
            features['window_duration'] = window['timestamp'].iloc[-1] - window['timestamp'].iloc[0]

        return features

    def calculate_ttc(self, distance: float, relative_velocity: float) -> float:
        """
        Calculate Time-to-Collision (TTC)

        Args:
            distance: Current minimum distance (meters)
            relative_velocity: Approach velocity (m/s, positive = approaching)

        Returns:
            TTC in seconds (inf if receding or stationary)
        """
        if relative_velocity <= 0:  # Receding or stationary
            return np.inf
        return distance / relative_velocity

    def extract_ttc_features(self, window: pd.DataFrame) -> Dict:
        """
        Extract Multi-Point Time-to-Collision (TTC) features

        Computes TTC separately for each body part to each robot link, providing
        fine-grained spatial-temporal collision risk assessment across the entire
        robot arm, not just the end-effector.

        Features computed:
        - Per body-part, per robot-link TTC values
        - Aggregate statistics (min, mean, std across all collision pairs)
        - Critical/warning zone indicators
        """
        features = {}

        # Body parts tracked
        body_parts = ['head', 'right_hand', 'left_hand', 'left_shoulder', 'right_shoulder']

        # Robot links tracked (6 distinct links)
        robot_links = [1, 3, 4, 5, 7, 8]

        # Store all TTC values for global statistics
        all_ttc_values = []

        # For each body part, compute TTC to each robot link
        for body_part in body_parts:
            body_ttc_values = []

            for link_num in robot_links:
                dist_col = f'dist_{body_part}_link{link_num}'

                if dist_col in window.columns:
                    # Get distance time series for this body part - robot link pair
                    distances = window[dist_col].dropna()

                    if len(distances) > 1:
                        # Calculate rate of distance change (slope over time)
                        x = np.arange(len(distances))
                        distance_rate = np.polyfit(x, distances, 1)[0]  # meters per sample

                        # Final distance at end of window
                        final_distance = distances.iloc[-1]

                        # TTC calculation
                        if distance_rate < 0:  # Approaching (distance decreasing)
                            approach_velocity = -distance_rate  # Make positive
                            ttc = final_distance / approach_velocity
                            ttc_capped = min(ttc, 999.0)  # Cap for numerical stability
                        else:  # Receding or stationary
                            ttc_capped = 999.0

                        # Store per-pair TTC
                        features[f'ttc_{body_part}_link{link_num}'] = ttc_capped
                        body_ttc_values.append(ttc_capped)
                        all_ttc_values.append(ttc_capped)

                        # Store approach velocity for this pair
                        features[f'approach_vel_{body_part}_link{link_num}'] = max(-distance_rate, 0.0)
                    else:
                        # Not enough data points
                        features[f'ttc_{body_part}_link{link_num}'] = 999.0
                        features[f'approach_vel_{body_part}_link{link_num}'] = 0.0
                else:
                    # Column not available
                    features[f'ttc_{body_part}_link{link_num}'] = 999.0
                    features[f'approach_vel_{body_part}_link{link_num}'] = 0.0

            # Aggregate TTC statistics per body part (across all robot links)
            if len(body_ttc_values) > 0:
                body_ttc_arr = np.array(body_ttc_values)

                # Most critical TTC for this body part
                features[f'ttc_{body_part}_min'] = body_ttc_arr.min()

                # Average TTC for this body part
                features[f'ttc_{body_part}_mean'] = body_ttc_arr.mean()

                # Which robot link is closest to this body part (by TTC)
                min_idx = body_ttc_arr.argmin()
                features[f'ttc_{body_part}_closest_link'] = robot_links[min_idx]

                # Is this body part in critical zone? (TTC < 1.5s)
                features[f'ttc_{body_part}_is_critical'] = int(body_ttc_arr.min() < 1.0)

                # Is this body part in warning zone? (TTC < 3.0s)
                features[f'ttc_{body_part}_is_warning'] = int(body_ttc_arr.min() < 2.5)
            else:
                features[f'ttc_{body_part}_min'] = 999.0
                features[f'ttc_{body_part}_mean'] = 999.0
                features[f'ttc_{body_part}_closest_link'] = 0
                features[f'ttc_{body_part}_is_critical'] = 0
                features[f'ttc_{body_part}_is_warning'] = 0

        # Global TTC statistics (across all body parts and robot links)
        if len(all_ttc_values) > 0:
            all_ttc_arr = np.array(all_ttc_values)

            # Most critical TTC across entire human-robot system
            features['ttc_global_min'] = all_ttc_arr.min()

            # Average TTC across all collision pairs
            features['ttc_global_mean'] = all_ttc_arr.mean()

            # Maximum TTC (safest collision pair)
            features['ttc_global_max'] = all_ttc_arr.max()

            # Standard deviation (variation in risk)
            features['ttc_global_std'] = all_ttc_arr.std()

            # Number of body-part/link pairs with critical TTC (< 1.5s)
            features['num_critical_ttc_pairs'] = int(np.sum(all_ttc_arr < 1.0))

            # Number of body-part/link pairs with warning TTC (< 3.0s)
            features['num_warning_ttc_pairs'] = int(np.sum(all_ttc_arr < 2.5))

            # Percentage of collision pairs in critical zone
            features['pct_critical_ttc_pairs'] = features['num_critical_ttc_pairs'] / len(all_ttc_values)

            # Percentage of collision pairs in warning zone
            features['pct_warning_ttc_pairs'] = features['num_warning_ttc_pairs'] / len(all_ttc_values)

            # Find which body part has the most critical TTC
            body_min_ttcs = []
            for body_part in body_parts:
                if f'ttc_{body_part}_min' in features:
                    body_min_ttcs.append(features[f'ttc_{body_part}_min'])
                else:
                    body_min_ttcs.append(999.0)

            if body_min_ttcs:
                most_critical_idx = np.argmin(body_min_ttcs)
                features['most_critical_body_part'] = most_critical_idx  # 0=head, 1=right_hand, etc.
        else:
            # No valid TTC calculations
            features['ttc_global_min'] = 999.0
            features['ttc_global_mean'] = 999.0
            features['ttc_global_max'] = 999.0
            features['ttc_global_std'] = 0.0
            features['num_critical_ttc_pairs'] = 0
            features['num_warning_ttc_pairs'] = 0
            features['pct_critical_ttc_pairs'] = 0.0
            features['pct_warning_ttc_pairs'] = 0.0
            features['most_critical_body_part'] = 0

        # Backward compatibility: overall TTC for min_distance (deprecated but kept)
        if 'min_distance' in window.columns:
            min_distances = window['min_distance'].dropna()

            if len(min_distances) > 1:
                x = np.arange(len(min_distances))
                min_dist_rate = np.polyfit(x, min_distances, 1)[0]
                final_min_distance = min_distances.iloc[-1]

                if min_dist_rate < 0:
                    ttc_min_dist = final_min_distance / (-min_dist_rate)
                    features['ttc_min_distance'] = min(ttc_min_dist, 999.0)
                else:
                    features['ttc_min_distance'] = 999.0
            else:
                features['ttc_min_distance'] = 999.0
        else:
            features['ttc_min_distance'] = 999.0

        return features

    def extract_force_torque_features(self, window: pd.DataFrame) -> Dict:
        """
        Extract external force and torque features

        These features capture physical interactions that may not be
        visible from distance/velocity measurements alone.
        """
        features = {}

        # 1. External force features
        force_cols = ['ext_force_x', 'ext_force_y', 'ext_force_z']
        for col in force_cols:
            if col in window.columns:
                values = window[col].dropna()
                if len(values) > 0:
                    features[f'{col}_mean'] = values.mean()
                    features[f'{col}_max'] = values.max()
                    features[f'{col}_std'] = values.std()
                    features[f'{col}_abs_max'] = values.abs().max()
                else:
                    features[f'{col}_mean'] = 0.0
                    features[f'{col}_max'] = 0.0
                    features[f'{col}_std'] = 0.0
                    features[f'{col}_abs_max'] = 0.0

        # 2. Force magnitude
        if all(col in window.columns for col in force_cols):
            force_mag = np.sqrt(
                window['ext_force_x'].fillna(0)**2 +
                window['ext_force_y'].fillna(0)**2 +
                window['ext_force_z'].fillna(0)**2
            )
            features['ext_force_magnitude_mean'] = force_mag.mean()
            features['ext_force_magnitude_max'] = force_mag.max()
            features['ext_force_magnitude_std'] = force_mag.std()

        # 3. External torque features (if available)
        torque_cols = ['ext_torque_x', 'ext_torque_y', 'ext_torque_z']
        if all(col in window.columns for col in torque_cols):
            for col in torque_cols:
                values = window[col].dropna()
                if len(values) > 0:
                    features[f'{col}_mean'] = values.mean()
                    features[f'{col}_max'] = values.max()
                    features[f'{col}_abs_max'] = values.abs().max()

            # Torque magnitude
            torque_mag = np.sqrt(
                window['ext_torque_x'].fillna(0)**2 +
                window['ext_torque_y'].fillna(0)**2 +
                window['ext_torque_z'].fillna(0)**2
            )
            features['ext_torque_magnitude_mean'] = torque_mag.mean()
            features['ext_torque_magnitude_max'] = torque_mag.max()

        return features

    def extract_orientation_features(self, window: pd.DataFrame) -> Dict:
        """
        Extract orientation features from head rotation (Module 3 enhancement)

        These features capture head gaze direction patterns which are important
        for assessing operator awareness of the robot.
        """
        features = {}

        # 1. Head rotation angles (Euler angles in degrees)
        head_rot_cols = ['head_rot_x', 'head_rot_y', 'head_rot_z']

        for col in head_rot_cols:
            if col in window.columns:
                values = window[col].dropna()
                if len(values) > 0:
                    features[f'{col}_mean'] = values.mean()
                    features[f'{col}_std'] = values.std()
                    features[f'{col}_min'] = values.min()
                    features[f'{col}_max'] = values.max()
                    features[f'{col}_range'] = values.max() - values.min()
                else:
                    features[f'{col}_mean'] = np.nan
                    features[f'{col}_std'] = np.nan
                    features[f'{col}_min'] = np.nan
                    features[f'{col}_max'] = np.nan
                    features[f'{col}_range'] = np.nan

        # 2. Head gaze direction statistics (convert Euler angles to gaze vector)
        if all(col in window.columns for col in head_rot_cols):
            head_rot_y = window['head_rot_y'].dropna()
            head_rot_z = window['head_rot_z'].dropna()

            if len(head_rot_y) > 0 and len(head_rot_z) > 0:
                # Convert to radians
                pitch = np.radians(head_rot_y)
                yaw = np.radians(head_rot_z)

                # Compute forward gaze vector for each timestamp
                gaze_x = np.cos(yaw) * np.cos(pitch)
                gaze_y = np.sin(yaw) * np.cos(pitch)
                gaze_z = np.sin(pitch)

                # Gaze direction statistics
                features['head_gaze_x_mean'] = gaze_x.mean()
                features['head_gaze_y_mean'] = gaze_y.mean()
                features['head_gaze_z_mean'] = gaze_z.mean()
                features['head_gaze_x_std'] = gaze_x.std()
                features['head_gaze_y_std'] = gaze_y.std()
                features['head_gaze_z_std'] = gaze_z.std()

                # Overall gaze variance (measure of head movement/stability)
                features['head_gaze_variance'] = (gaze_x.std() + gaze_y.std() + gaze_z.std()) / 3.0

                # Compute alignment with robot direction (if end-effector position available)
                if all(col in window.columns for col in ['ee_pos_x', 'ee_pos_y', 'ee_pos_z',
                                                          'head_x', 'head_y', 'head_z']):
                    # Get head and end-effector positions
                    head_x = window['head_x'].dropna()
                    head_y = window['head_y'].dropna()
                    head_z = window['head_z'].dropna()
                    ee_x = window['ee_pos_x'].dropna()
                    ee_y = window['ee_pos_y'].dropna()
                    ee_z = window['ee_pos_z'].dropna()

                    min_len = min(len(head_x), len(ee_x), len(gaze_x))
                    if min_len > 0:
                        head_x = head_x.iloc[:min_len]
                        head_y = head_y.iloc[:min_len]
                        head_z = head_z.iloc[:min_len]
                        ee_x = ee_x.iloc[:min_len]
                        ee_y = ee_y.iloc[:min_len]
                        ee_z = ee_z.iloc[:min_len]
                        gaze_x_aligned = gaze_x.iloc[:min_len]
                        gaze_y_aligned = gaze_y.iloc[:min_len]
                        gaze_z_aligned = gaze_z.iloc[:min_len]

                        # Direction from head to robot
                        dir_to_robot_x = ee_x.values - head_x.values
                        dir_to_robot_y = ee_y.values - head_y.values
                        dir_to_robot_z = ee_z.values - head_z.values

                        # Normalize direction vectors
                        dir_mag = np.sqrt(dir_to_robot_x**2 + dir_to_robot_y**2 + dir_to_robot_z**2)
                        dir_mag = np.where(dir_mag > 0, dir_mag, 1.0)  # Avoid division by zero

                        dir_to_robot_x_norm = dir_to_robot_x / dir_mag
                        dir_to_robot_y_norm = dir_to_robot_y / dir_mag
                        dir_to_robot_z_norm = dir_to_robot_z / dir_mag

                        # Dot product between gaze and direction to robot (alignment measure)
                        alignment = (gaze_x_aligned.values * dir_to_robot_x_norm +
                                   gaze_y_aligned.values * dir_to_robot_y_norm +
                                   gaze_z_aligned.values * dir_to_robot_z_norm)

                        # Alignment statistics (-1 = looking away, +1 = looking at robot)
                        features['head_gaze_alignment_mean'] = alignment.mean()
                        features['head_gaze_alignment_min'] = alignment.min()
                        features['head_gaze_alignment_std'] = alignment.std()

                        # Percentage of time looking towards robot (alignment > 0.5)
                        features['head_gaze_towards_robot_pct'] = (alignment > 0.5).sum() / len(alignment)
                    else:
                        features['head_gaze_alignment_mean'] = np.nan
                        features['head_gaze_alignment_min'] = np.nan
                        features['head_gaze_alignment_std'] = np.nan
                        features['head_gaze_towards_robot_pct'] = np.nan
                else:
                    features['head_gaze_alignment_mean'] = np.nan
                    features['head_gaze_alignment_min'] = np.nan
                    features['head_gaze_alignment_std'] = np.nan
                    features['head_gaze_towards_robot_pct'] = np.nan
            else:
                # No valid rotation data
                for key in ['head_gaze_x_mean', 'head_gaze_y_mean', 'head_gaze_z_mean',
                           'head_gaze_x_std', 'head_gaze_y_std', 'head_gaze_z_std',
                           'head_gaze_variance', 'head_gaze_alignment_mean',
                           'head_gaze_alignment_min', 'head_gaze_alignment_std',
                           'head_gaze_towards_robot_pct']:
                    features[key] = np.nan
        else:
            # Missing rotation columns
            for col in head_rot_cols:
                features[f'{col}_mean'] = np.nan
                features[f'{col}_std'] = np.nan
                features[f'{col}_min'] = np.nan
                features[f'{col}_max'] = np.nan
                features[f'{col}_range'] = np.nan

            for key in ['head_gaze_x_mean', 'head_gaze_y_mean', 'head_gaze_z_mean',
                       'head_gaze_x_std', 'head_gaze_y_std', 'head_gaze_z_std',
                       'head_gaze_variance', 'head_gaze_alignment_mean',
                       'head_gaze_alignment_min', 'head_gaze_alignment_std',
                       'head_gaze_towards_robot_pct']:
                features[key] = np.nan

        # 3. End-effector orientation (quaternion) - if available
        ee_orient_cols = ['ee_orient_w', 'ee_orient_x', 'ee_orient_y', 'ee_orient_z']
        if all(col in window.columns for col in ee_orient_cols):
            for col in ee_orient_cols:
                values = window[col].dropna()
                if len(values) > 0:
                    features[f'{col}_mean'] = values.mean()
                    features[f'{col}_std'] = values.std()
                else:
                    features[f'{col}_mean'] = np.nan
                    features[f'{col}_std'] = np.nan
        else:
            for col in ee_orient_cols:
                features[f'{col}_mean'] = np.nan
                features[f'{col}_std'] = np.nan

        return features

    def extract_all_features(self, window: pd.DataFrame) -> Dict:
        """Extract all features from a single window"""
        features = {}

        # Extract different feature types
        features.update(self.extract_spatial_features(window))
        features.update(self.extract_kinematic_features(window))
        features.update(self.extract_temporal_features(window))
        features.update(self.extract_ttc_features(window))
        features.update(self.extract_force_torque_features(window))  # Force/torque features
        features.update(self.extract_orientation_features(window))   # NEW: Orientation features

        # Add window metadata
        features['window_center_time'] = window['timestamp'].mean()
        features['scenario'] = window['scenario'].iloc[0]

        return features

    def get_window_label(self, window: pd.DataFrame) -> int:
        """
        Get label for a window

        Strategy: Use the maximum hazard level in the window
        """
        if 'hazard_label' in window.columns:
            return int(window['hazard_label'].max())
        else:
            return 0

    def process_dataframe(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Process entire DataFrame with sliding windows

        Returns:
            features_df: DataFrame with extracted features
            labels: Array of labels
        """
        # Create windows
        windows = self.create_windows(df)
        print(f"Created {len(windows)} windows from {len(df)} samples")

        # Extract features from each window
        feature_list = []
        labels = []

        for window in windows:
            features = self.extract_all_features(window)
            label = self.get_window_label(window)

            feature_list.append(features)
            labels.append(label)

        # Convert to DataFrame
        features_df = pd.DataFrame(feature_list)
        labels = np.array(labels)

        print(f"Extracted {len(features_df.columns)} features per window")

        return features_df, labels

    def process_all_scenarios(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Process all scenarios separately to respect temporal boundaries

        Each scenario is processed independently to avoid creating windows
        that span across different recording sessions.
        """
        all_features = []
        all_labels = []

        for scenario in df['scenario'].unique():
            print(f"\nProcessing scenario: {scenario}")
            scenario_df = df[df['scenario'] == scenario].reset_index(drop=True)

            features_df, labels = self.process_dataframe(scenario_df)

            all_features.append(features_df)
            all_labels.append(labels)

        # Concatenate all scenarios
        final_features = pd.concat(all_features, ignore_index=True)
        final_labels = np.concatenate(all_labels)

        print(f"\n=== Final Dataset ===")
        print(f"Total windows: {len(final_features)}")
        print(f"Total features: {len(final_features.columns)}")
        print(f"Label distribution:")
        unique, counts = np.unique(final_labels, return_counts=True)
        for label, count in zip(unique, counts):
            print(f"  Class {label}: {count} ({100*count/len(final_labels):.2f}%)")

        return final_features, final_labels