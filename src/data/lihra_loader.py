import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
from tqdm import tqdm
import bisect
# from scipy.signal import savgol_filter
from src.data.dynamic_labeling import DynamicSafetyLabeler

class LiHRALoader:
    """Load and parse LiHRA dataset from JSON files"""

    def __init__(self, data_root='data/lihra', cache_dir='data/cache', use_dynamic_labeling=True, save_thresholds_to='dynamic_thresholds.json'):
        self.data_root = Path(data_root)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True, parents=True)
        self.scenarios = [
            'coexistence', 'coexistence_danger',
            'collaboration', 'collaboration_danger',
            'handover', 'handover_danger'
        ]
        self.use_dynamic_labeling = use_dynamic_labeling

        # Initialize dynamic labeler if requested
        if self.use_dynamic_labeling:
            self.dynamic_labeler = DynamicSafetyLabeler(
                T_stop=0.65,              # Total stopping time (reaction + braking)
                d_reach=0.855,            # Robot maximum reach (855mm)
                alpha=1.8,                # Distance curve steepness
                V_min=0.25,               # Min velocity threshold (250mm/s) per ISO 10218
                V_max=1.0,                # Max velocity threshold (1000mm/s) per ISO 15066
                beta=0.75,                # Velocity direction scaling (3/4)
                c= 52.0,                 # Head position curve steepness
                gamma=0.5,                # External force curve steepness
                w1=1.5,                   # Weight for distance module
                w2=1.0,                   # Weight for velocity module
                w3=2.0,                   # Weight for head position module
                w4=1.0,                   # Weight for external force module
                critical_threshold=0.5,   # Risk score threshold for Critical
                warning_threshold=0.42,    # Risk score threshold for Warning
                save_thresholds_to=save_thresholds_to
            )
            print("Using three-module risk-based dynamic safety labeling")
        else:
            self.dynamic_labeler = None
            print("Using static distance-based safety labeling")

    def load_json(self, filepath: Path) -> Dict:
        """Load a single JSON file"""
        try:
            with open(filepath, 'r') as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"Error loading {filepath}: {e}")
            return None

    def get_timestamp_from_filename(self, filename: str) -> int:
        """Extract timestamp from filename (e.g., '1753902320508723517.json' -> 1753902320508723517)"""
        return int(filename.replace('.json', '').replace('_processed', ''))

    def build_timestamp_index(self, file_list: List[Path]) -> Dict[int, List[Tuple[int, Path]]]:
        """
        Build an index mapping seconds -> [(full_timestamp, filepath), ...]

        The first 10 digits of timestamp represent seconds, remaining digits are nanoseconds.
        This allows fast lookup by grouping files that share the same second.

        Example: 1753902320508723517 -> second=1753902320, nanos=508723517
        """
        index = {}
        for filepath in file_list:
            try:
                full_ts = self.get_timestamp_from_filename(filepath.name)
                second = int(str(full_ts)[:10])  # First 10 digits = seconds

                if second not in index:
                    index[second] = []
                index[second].append((full_ts, filepath))
            except (ValueError, IndexError):
                continue

        # Sort each second's entries by full timestamp for faster nearest-neighbor search
        for second in index:
            index[second].sort(key=lambda x: x[0])

        return index

    def find_nearest_file(self, target_timestamp: int, timestamp_index: Dict[int, List[Tuple[int, Path]]],
                          max_diff_ns: int = 100_000_000) -> Path:
        """
        Find file with nearest timestamp using the pre-built index.

        Args:
            target_timestamp: Target timestamp in nanoseconds (e.g., 1753902320508723517)
            timestamp_index: Pre-built index from build_timestamp_index()
            max_diff_ns: Maximum allowed difference in nanoseconds (default: 100ms)

        Returns:
            Path to nearest file, or None if no match within tolerance
        """
        target_second = int(str(target_timestamp)[:10])

        # Gather candidates from adjacent seconds (already sorted within each second)
        candidates = []
        for second in [target_second - 1, target_second, target_second + 1]:
            if second in timestamp_index:
                candidates.extend(timestamp_index[second])

        if not candidates:
            return None

        # Candidates are mostly sorted (sorted within each second bucket)
        # Only need to merge-sort the 3 pre-sorted sublists
        if len(candidates) > 1:
            candidates.sort(key=lambda x: x[0])

        # Extract sorted timestamps
        timestamps = [ts for ts, _ in candidates]

        # Binary search for insertion point
        idx = bisect.bisect_left(timestamps, target_timestamp)

        # Check the two closest candidates (left and right of insertion point)
        best_file = None
        best_diff = float('inf')

        for i in [idx - 1, idx]:
            if 0 <= i < len(candidates):
                ts, filepath = candidates[i]
                diff = abs(ts - target_timestamp)
                if diff < best_diff:
                    best_diff = diff
                    best_file = filepath

        # Only return if within tolerance
        if best_diff <= max_diff_ns:
            return best_file
        return None

    def load_scenario_data(self, scenario: str, use_cache: bool = False) -> pd.DataFrame:
        """
        Load all data for a single scenario and merge into a DataFrame

        Args:
            scenario: Scenario name (e.g., 'coexistence')
            use_cache: If True, load from cached Parquet file if available, otherwise load from JSON

        Returns:
            DataFrame with columns:
                - timestamp: Unix timestamp
                - ee_pos_x, ee_pos_y, ee_pos_z: End-effector position
                - ee_vel_linear_x, ee_vel_linear_y, ee_vel_linear_z: Linear velocity
                - ee_vel_angular_x, ee_vel_angular_y, ee_vel_angular_z: Angular velocity
                - joint_pos_1 to joint_pos_7: Joint positions
                - joint_vel_1 to joint_vel_7: Joint velocities
                - dist_right_hand, dist_head, dist_left_shoulder, dist_left_hand, dist_right_shoulder: Min distances per body part
                - dist_{body_part}_link{1,3,4,5,7,8}: Distances to specific robot links (base, upper arm, elbow, wrist, flange, end-effector)
                - min_distance: Minimum distance across all body parts
                - hazard_distance_right_hand, etc.: Hazard labels per body part
                - scenario: Scenario name
        """
        # Try to load from cache
        cache_file = self.cache_dir / f'{scenario}_processed.parquet'

        if use_cache and cache_file.exists():
            print(f"Loading {scenario} from cache: {cache_file}")
            return pd.read_parquet(cache_file)

        # Load from JSON files
        print(f"Loading {scenario} from JSON files (this may take a while)...")
        scenario_path = self.data_root / scenario

        # Load forward kinematics data
        fk_path = scenario_path / 'hazard_estimation' / '00_forward_kinematics'
        fk_files = sorted(fk_path.glob('*_processed.json'))

        # Build timestamp indexes for fast lookup
        print(f"Building timestamp indexes for {scenario}...")
        dist_path = scenario_path / 'hazard_estimation' / '01_distances'
        dist_files = list(dist_path.glob('*_processed.json'))
        dist_index = self.build_timestamp_index(dist_files)

        hazard_path = scenario_path / 'hazard_estimation' / 'hazard_labels'
        hazard_files = list(hazard_path.glob('*.json'))
        hazard_index = self.build_timestamp_index(hazard_files)

        lidar_path = scenario_path / 'lidar' / 'labels'

        data_records = []

        print(f"Loading scenario: {scenario}")
        sample_index = 0  # Track sample index for collision detection
        for fk_file in tqdm(fk_files, desc=f"Processing {scenario}"):
            fk_data = self.load_json(fk_file)
            if fk_data is None:
                continue

            # Extract timestamp from filename
            timestamp_str = fk_file.stem.replace('_processed', '')

            # Create record with forward kinematics data
            record = {
                'timestamp': fk_data['timestamp'],
                'timestamp_ns': int(timestamp_str),
                'scenario': scenario,
                'sample_index': sample_index,  # Add sample index
            }

            sample_index += 1  # Increment sample counter

            # End-effector position
            if 'end_effector_position' in fk_data:
                ee_pos = fk_data['end_effector_position']
                record['ee_pos_x'] = ee_pos['x']
                record['ee_pos_y'] = ee_pos['y']
                record['ee_pos_z'] = ee_pos['z']

            # End-effector orientation (quaternion)
            if 'end_effector_orientation' in fk_data:
                ee_orient = fk_data['end_effector_orientation']
                record['ee_orient_w'] = ee_orient['w']
                record['ee_orient_x'] = ee_orient['x']
                record['ee_orient_y'] = ee_orient['y']
                record['ee_orient_z'] = ee_orient['z']

            # Cartesian velocity
            if 'cartesian_velocity' in fk_data:
                cart_vel = fk_data['cartesian_velocity']
                if 'linear' in cart_vel:
                    record['ee_vel_linear_x'] = cart_vel['linear'][0]
                    record['ee_vel_linear_y'] = cart_vel['linear'][1]
                    record['ee_vel_linear_z'] = cart_vel['linear'][2]
                if 'angular' in cart_vel:
                    record['ee_vel_angular_x'] = cart_vel['angular'][0]
                    record['ee_vel_angular_y'] = cart_vel['angular'][1]
                    record['ee_vel_angular_z'] = cart_vel['angular'][2]

            # Joint positions
            if 'joint_positions' in fk_data:
                joint_pos = fk_data['joint_positions']
                for i in range(1, 8):
                    record[f'joint_pos_{i}'] = joint_pos.get(f'panda_joint{i}', 0.0)

            # Joint velocities
            if 'joint_velocities' in fk_data:
                joint_vel = fk_data['joint_velocities']
                for i in range(1, 8):
                    record[f'joint_vel_{i}'] = joint_vel.get(f'panda_joint{i}', 0.0)

            # Load corresponding distance data using nearest timestamp match
            target_timestamp = int(timestamp_str)
            dist_file = self.find_nearest_file(target_timestamp, dist_index)
            dist_data = self.load_json(dist_file) if dist_file else None

            # Load min_distances (minimum distance per body part across all robot links)
            if dist_data and 'min_distances' in dist_data:
                min_dist = dist_data['min_distances']
                record['dist_right_hand'] = min_dist.get('right_hand-panda_link8', np.nan)
                record['dist_head'] = min_dist.get('head-panda_link8', np.nan)
                record['dist_left_shoulder'] = min_dist.get('left_shoulder-panda_link8', np.nan)
                record['dist_left_hand'] = min_dist.get('left_hand-panda_link8', np.nan)
                record['dist_right_shoulder'] = min_dist.get('right_shoulder-panda_link8', np.nan)

                # Compute minimum distance across all body parts and track which body part is closest
                distances_dict = {
                    'right_hand': record['dist_right_hand'],
                    'left_hand': record['dist_left_hand'],
                    'head': record['dist_head'],
                    'left_shoulder': record['dist_left_shoulder'],
                    'right_shoulder': record['dist_right_shoulder']
                }

                # Filter out NaN values
                valid_distances = {k: v for k, v in distances_dict.items() if not np.isnan(v)}

                if valid_distances:
                    # Find which body part has minimum distance
                    closest_part = min(valid_distances, key=valid_distances.get)
                    record['min_distance'] = valid_distances[closest_part]
                    record['closest_body_part_name'] = closest_part
                else:
                    record['min_distance'] = np.nan
                    record['closest_body_part_name'] = 'unknown'

            # Load distances to specific robot links (for multi-link analysis)
            if dist_data and 'distances' in dist_data:
                all_distances = dist_data['distances']

                # Body parts to track
                body_parts = ['right_hand', 'head', 'left_shoulder', 'left_hand', 'right_shoulder']

                # Important robot links to track (skipping redundant links 2 and 6):
                # - link1: Base/shoulder (link2 is identical, so skip it)
                # - link3: Upper arm (farthest point, indicates arm extension)
                # - link4: Elbow (mid-arm collision point)
                # - link5: Wrist segment (link6 is identical, so skip it)
                # - link7: Flange (near end-effector)
                # - link8: End-effector/hand (usually closest point)
                important_links = [1, 3, 4, 5, 7, 8]

                for body_part in body_parts:
                    for link_num in important_links:
                        key = f'{body_part} - panda_link{link_num}'
                        value = all_distances.get(key, np.nan)
                        record[f'dist_{body_part}_link{link_num}'] = value

            # Load corresponding hazard labels using nearest timestamp match
            hazard_file = self.find_nearest_file(target_timestamp, hazard_index)
            hazard_data = self.load_json(hazard_file) if hazard_file else None
            if hazard_data:
                # Extract distance hazards (per body part)
                if 'distance_hazard' in hazard_data:
                    dist_hazard = hazard_data['distance_hazard']
                    record['hazard_distance_right_hand'] = dist_hazard.get('right_hand-panda_link8', 0.0)
                    record['hazard_distance_head'] = dist_hazard.get('head-panda_link8', 0.0)
                    record['hazard_distance_left_shoulder'] = dist_hazard.get('left_shoulder-panda_link8', 0.0)
                    record['hazard_distance_left_hand'] = dist_hazard.get('left_hand-panda_link8', 0.0)
                    record['hazard_distance_right_shoulder'] = dist_hazard.get('right_shoulder-panda_link8', 0.0)

                # Extract velocity hazard (global, applies to robot)
                if 'velocity_hazard' in hazard_data:
                    record['hazard_velocity'] = hazard_data['velocity_hazard']
                else:
                    record['hazard_velocity'] = None

                # Extract missing data flag (if present)
                if 'missing_data' in hazard_data:
                    record['hazard_missing_data'] = hazard_data['missing_data']
                else:
                    record['hazard_missing_data'] = False

            # Create 3-class hazard label based on workspace zones
            # Aligned with feature_extractor.py thresholds:
            # - Safe: min_distance >= 0.9m
            # - Warning: 0.3m <= min_distance < 0.9m
            # - Critical: min_distance < 0.2m
            DIST_CRITICAL = 0.3  # meters
            DIST_WARNING = 0.8   # meters

            if 'min_distance' in record and not np.isnan(record['min_distance']):
                min_dist = record['min_distance']
                if min_dist < DIST_CRITICAL:
                    record['hazard_label'] = 2  # Critical
                elif min_dist < DIST_WARNING:
                    record['hazard_label'] = 1  # Warning
                else:
                    record['hazard_label'] = 0  # Safe
            else:
                # No distance data - assume safe
                record['hazard_label'] = 0

            # Load corresponding human body part positions from LiDAR labels
            # Distance and LiDAR files share the same timestamp, so reuse it
            lidar_data = None
            if dist_file:
                # Extract timestamp from distance file (remove '_processed' suffix)
                matched_timestamp = dist_file.stem.replace('_processed', '')
                lidar_label_file = lidar_path / f'{matched_timestamp}.json'
                if lidar_label_file.exists():
                    lidar_data = self.load_json(lidar_label_file)

            if lidar_data and 'objects' in lidar_data:
                # Extract human body part positions and rotations
                body_parts = ['right_hand', 'left_hand', 'head', 'left_shoulder', 'right_shoulder']

                for obj in lidar_data['objects']:
                    part_name = obj.get('name', '')
                    if part_name in body_parts:
                        # Extract position
                        if 'translation' in obj:
                            trans = obj['translation']
                            record[f'{part_name}_x'] = trans.get('x', np.nan)
                            record[f'{part_name}_y'] = trans.get('y', np.nan)
                            record[f'{part_name}_z'] = trans.get('z', np.nan)

                        # Extract rotation (Euler angles in degrees)
                        if 'rotation' in obj:
                            rot = obj['rotation']
                            record[f'{part_name}_rot_x'] = rot.get('x', np.nan)
                            record[f'{part_name}_rot_y'] = rot.get('y', np.nan)
                            record[f'{part_name}_rot_z'] = rot.get('z', np.nan)

                # Calculate human center-of-mass (average of all body part positions)
                x_positions = [record.get(f'{part}_x', np.nan) for part in body_parts]
                y_positions = [record.get(f'{part}_y', np.nan) for part in body_parts]
                z_positions = [record.get(f'{part}_z', np.nan) for part in body_parts]

                # Filter out NaN values
                x_valid = [x for x in x_positions if not np.isnan(x)]
                y_valid = [y for y in y_positions if not np.isnan(y)]
                z_valid = [z for z in z_positions if not np.isnan(z)]

                if x_valid and y_valid and z_valid:
                    record['human_com_x'] = np.mean(x_valid)
                    record['human_com_y'] = np.mean(y_valid)
                    record['human_com_z'] = np.mean(z_valid)
                else:
                    record['human_com_x'] = np.nan
                    record['human_com_y'] = np.nan
                    record['human_com_z'] = np.nan

            data_records.append(record)

        # Load external force estimates (aggregated data for entire scenario)
        force_file = scenario_path / 'external_force_estimates' / 'external_forces' / 'external_force_estimates.json'
        force_data = self.load_json(force_file)

        if force_data and len(data_records) > 0:
            # External force data is stored as time-series arrays
            # We need to align them with our timestamped data
            n_force_samples = len(force_data.get('force_x', []))

            if n_force_samples > 0:
                # Create mapping: assuming force data is sampled at same rate as robot data
                # and starts at the same time
                for i, record in enumerate(data_records):
                    if i < n_force_samples:
                        record['ext_force_x'] = force_data['force_x'][i] if 'force_x' in force_data else np.nan
                        record['ext_force_y'] = force_data['force_y'][i] if 'force_y' in force_data else np.nan
                        record['ext_force_z'] = force_data['force_z'][i] if 'force_z' in force_data else np.nan

                        if 'torque_x' in force_data:
                            record['ext_torque_x'] = force_data['torque_x'][i]
                            record['ext_torque_y'] = force_data['torque_y'][i]
                            record['ext_torque_z'] = force_data['torque_z'][i]
                    else:
                        record['ext_force_x'] = np.nan
                        record['ext_force_y'] = np.nan
                        record['ext_force_z'] = np.nan

        # Convert to DataFrame and sort by timestamp
        df = pd.DataFrame(data_records)
        if len(df) > 0:
            df = df.sort_values('timestamp').reset_index(drop=True)

            # Apply dynamic labeling if enabled
            if self.use_dynamic_labeling:
                df = self._apply_dynamic_labeling(df)

        # Save to cache
        if use_cache and len(df) > 0:
            print(f"Saving {scenario} to cache: {cache_file}")
            df.to_parquet(cache_file, compression='snappy', index=False)

        return df

    def _apply_dynamic_labeling(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply ISO/TS 15066-compliant dynamic safety labeling

        Computes:
        1. Velocity for each body part from consecutive positions
        2. Robot end-effector velocity magnitude
        3. Dynamic safety labels using velocity of the closest body part

        Args:
            df: DataFrame with robot and human position/velocity data

        Returns:
            DataFrame with updated 'hazard_label' column
        """
        # Body parts to track
        body_parts = ['right_hand', 'left_hand', 'head', 'left_shoulder', 'right_shoulder']

        # Compute velocity for each body part using finite differences
        # v(t) ≈ [pos(t) - pos(t-1)] / Δt

        if 'timestamp' in df.columns:
            # Timestamps are already in seconds (not nanoseconds)
            dt = df['timestamp'].diff()

            for part in body_parts:
                x_col = f'{part}_x'
                y_col = f'{part}_y'
                z_col = f'{part}_z'
                vel_col = f'{part}_velocity'

                # Initialize velocity column
                df[vel_col] = 0.0

                if x_col in df.columns and y_col in df.columns and z_col in df.columns:
                    # Compute displacement between consecutive frames
                    dx = df[x_col].diff()
                    dy = df[y_col].diff()
                    dz = df[z_col].diff()

                    # Velocity magnitude: v = sqrt(dx² + dy² + dz²) / dt
                    displacement = np.sqrt(dx**2 + dy**2 + dz**2)
                    df[vel_col] = (displacement / dt).fillna(0.0)
                    # print(f"Computed velocity {displacement/dt}")

                    # Clip unrealistic velocities (humans don't move > 5 m/s in HRI scenarios)
                    df[vel_col] = df[vel_col]#.clip(upper=5.0)

        # Also compute COM velocity for reference (not used in labeling)
        df['human_com_velocity'] = 0.0
        if 'human_com_x' in df.columns and 'timestamp' in df.columns:
            # Timestamps are already in seconds
            dt = df['timestamp'].diff()
            dx = df['human_com_x'].diff()
            dy = df['human_com_y'].diff()
            dz = df['human_com_z'].diff()
            displacement = np.sqrt(dx**2 + dy**2 + dz**2)
            df['human_com_velocity'] = (displacement / dt).fillna(0.0)#.clip(upper=5.0)


        # Compute robot end-effector velocity magnitude
        df['robot_ee_velocity'] = 0.0
        if 'ee_vel_linear_x' in df.columns:
            vx = df['ee_vel_linear_x'].fillna(0.0)
            vy = df['ee_vel_linear_y'].fillna(0.0)
            vz = df['ee_vel_linear_z'].fillna(0.0)
            df['robot_ee_velocity'] = np.sqrt(vx**2 + vy**2 + vz**2)

        # Compute external force magnitude and derivative for collision detection
        df['ext_force_magnitude'] = 0.0
        df['ext_force_derivative'] = 0.0
        if 'ext_force_x' in df.columns and 'ext_force_y' in df.columns and 'ext_force_z' in df.columns:
            # Compute force magnitude from components
            fx = df['ext_force_x'].fillna(0.0)
            fy = df['ext_force_y'].fillna(0.0)
            fz = df['ext_force_z'].fillna(0.0)
            df['ext_force_magnitude'] = np.sqrt(fx**2 + fy**2 + fz**2)

            # Compute derivative (rate of change) to detect sudden spikes
            # Derivative = force[i] - force[i-1]
            df['ext_force_derivative'] = df['ext_force_magnitude'].diff().fillna(0.0)

        # Apply dynamic labeling with LiHRA hazard exploitation
        print(f"  Applying hybrid PSD/DSD + LiHRA hazard + force spike labeling to {len(df)} frames...")
        print(f"  Using per-body-part velocities, LiHRA distance/velocity hazards, and force derivatives")

        # Initialize tracking columns
        df['closest_body_part_velocity'] = 0.0
        df['hazard_source_bodypart'] = 'unknown'
        df['label_distance_component'] = 0  # For analysis
        df['label_velocity_component'] = 0  # For analysis

        for idx in range(len(df)):
            v_robot = df.loc[idx, 'robot_ee_velocity']

            # Get timestamp for this sample
            timestamp = df.loc[idx, 'timestamp'] if 'timestamp' in df.columns else None

            # Get scenario and sample_index for external force detection
            scenario = df.loc[idx, 'scenario'] if 'scenario' in df.columns else None
            sample_index = df.loc[idx, 'sample_index'] if 'sample_index' in df.columns else None

            # Get robot end-effector position and velocity vectors
            ee_pos = np.array([
                df.loc[idx, 'ee_pos_x'] if 'ee_pos_x' in df.columns else 0.0,
                df.loc[idx, 'ee_pos_y'] if 'ee_pos_y' in df.columns else 0.0,
                df.loc[idx, 'ee_pos_z'] if 'ee_pos_z' in df.columns else 0.0
            ])

            v_robot_vec = np.array([
                df.loc[idx, 'ee_vel_linear_x'] if 'ee_vel_linear_x' in df.columns else 0.0,
                df.loc[idx, 'ee_vel_linear_y'] if 'ee_vel_linear_y' in df.columns else 0.0,
                df.loc[idx, 'ee_vel_linear_z'] if 'ee_vel_linear_z' in df.columns else 0.0
            ])

            # Get human head position for Module 3 (head position hazard)
            head_x = df.loc[idx, 'head_x'] if 'head_x' in df.columns else np.nan
            head_y = df.loc[idx, 'head_y'] if 'head_y' in df.columns else np.nan
            head_z = df.loc[idx, 'head_z'] if 'head_z' in df.columns else np.nan

            # Check if human is in scene (has valid head position)
            human_in_scene = not (pd.isna(head_x) or pd.isna(head_y) or pd.isna(head_z))

            if human_in_scene:
                head_pos = np.array([head_x, head_y, head_z])

                # Compute p_ref: vector from human head to robot end-effector
                p_ref = ee_pos - head_pos

                # Get head orientation (Euler angles in degrees) and convert to forward gaze vector
                head_rot_x = df.loc[idx, 'head_rot_x'] if 'head_rot_x' in df.columns else np.nan
                head_rot_y = df.loc[idx, 'head_rot_y'] if 'head_rot_y' in df.columns else np.nan
                head_rot_z = df.loc[idx, 'head_rot_z'] if 'head_rot_z' in df.columns else np.nan

                # Convert Euler angles to forward direction vector
                # Assuming rotation order: XYZ (roll-pitch-yaw)
                # Forward direction in local frame is typically +X or +Z depending on convention
                # We'll use a simple approximation: forward = [cos(yaw)*cos(pitch), sin(yaw)*cos(pitch), sin(pitch)]
                if not (pd.isna(head_rot_x) or pd.isna(head_rot_y) or pd.isna(head_rot_z)):
                    # Convert degrees to radians
                    pitch = np.radians(head_rot_y)
                    yaw = np.radians(head_rot_z)

                    # Compute forward direction (gaze vector)
                    p_orient = np.array([
                        np.cos(yaw) * np.cos(pitch),
                        np.sin(yaw) * np.cos(pitch),
                        np.sin(pitch)
                    ])
                else:
                    # Fallback: assume looking towards robot
                    if np.linalg.norm(p_ref) > 0:
                        p_orient = p_ref / np.linalg.norm(p_ref)  # Normalized direction to robot
                    else:
                        p_orient = np.array([1.0, 0.0, 0.0])  # Default forward direction
            else:
                # No human detected in scene - set placeholders (will be treated as Safe)
                p_ref = None
                p_orient = None

            # Per-body-part labeling
            part_labels = []
            part_names = []
            part_distances = []

            # If human not in scene, automatically assign Safe label
            if not human_in_scene:
                df.loc[idx, 'hazard_label'] = 0  # Safe
                df.loc[idx, 'hazard_source_bodypart'] = 'none'
                df.loc[idx, 'closest_body_part_velocity'] = 0.0
            else:
                # Human in scene - perform per-body-part labeling
                for part in body_parts:
                    dist_col = f'dist_{part}'

                    # Check if we have all required data
                    if dist_col not in df.columns:
                        continue

                    part_dist = df.loc[idx, dist_col]

                    # Skip if missing critical data
                    if pd.isna(part_dist) or pd.isna(v_robot):
                        continue

                    # Get body part position
                    part_pos = np.array([
                        df.loc[idx, f'{part}_x'] if f'{part}_x' in df.columns else 0.0,
                        df.loc[idx, f'{part}_y'] if f'{part}_y' in df.columns else 0.0,
                        df.loc[idx, f'{part}_z'] if f'{part}_z' in df.columns else 0.0
                    ])

                    # Compute d_vec: direction vector from robot to human body part
                    d_vec = part_pos - ee_pos

                    # Assign label using four-module risk assessment
                    part_label = self.dynamic_labeler.assign_label(
                        d_H=part_dist,
                        v_robot_magnitude=v_robot,
                        v_robot_vec=v_robot_vec,
                        d_vec=d_vec,
                        p_ref=p_ref,
                        p_orient=p_orient,
                        timestamp=timestamp,
                        scenario=scenario,
                        sample_index=sample_index
                    )

                    part_labels.append(part_label)
                    part_names.append(part)
                    part_distances.append(part_dist)

                    # Store per-part label for analysis
                    df.loc[idx, f'label_{part}'] = part_label

                # Aggregate across body parts: use MAXIMUM severity (only if human in scene)
                if part_labels:
                    final_label = max(part_labels)

                    # Track which body part is driving the hazard
                    if final_label > 0:
                        # Find body part with highest label
                        max_label_idx = part_labels.index(max(part_labels))
                        hazard_source = part_names[max_label_idx]
                        hazard_source_vel = df.loc[idx, f'{hazard_source}_velocity']
                    else:
                        # All safe, track closest body part
                        min_dist_idx = part_distances.index(min(part_distances))
                        hazard_source = part_names[min_dist_idx]
                        hazard_source_vel = df.loc[idx, f'{hazard_source}_velocity']

                    df.loc[idx, 'hazard_label'] = final_label
                    df.loc[idx, 'hazard_source_bodypart'] = hazard_source
                    df.loc[idx, 'closest_body_part_velocity'] = hazard_source_vel

                else:
                    # Human in scene but no valid body part data, use fallback with min_distance
                    min_distance = df.loc[idx, 'min_distance']

                    if not pd.isna(min_distance):
                        # Fallback labeling (without head position data)
                        label = self.dynamic_labeler.assign_label(
                            d_H=min_distance,
                            v_robot_magnitude=v_robot,
                            v_robot_vec=v_robot_vec,
                            d_vec=None,  # No direction information
                            p_ref=None,  # No head position information
                            p_orient=None,
                            timestamp=timestamp,
                            scenario=scenario,
                            sample_index=sample_index
                        )

                        df.loc[idx, 'hazard_label'] = label
                        df.loc[idx, 'closest_body_part_velocity'] = 0.0
                    else:
                        # Human supposedly in scene but no distance data - treat as Safe
                        df.loc[idx, 'hazard_label'] = 0
                        df.loc[idx, 'closest_body_part_velocity'] = 0.0

        # Report label distribution
        label_counts = df['hazard_label'].value_counts().sort_index()
        print(f"  Three-module risk labeling complete:")
        for label, count in label_counts.items():
            label_name = ['Safe', 'Warning', 'Critical'][int(label)]
            print(f"    {label_name}: {count} ({100*count/len(df):.1f}%)")

        # Report which body parts were hazard sources
        if 'hazard_source_bodypart' in df.columns:
            print(f"\n  Hazard-driving body parts:")
            source_counts = df['hazard_source_bodypart'].value_counts()
            for part, count in source_counts.head(5).items():
                print(f"    {part}: {count} ({100*count/len(df):.1f}%)")

        return df

    def load_all_scenarios(self, use_cache: bool = False) -> pd.DataFrame:
        """
        Load all scenarios and concatenate into single DataFrame

        Args:
            use_cache: If True, load from cached Parquet file if available

        Returns:
            DataFrame with all scenarios concatenated
        """
        # Try to load from cache
        cache_file = self.cache_dir / 'all_scenarios_processed.parquet'

        if use_cache and cache_file.exists():
            print(f"Loading all scenarios from cache: {cache_file}")
            return pd.read_parquet(cache_file)

        # Load each scenario
        print("Loading all scenarios from JSON files...")
        all_data = []

        for scenario in self.scenarios:
            df = self.load_scenario_data(scenario, use_cache=use_cache)
            if len(df) > 0:
                all_data.append(df)

        # Concatenate all scenarios
        full_df = pd.concat(all_data, ignore_index=True)

        print(f"\nTotal samples loaded: {len(full_df)}")
        print(f"Scenarios: {full_df['scenario'].unique()}")

        # Save to cache
        if use_cache and len(full_df) > 0:
            print(f"Saving all scenarios to cache: {cache_file}")
            full_df.to_parquet(cache_file, compression='snappy', index=False)

        return full_df

    def clear_cache(self, scenario: str = None):
        """
        Clear cached Parquet files

        Args:
            scenario: If specified, clear only that scenario's cache.
                     If None, clear all caches.
        """
        if scenario:
            cache_file = self.cache_dir / f'{scenario}_processed.parquet'
            if cache_file.exists():
                cache_file.unlink()
                print(f"✓ Cleared cache for {scenario}")
            else:
                print(f"No cache found for {scenario}")
        else:
            # Clear all caches
            cache_files = list(self.cache_dir.glob('*.parquet'))
            if cache_files:
                for cache_file in cache_files:
                    cache_file.unlink()
                print(f"✓ Cleared {len(cache_files)} cache file(s)")
            else:
                print("No cache files found")

    def list_cache(self):
        """List all cached files with their sizes"""
        cache_files = list(self.cache_dir.glob('*.parquet'))

        if not cache_files:
            print("No cache files found")
            return

        print(f"\nCached files in {self.cache_dir}:")
        print(f"{'File':<40} {'Size':>15}")
        print("=" * 60)

        total_size = 0
        for cache_file in sorted(cache_files):
            size_bytes = cache_file.stat().st_size
            size_mb = size_bytes / (1024 * 1024)
            total_size += size_bytes
            print(f"{cache_file.name:<40} {size_mb:>12.2f} MB")

        print("=" * 60)
        print(f"{'Total':<40} {total_size/(1024*1024):>12.2f} MB")