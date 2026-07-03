"""
Four-Module Risk-Based Dynamic Safety Labeling

This module implements a weighted risk assessment approach using:
- Module 1: Distance-based hazard (rD)
- Module 2: Velocity-based hazard (rV)
- Module 3: Position of Human Head hazard (rPHH)
- Module 4: External Force hazard (rF)

Final risk score: R_total = (w1*rD + w2*rV + w3*rPHH + w4*rF) / (w1 + w2 + w3 + w4)
"""

import numpy as np
import json
from pathlib import Path
from typing import Dict, Tuple, List, Optional
from src.data.external_force_detection import ExternalForceDetection



class DynamicSafetyLabeler:
    """
    Compute safety labels based on four-module risk assessment:
    1. Distance-based hazard (rD)
    2. Velocity-based hazard (rV)
    3. Position of Human Head hazard (rPHH)
    4. External Force hazard (rF)
    """

    def __init__(self,
                 T_stop: float = 0.75,          # Total stopping time (T_r + T_s)
                 d_reach: float = 0.855,         # Robot maximum reach (855mm)
                 alpha: float = 1.0,             # Distance curve steepness
                 V_min: float = 0.10,            # Min velocity threshold (m/s)
                 V_max: float = 1.0,             # Max velocity threshold (m/s)
                 beta: float = 0.75,             # Velocity scaling factor (3/4)
                 c: float = 45.0,                # Head position curve steepness
                 gamma: float = 0.5,             # External force curve steepness
                 w1: float = 1.0,                # Weight for distance module
                 w2: float = 1.0,                # Weight for velocity module
                 w3: float = 1.5,                # Weight for head position module
                 w4: float = 2.0,                # Weight for external force module
                 critical_threshold: float = 0.7,  # Threshold for Critical label
                 warning_threshold: float = 0.3,   # Threshold for Warning label
                 data_root: str = 'data/lihra',  # Root directory for LiHRA data
                 save_thresholds_to: str = "dynamic_thresholds.json"):
        """
        Initialize four-module risk-based safety labeler

        Args:
            T_stop: Total stopping time (reaction + braking) in seconds
            d_reach: Robot maximum reach radius in meters
            alpha: Steepness of distance-based hazard curve
            V_min: Minimum velocity threshold (m/s) per ISO 10218
            V_max: Maximum velocity threshold (m/s) per ISO 15066
            beta: Scaling factor for velocity direction component (3/4)
            c: Steepness of head position hazard curve
            gamma: Steepness of external force hazard curve
            w1: Weight for distance-based hazard
            w2: Weight for velocity-based hazard
            w3: Weight for head position hazard
            w4: Weight for external force hazard
            critical_threshold: Risk score threshold for Critical label (0-1)
            warning_threshold: Risk score threshold for Warning label (0-1)
            data_root: Root directory for LiHRA dataset
            save_thresholds_to: Optional path to JSON file to save parameters
        """
        # Module parameters
        self.T_stop = T_stop
        self.d_reach = d_reach
        self.alpha = alpha
        self.V_min = V_min
        self.V_max = V_max
        self.beta = beta
        self.c = c
        self.gamma = gamma

        # Module weights
        self.w1 = w1
        self.w2 = w2
        self.w3 = w3
        self.w4 = w4
        self.weight_sum = w1 + w2 + w3 + w4

        # Labeling thresholds
        self.critical_threshold = critical_threshold
        self.warning_threshold = warning_threshold

        self.save_thresholds_to = save_thresholds_to
        self.threshold_records: List[Dict] = []

        # External force detection
        self.data_root = data_root
        self.collision_events_cache: Dict[str, List[Tuple[int, float]]] = {}

        # Print configuration
        print(f"\n{'='*70}")
        print("Four-Module Risk-Based Safety Labeling Configuration")
        print(f"{'='*70}")
        print(f"\nModule 1: Distance-Based Hazard (rD)")
        print(f"  T_stop (reaction + braking): {self.T_stop:.3f} s")
        print(f"  d_reach (robot max reach): {self.d_reach:.3f} m ({self.d_reach*1000:.0f} mm)")
        print(f"  alpha (curve steepness): {self.alpha:.2f}")

        print(f"\nModule 2: Velocity-Based Hazard (rV)")
        print(f"  V_min (ISO 10218): {self.V_min:.3f} m/s ({self.V_min*1000:.0f} mm/s)")
        print(f"  V_max (ISO 15066): {self.V_max:.3f} m/s ({self.V_max*1000:.0f} mm/s)")
        print(f"  beta (direction scaling): {self.beta:.2f} (3/4)")

        print(f"\nModule 3: Position of Human Head (rPHH)")
        print(f"  c (curve steepness): {self.c:.1f}")

        print(f"\nModule 4: External Force Hazard (rF)")
        print(f"  gamma (curve steepness): {self.gamma:.2f}")

        print(f"\nModule Weights:")
        print(f"  w1 (distance): {self.w1:.1f}")
        print(f"  w2 (velocity): {self.w2:.1f}")
        print(f"  w3 (head position): {self.w3:.1f}")
        print(f"  w4 (external force): {self.w4:.1f}")
        print(f"  Total weight sum: {self.weight_sum:.1f}")

        print(f"\nRisk Score Thresholds:")
        print(f"  Critical: R >= {self.critical_threshold:.2f}")
        print(f"  Warning:  {self.warning_threshold:.2f} <= R < {self.critical_threshold:.2f}")
        print(f"  Safe:     R < {self.warning_threshold:.2f}")

        if save_thresholds_to:
            print(f"\nSaving configuration to: {save_thresholds_to}")
        print(f"{'='*70}\n")

    def compute_distance_hazard(self, d_H: float, v_robot: float) -> float:
        """
        Module 1: Distance-based hazard (rD)

        Formula:
        - if d_H <= d_min: rD = 1.0 (warning: at minimum safe distance)
        - if d_min < d_H <= d_reach: rD = exp(-alpha * (d_H - d_min)) (critical distance)
        - if d_H > d_reach: rD = 0.0 (safe: outside robot reach)

        Args:
            d_H: Current distance between human and robot (m)
            v_robot: Robot velocity magnitude (m/s)

        Returns:
            Distance-based hazard score (0.0 to 1.0)
        """
        # Compute minimum safe distance based on robot stopping capability
        d_min = v_robot * self.T_stop

        if d_H <= d_min:
            # At or below minimum safe distance
            return 1.0
        elif d_H >= self.d_reach:
            # Outside robot's reach - safe
            return 0.0
        else:
            # Within reach but above minimum - exponential decay
            return np.exp(-self.alpha * (d_H - d_min))

    def compute_velocity_hazard(self,
                                v_robot_vec: np.ndarray,
                                d_vec: np.ndarray) -> float:
        """
        Module 2: Velocity-based hazard (rV)

        Formula:
        rV = beta * r_v + (1-beta) * r_v_direct

        Where:
        - if v_robot < V_min: r_v = 0
        - else: kv = 1/(V_max - V_min)^2; r_v = kv * (v_robot - V_min)^2
        - cos_theta = dot(v_robot, d) / (|v_robot| * |d|)
        - r_v_direct = (1 + cos_theta) / 2

        Args:
            v_robot_vec: Robot velocity vector (3D: [vx, vy, vz])
            d_vec: Direction vector from robot to human (3D: [dx, dy, dz])

        Returns:
            Velocity-based hazard score (0.0 to 1.0)
        """
        # Compute robot velocity magnitude
        v_robot = np.linalg.norm(v_robot_vec)

        # Component 1: Velocity magnitude hazard (r_v)
        if v_robot < self.V_min:
            r_v = 0.0
        else:
            kv = 1.0 / ((self.V_max - self.V_min) ** 2)
            r_v = kv * ((v_robot - self.V_min) ** 2)

        # Component 2: Velocity direction hazard (r_v_direct)
        d_magnitude = np.linalg.norm(d_vec)

        if v_robot > 0 and d_magnitude > 0:
            # Compute cosine of angle between velocity and direction vectors
            cos_theta = np.dot(v_robot_vec, d_vec) / (v_robot * d_magnitude)
            # Normalize to [0, 1]: -1 (away) → 0, +1 (towards) → 1
            r_v_direct = (1.0 + cos_theta) / 2.0
        else:
            # Stationary robot or zero distance
            r_v_direct = 0.0

        # Weighted combination
        rV = self.beta * r_v + (1.0 - self.beta) * r_v_direct

        return rV

    def compute_head_position_hazard(self,
                                     p_ref: np.ndarray,
                                     p_orient: np.ndarray) -> float:
        """
        Module 3: Position of Human Head hazard (rPHH)

        Formula:
        rPHH = 1 - exp(-(PHH/c)^2)
        PHH = arccos(dot(p_ref, p_orient) / (|p_ref| * |p_orient|))

        The hazard increases when the human is NOT looking at the robot (large angle).
        - PHH ≈ 0° (looking at robot) → low hazard
        - PHH ≈ 90° (looking away) → medium hazard
        - PHH ≈ 180° (looking opposite direction) → high hazard

        Args:
            p_ref: Vector from human head to robot's end-effector (3D position-based)
            p_orient: Forward gaze direction vector of human's head (3D orientation-based,
                     typically computed from head rotation Euler angles or quaternion)

        Returns:
            Head position-based hazard score (0.0 to 1.0)
        """
        # Compute magnitudes
        p_ref_mag = np.linalg.norm(p_ref)
        p_orient_mag = np.linalg.norm(p_orient)

        if p_ref_mag == 0 or p_orient_mag == 0:
            # Degenerate case: cannot compute angle
            return 0.0

        # Compute cosine of angle
        cos_angle = np.dot(p_ref, p_orient) / (p_ref_mag * p_orient_mag)
        # Clamp to [-1, 1] to handle numerical errors
        cos_angle = np.clip(cos_angle, -1.0, 1.0)

        # Compute angle in radians
        PHH = np.arccos(cos_angle)

        # radians variant
        # rPHH = 1.0 - np.exp(-((PHH / self.c) ** 2))

        # Convert to degrees for clarity (optional, formula works in radians)
        PHH_deg = np.degrees(PHH)

        # Compute hazard score
        rPHH = 1.0 - np.exp(-((PHH_deg / self.c) ** 2))

        return rPHH

    def compute_extforce_hazard(self, scenario: str, sample_index: int) -> float:
        """
        Module 4: External Force hazard (rF)

        Formula:
        rF = 1 - exp(-gamma * force_difference)

        This module detects collision events by comparing external forces between
        safe and danger scenarios. Only activated at collision event samples.

        Args:
            scenario: Scenario name (e.g., 'collaboration_danger')
            sample_index: Current sample index in the scenario

        Returns:
            External force-based hazard score (0.0 to 1.0)
        """
        # Only compute for danger scenarios
        if '_danger' not in scenario:
            return 0.0

        # Check cache for collision events
        if scenario not in self.collision_events_cache:
            # Lazy loading: detect collisions on first request
            try:
                detector = ExternalForceDetection(data_root=self.data_root)

                # Detect collisions (suppress plot)
                collision_events = detector.estimate_collision(
                    scenario=scenario,
                    min_peak_height=4.5,
                    min_peak_distance=10,
                    save_plot=None  # Don't save plot during labeling
                )

                self.collision_events_cache[scenario] = collision_events

            except Exception as e:
                print(f"Warning: Could not detect collisions for {scenario}: {e}")
                self.collision_events_cache[scenario] = []
                return 0.0

        # Check if current sample matches any collision event
        collision_events = self.collision_events_cache[scenario]

        for event_index, force_difference in collision_events:
            if sample_index == event_index:
                # Collision detected at this sample
                # Compute hazard using exponential function
                rF = 1.0 - np.exp(-self.gamma * force_difference)
                return rF

        # No collision at this sample
        return 0.0

    def compute_total_risk(self, rD: float, rV: float, rPHH: float, rF: float) -> float:
        """
        Compute weighted total risk score

        Formula:
        R_total = (w1*rD + w2*rV + w3*rPHH + w4*rF) / (w1 + w2 + w3 + w4)

        Args:
            rD: Distance-based hazard (0-1)
            rV: Velocity-based hazard (0-1)
            rPHH: Head position-based hazard (0-1)
            rF: External force-based hazard (0-1)

        Returns:
            Total risk score (0-1)
        """
        R_total = (self.w1 * rD + self.w2 * rV + self.w3 * rPHH + self.w4 * rF) / self.weight_sum
        return R_total

    def assign_label(self,
                    d_H: float,
                    v_robot_magnitude: float,
                    v_robot_vec: Optional[np.ndarray] = None,
                    d_vec: Optional[np.ndarray] = None,
                    p_ref: Optional[np.ndarray] = None,
                    p_orient: Optional[np.ndarray] = None,
                    timestamp: Optional[float] = None,
                    scenario: Optional[str] = None,
                    sample_index: Optional[int] = None,
                    **kwargs) -> int:
        """
        Assign safety label based on four-module risk assessment

        Args:
            d_H: Current distance between human and robot (m)
            v_robot_magnitude: Robot velocity magnitude (m/s)
            v_robot_vec: Robot velocity vector [vx, vy, vz] (optional)
            d_vec: Direction vector from robot to human [dx, dy, dz] (optional)
            p_ref: Vector from human head to robot end-effector (optional)
            p_orient: Human head orientation/gaze direction vector (optional)
            timestamp: Timestamp of the sample in seconds (optional)
            scenario: Scenario name for collision detection (optional)
            sample_index: Sample index in scenario for collision detection (optional)
            **kwargs: Additional parameters (ignored for compatibility)

        Returns:
            Safety label:
                0 = Safe
                1 = Warning
                2 = Critical
        """
        # Module 1: Distance-based hazard
        rD = self.compute_distance_hazard(d_H, v_robot_magnitude)

        # Module 2: Velocity-based hazard
        if v_robot_vec is not None and d_vec is not None:
            rV = self.compute_velocity_hazard(v_robot_vec, d_vec)
        else:
            # Fallback: no directional information, use only magnitude
            rV = 0.0 if v_robot_magnitude < self.V_min else \
                 (1.0 / ((self.V_max - self.V_min) ** 2)) * \
                 ((v_robot_magnitude - self.V_min) ** 2)

        # Module 3: Head position hazard
        if p_ref is not None and p_orient is not None:
            rPHH = self.compute_head_position_hazard(p_ref, p_orient)
        else:
            # Fallback: no head information available
            rPHH = 0.0

        # Module 4: External force hazard
        if scenario is not None and sample_index is not None:
            rF = self.compute_extforce_hazard(scenario, sample_index)
        else:
            rF = 0.0

        # Compute total risk
        R_total = self.compute_total_risk(rD, rV, rPHH, rF)

        # Assign label based on risk thresholds
        if R_total >= self.critical_threshold:
            label = 2  # Critical
        elif R_total >= self.warning_threshold:
            label = 1  # Warning
        else:
            label = 0  # Safe

        # Store for analysis (optional)
        record = {
            'distance': d_H,
            'v_robot': v_robot_magnitude,
            'rD': rD,
            'rV': rV,
            'rPHH': rPHH,
            'rF': rF,
            'R_total': R_total,
            'label': label
        }

        # Add timestamp if provided
        if timestamp is not None:
            record['timestamp'] = timestamp

        self.threshold_records.append(record)

        return label

    def save_thresholds(self):
        """Save threshold records to JSON file"""
        if self.save_thresholds_to and len(self.threshold_records) > 0:
            output_path = Path(self.save_thresholds_to)
            output_path.parent.mkdir(parents=True, exist_ok=True)

            # Save records
            with open(output_path, 'w') as f:
                json.dump(self.threshold_records, f, indent=2)

            print(f"Saved {len(self.threshold_records)} threshold records to {output_path}")
