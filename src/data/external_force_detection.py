"""
External Force Detection for LiHRA Dataset

This module detects collision events by comparing external forces between
safe and danger scenarios using peak detection.
"""

import re
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Tuple, Optional
from scipy.signal import find_peaks


class ExternalForceDetection:
    """
    Detect collision events by analyzing external force differences
    between safe and danger scenarios
    """

    def __init__(self, data_root: str = 'data/lihra'):
        """
        Initialize External Force Detection

        Args:
            data_root: Root directory of LiHRA dataset
        """
        self.data_root = Path(data_root)

    def load_external_forces(self, scenario: str) -> np.ndarray:
        """
        Load external force data for a scenario and compute magnitude

        Args:
            scenario: Scenario name (e.g., 'collaboration' or 'collaboration_danger')

        Returns:
            Array of force magnitudes
        """
        # Build path to external force estimates
        force_file = (self.data_root / scenario / 'external_force_estimates' /
                     'external_forces' / 'external_force_estimates.json')

        if not force_file.exists():
            raise FileNotFoundError(f"Force file not found: {force_file}")

        # Load JSON data
        with open(force_file, 'r') as f:
            force_data = json.load(f)

        # Extract force components
        force_x = np.array(force_data.get('force_x', []))
        force_y = np.array(force_data.get('force_y', []))
        force_z = np.array(force_data.get('force_z', []))

        # Compute force magnitude
        force_magnitude = np.sqrt(force_x**2 + force_y**2 + force_z**2)

        return force_magnitude

    def estimate_collision(self, scenario: str,
                          min_peak_height: float = 0.5,
                          min_peak_distance: int = 10,
                          save_plot: Optional[str] = None) -> List[Tuple[int, float]]:
        """
        Estimate collision events by comparing safe and danger scenarios

        Args:
            scenario: Scenario name (must contain '_danger' suffix)
            min_peak_height: Minimum height for peak detection
            min_peak_distance: Minimum distance between peaks (in samples)
            save_plot: Optional path to save the plot

        Returns:
            List of tuples (index, difference_value) for detected peaks
        """
        # Step 1: Check if scenario has "_danger" suffix
        if '_danger' not in scenario:
            raise ValueError(f"Scenario '{scenario}' must contain '_danger' suffix")

        # Extract safe scenario name using regex
        # Pattern: extract first word before "_danger"
        match = re.match(r'^([^_]+)_danger$', scenario)
        if not match:
            raise ValueError(f"Invalid scenario format: '{scenario}'. Expected format: 'name_danger'")

        safe_scenario = match.group(1)
        danger_scenario = scenario

        print(f"Analyzing collision detection:")
        print(f"  Safe scenario:   {safe_scenario}")
        print(f"  Danger scenario: {danger_scenario}")

        # Step 2: Load external forces for both scenarios
        print(f"\nLoading external forces...")
        safe_forces = self.load_external_forces(safe_scenario)
        danger_forces = self.load_external_forces(danger_scenario)

        print(f"  Safe scenario forces:   {len(safe_forces)} samples")
        print(f"  Danger scenario forces: {len(danger_forces)} samples")

        # Ensure both arrays have the same length (use minimum length)
        min_length = min(len(safe_forces), len(danger_forces))
        safe_forces = safe_forces[:min_length]
        danger_forces = danger_forces[:min_length]

        # Step 3: Compute difference and find peaks
        force_difference = danger_forces - safe_forces

        print(f"\nForce difference statistics:")
        print(f"  Mean: {np.mean(force_difference):.4f} N")
        print(f"  Std:  {np.std(force_difference):.4f} N")
        print(f"  Min:  {np.min(force_difference):.4f} N")
        print(f"  Max:  {np.max(force_difference):.4f} N")

        # Find peaks in the difference signal
        peaks, properties = find_peaks(force_difference,
                                       height=min_peak_height,
                                       distance=min_peak_distance)

        print(f"\nDetected {len(peaks)} collision peaks (height >= {min_peak_height} N)")

        # Create list of (index, value) tuples
        collision_events = [(int(idx), float(force_difference[idx]))
                           for idx in peaks]

        # Print detected peaks
        # if len(collision_events) > 0:
        #     print(f"\nCollision events:")
        #     for idx, value in collision_events:
        #         print(f"  Index {idx:6d}: {value:.4f} N")

        # Step 4: Plot the difference with marked peaks
        # self._plot_force_difference(force_difference, peaks,
        #                             safe_scenario, danger_scenario,
        #                             save_plot)

        # Step 5: Return list of collision events
        return collision_events

    def _plot_force_difference(self, force_difference: np.ndarray,
                               peaks: np.ndarray,
                               safe_scenario: str,
                               danger_scenario: str,
                               save_path: Optional[str] = None):
        """
        Plot force difference with detected peaks

        Args:
            force_difference: Array of force differences
            peaks: Indices of detected peaks
            safe_scenario: Name of safe scenario
            danger_scenario: Name of danger scenario
            save_path: Optional path to save the plot
        """
        plt.figure(figsize=(14, 6))

        # Plot force difference in blue
        sample_indices = np.arange(len(force_difference))
        plt.plot(sample_indices, force_difference, 'b-', linewidth=1,
                label='Force Difference', alpha=0.7)

        # Mark peaks with red crosses
        if len(peaks) > 0:
            plt.plot(peaks, force_difference[peaks], 'rx',
                    markersize=10, markeredgewidth=2,
                    label=f'Detected Peaks (n={len(peaks)})')

        # Add zero line
        plt.axhline(y=0, color='gray', linestyle='--', linewidth=1, alpha=0.5)

        # Labels and title
        plt.xlabel('Sample Index', fontsize=12)
        plt.ylabel('Force Difference (N)', fontsize=12)
        plt.title(f'External Force Difference: {danger_scenario} - {safe_scenario}',
                 fontsize=14, fontweight='bold')
        plt.legend(loc='best', framealpha=0.9)
        plt.grid(True, alpha=0.3)

        plt.tight_layout()

        # Save figure
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"\nSaved force difference plot to {save_path}")

        plt.show()


# Example usage
if __name__ == '__main__':
    print("="*70)
    print("  External Force Collision Detection")
    print("="*70)

    # Initialize detector
    detector = ExternalForceDetection(data_root='data/lihra')

    # Test scenarios
    test_scenarios = [
        'coexistence_danger',
        'collaboration_danger',
        'handover_danger'
    ]

    for scenario in test_scenarios:
        print("\n" + "="*70)
        try:
            # Detect collisions
            collision_events = detector.estimate_collision(
                scenario=scenario,
                min_peak_height=4.5,  # Minimum peak height in Newtons
                min_peak_distance=10,  # Minimum distance between peaks
                save_plot=f'results/figures/force_difference_{scenario}.png'
            )

            print(f"\nSummary: Found {len(collision_events)} collision events")

        except Exception as e:
            print(f"Error processing {scenario}: {e}")

    print("\n" + "="*70)
    print("Collision detection complete!")
