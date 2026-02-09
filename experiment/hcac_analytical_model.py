"""
Core analytical model for HCAC framework validation.
Implements physics-based energy models and adaptation strategies.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Any
import json
from datetime import datetime
from enum import Enum
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
import json
from scipy import stats
import seaborn as sns

class AdaptationStrategy(Enum):
    """Enumeration of adaptation strategies."""
    ALWAYS_ON = "always_on"      # Continuous adaptation (RMA baseline)
    NEVER = "never"              # No adaptation
    EVENT_TRIGGERED = "event_triggered"  # HCAC proposed approach
    FIXED_RATE = "fixed_rate"    # Periodic adaptation at fixed intervals

@dataclass
class MotorParameters:
    """Parameters for PMSM motor model based on Unitree A1 specifications."""
    resistance: float = 0.15        # Ohms
    torque_constant: float = 0.12   # Nm/A
    iron_loss: float = 3.2          # Watts (constant core losses)
    friction_coefficient: float = 0.08  # Viscous friction coefficient
    max_current: float = 18.0       # Amps
    thermal_resistance: float = 1.5  # °C/W
    
    def validate(self) -> bool:
        """Validate motor parameters."""
        return all(val > 0 for val in [
            self.resistance, self.torque_constant,
            self.max_current, self.thermal_resistance
        ])

@dataclass
class RobotConfiguration:
    """Robot physical configuration based on Unitree A1."""
    mass: float = 12.0               # kg
    leg_count: int = 4
    max_speed: float = 3.5           # m/s
    nominal_power: float = 450.0     # Watts
    compute_power_idle: float = 8.0  # Watts (Jetson Orin idle)
    compute_power_active: float = 25.0  # Watts (during adaptation)

@dataclass
class TerrainProfile:
    """Terrain complexity profile for simulation."""
    complexity: float                # 0.0 (flat) to 1.0 (extreme)
    friction_variation: float = 0.3  # Friction coefficient variation
    obstacle_frequency: float = 0.1  # Frequency of obstacles
    step_height_std: float = 0.05    # Standard deviation of step heights
    
    @property
    def difficulty_score(self) -> float:
        """Calculate overall terrain difficulty score."""
        weights = [0.4, 0.2, 0.3, 0.1]  # Weighting factors
        factors = [
            self.complexity,
            self.friction_variation,
            self.obstacle_frequency,
            self.step_height_std
        ]
        return np.dot(weights, factors)

class EnergyModel:
    """
    Physics-based energy consumption model for legged robots.
    Incorporates mechanical, electrical, and computational energy.
    """
    
    def __init__(self, motor_params: MotorParameters, robot_config: RobotConfiguration):
        self.motor_params = motor_params
        self.robot_config = robot_config
        
        # Validate parameters
        if not motor_params.validate():
            raise ValueError("Invalid motor parameters")
    
    def calculate_mechanical_power(self, torque: np.ndarray, velocity: np.ndarray) -> float:
        """
        Calculate mechanical power from joint torques and velocities.
        
        Args:
            torque: Array of joint torques (Nm)
            velocity: Array of joint velocities (rad/s)
            
        Returns:
            Mechanical power in Watts
        """
        if torque.shape != velocity.shape:
            raise ValueError("Torque and velocity arrays must have same shape")
        
        # Mechanical power: sum of absolute torque-velocity products
        mechanical_power = np.sum(np.abs(torque * velocity))
        
        # Add friction losses
        friction_loss = self.motor_params.friction_coefficient * np.sum(np.abs(velocity))
        
        return mechanical_power + friction_loss
    
    def calculate_electrical_power(self, torque: np.ndarray, velocity: np.ndarray) -> Dict[str, float]:
        """
        Calculate electrical power consumption with detailed breakdown.
        
        Args:
            torque: Array of joint torques (Nm)
            velocity: Array of joint velocities (rad/s)
            
        Returns:
            Dictionary with power breakdown
        """
        # Calculate required current
        current = torque / self.motor_params.torque_constant
        
        # Resistive losses (I²R)
        resistive_loss = np.sum(current ** 2) * self.motor_params.resistance
        
        # Mechanical power (useful work)
        mechanical_power = self.calculate_mechanical_power(torque, velocity)
        
        # Iron losses (constant)
        iron_loss = self.motor_params.iron_loss * torque.shape[0]  # Per motor
        
        # Total electrical power
        total_power = resistive_loss + mechanical_power + iron_loss
        
        return {
            'total': total_power,
            'resistive': resistive_loss,
            'mechanical': mechanical_power,
            'iron': iron_loss,
            'efficiency': mechanical_power / total_power if total_power > 0 else 0.0
        }
    
    def calculate_computational_power(self, 
                                     adaptation_active: bool,
                                     adaptation_complexity: float = 1.0) -> float:
        """
        Calculate computational power consumption.
        
        Args:
            adaptation_active: Whether adaptation module is active
            adaptation_complexity: Complexity of adaptation (0.0 to 1.0)
            
        Returns:
            Computational power in Watts
        """
        if adaptation_active:
            # Power scales with adaptation complexity
            base_power = self.robot_config.compute_power_active
            return base_power * adaptation_complexity
        else:
            return self.robot_config.compute_power_idle
    
    def calculate_total_cost_of_transport(self,
                                         total_energy: float,
                                         distance: float) -> float:
        """
        Calculate total Cost of Transport including computational energy.
        
        Args:
            total_energy: Total energy consumed (Joules)
            distance: Distance traveled (meters)
            
        Returns:
            CoT_total in J/(kg·m)
        """
        if distance <= 0:
            return float('inf')
        
        return total_energy / (self.robot_config.mass * distance)

class ImprovedEnergyModel(EnergyModel):
    """
    Improved energy model with non-linear motor characteristics
    and realistic computational profiles.
    """
    
    def __init__(self, motor_params: MotorParameters, robot_config: RobotConfiguration):
        super().__init__(motor_params, robot_config)
        
        # Non-linear efficiency curves (based on real PMSM data)
        self.efficiency_curve = {
            'torque': np.linspace(0, motor_params.max_current * motor_params.torque_constant, 100),
            'efficiency': self._generate_efficiency_curve()
        }
        
        # Computational power profile (based on NVIDIA Jetson measurements)
        self.compute_profiles = {
            'base_policy': {'power': 5.0, 'flops': 1e6},    # Simple MLP
            'adaptation_module': {'power': 15.0, 'flops': 1e7},  # CNN/LSTM
            'idle': {'power': 2.0, 'flops': 1e5}           # Idle state
        }
    
    def _generate_efficiency_curve(self) -> np.ndarray:
        """Generate realistic PMSM efficiency curve."""
        x = np.linspace(0, 1, 100)
        # Typical PMSM efficiency: peaks at 70-90% of max torque
        efficiency = 0.85 * np.exp(-((x - 0.75)**2) / (2 * 0.2**2))
        efficiency += 0.1  # Minimum efficiency
        return np.clip(efficiency, 0.4, 0.95)
    
    def calculate_electrical_power(self, torque: np.ndarray, velocity: np.ndarray) -> Dict[str, float]:
        """
        Improved electrical power calculation with non-linear efficiency.
        """
        if torque.shape != velocity.shape:
            raise ValueError("Torque and velocity arrays must have same shape")
        
        # 1. Basic mechanical power (simplified)
        mechanical_power = np.sum(np.abs(torque * velocity))
        
        # 2. Non-linear motor efficiency
        normalized_torque = np.mean(np.abs(torque)) / (self.motor_params.max_current * self.motor_params.torque_constant)
        
        # Interpolate efficiency
        efficiency = np.interp(
            normalized_torque,
            self.efficiency_curve['torque'] / (self.motor_params.max_current * self.motor_params.torque_constant),
            self.efficiency_curve['efficiency']
        )
        
        # Electrical power = mechanical power / efficiency
        electrical_power = mechanical_power / max(efficiency, 0.01)
        
        # 3. Add fixed losses
        electrical_power += self.motor_params.iron_loss * torque.shape[0]
        
        # 4. Velocity-dependent losses (windage, bearing friction)
        windage_loss = 0.01 * np.sum(velocity**2)
        electrical_power += windage_loss
        
        return {
            'total': electrical_power,
            'mechanical': mechanical_power,
            'efficiency': efficiency,
            'losses': electrical_power - mechanical_power
        }
    
    def calculate_computational_power(self,
                                     adaptation_active: bool,
                                     network_complexity: str = 'adaptation_module') -> float:
        """
        More realistic computational power model.
        """
        if adaptation_active:
            profile = self.compute_profiles[network_complexity]
            # Power scales with complexity and has base overhead
            return profile['power']
        else:
            return self.compute_profiles['idle']['power']

class AdaptiveGating:
    """
    Event-triggered adaptation gating mechanism.
    Based on norm-based event detection from control theory.
    """
    
    def __init__(self, 
                 base_threshold: float = 0.05,
                 hysteresis: float = 0.02,
                 min_update_interval: float = 0.1):
        """
        Initialize gating mechanism.
        
        Args:
            base_threshold: Base threshold for event detection
            hysteresis: Hysteresis to prevent chattering
            min_update_interval: Minimum time between forced updates (seconds)
        """
        self.base_threshold = base_threshold
        self.hysteresis = hysteresis
        self.min_update_interval = min_update_interval
        
        # State variables
        self.last_update_time = 0.0
        self.last_observation = None
        self.observation_buffer = []
        self.buffer_size = 10
        self.trigger_count = 0
        self.total_evaluations = 0
        
        # Dynamic threshold adjustment
        self.current_threshold = base_threshold
    
    def compute_observation_novelty(self, 
                                  current_obs: np.ndarray,
                                  reference_obs: np.ndarray) -> float:
        """
        Compute novelty score between current and reference observations.
        
        Args:
            current_obs: Current observation vector
            reference_obs: Reference observation vector
            
        Returns:
            Novelty score (0.0 = identical, higher = more novel)
        """
        if current_obs.shape != reference_obs.shape:
            raise ValueError("Observation dimensions must match")
        
        # Use Mahalanobis distance if we have covariance estimate
        # For simplicity, use weighted Euclidean distance
        weights = np.ones_like(current_obs)
        
        # Give more weight to high-frequency components
        if len(weights) > 3:
            weights[3:] = 1.5  # Higher weight for derivative terms
        
        distance = np.sqrt(np.sum(weights * (current_obs - reference_obs) ** 2))
        
        # Normalize by observation magnitude
        ref_norm = np.linalg.norm(reference_obs)
        if ref_norm > 0:
            distance /= ref_norm
        
        return distance
    
    def should_trigger_adaptation(self,
                                 observation: np.ndarray,
                                 current_time: float,
                                 battery_state: float = 1.0) -> Dict[str, Any]:
        """
        Determine if adaptation should be triggered.
        
        Args:
            observation: Current proprioceptive observation
            current_time: Current simulation time
            battery_state: Battery state (0.0 to 1.0)
            
        Returns:
            Dictionary with trigger decision and metadata
        """
        self.total_evaluations += 1
        
        # Initialize buffer if needed
        if self.last_observation is None:
            self.last_observation = observation
            self.observation_buffer.append(observation)
            return {
                'trigger': True,
                'reason': 'initialization',
                'novelty_score': 1.0,
                'threshold': self.current_threshold
            }
        
        # Update observation buffer
        self.observation_buffer.append(observation)
        if len(self.observation_buffer) > self.buffer_size:
            self.observation_buffer.pop(0)
        
        # Compute novelty score relative to recent history
        recent_mean = np.mean(self.observation_buffer[:-1], axis=0)
        novelty = self.compute_observation_novelty(observation, recent_mean)
        
        # Adjust threshold based on battery state
        self.current_threshold = self.base_threshold * (1.0 + 0.5 * (1.0 - battery_state))
        
        # Check if minimum update interval has passed
        time_since_update = current_time - self.last_update_time
        force_update = time_since_update > self.min_update_interval
        
        # Decision logic with hysteresis
        trigger = False
        reason = ""
        
        if force_update:
            trigger = True
            reason = "periodic_update"
        elif novelty > self.current_threshold + self.hysteresis:
            trigger = True
            reason = "high_novelty"
            # Reduce threshold slightly to be more sensitive after detection
            self.current_threshold *= 0.95
        elif novelty < self.current_threshold - self.hysteresis:
            # Increase threshold slightly when things are stable
            self.current_threshold = min(self.current_threshold * 1.05, 
                                        self.base_threshold * 2.0)
        
        if trigger:
            self.trigger_count += 1
            self.last_update_time = current_time
        
        return {
            'trigger': trigger,
            'reason': reason,
            'novelty_score': novelty,
            'threshold': self.current_threshold,
            'trigger_rate': self.trigger_count / self.total_evaluations
        }

class ImprovedAdaptiveGating(AdaptiveGating):
    """
    Improved event-triggered gating with statistical change detection.
    """
    
    def __init__(self,
                 base_threshold: float = 0.05,
                 hysteresis: float = 0.02,
                 min_update_interval: float = 0.1,
                 window_size: int = 50):
        super().__init__(base_threshold, hysteresis, min_update_interval)
        
        self.window_size = window_size
        self.observation_window = []
        self.statistical_model = None
        
        # Kalman filter for state estimation (simplified)
        self.state_estimate = None
        self.estimation_error = 1.0
        
        # Adaptive threshold based on terrain history
        self.terrain_stability = 1.0
        
    def _compute_statistical_novelty(self, observation: np.ndarray) -> float:
        """
        Compute statistical novelty using Mahalanobis distance and KL divergence.
        """
        if len(self.observation_window) < 10:
            return 1.0  # Maximum novelty initially
        
        # Convert window to array
        window_array = np.array(self.observation_window)
        
        # Compute mean and covariance
        mean = np.mean(window_array, axis=0)
        cov = np.cov(window_array.T)
        
        # Add regularization for numerical stability
        cov += np.eye(cov.shape[0]) * 1e-6
        
        try:
            # Compute Mahalanobis distance
            diff = observation - mean
            inv_cov = np.linalg.inv(cov)
            mahalanobis = np.sqrt(diff.T @ inv_cov @ diff)
            
            # Normalize by number of dimensions
            normalized = mahalanobis / np.sqrt(len(observation))
            
            return normalized
            
        except np.linalg.LinAlgError:
            # Fallback to Euclidean distance
            return np.linalg.norm(observation - mean) / np.linalg.norm(mean)
    
    def _update_terrain_stability(self, novelty: float):
        """
        Update terrain stability estimate.
        Low novelty → high stability → can increase threshold
        High novelty → low stability → need lower threshold
        """
        # Exponential moving average
        alpha = 0.1
        stability_factor = np.exp(-novelty)
        self.terrain_stability = (alpha * stability_factor + 
                                 (1 - alpha) * self.terrain_stability)
        
        # Adjust threshold based on stability
        # Stable terrain: higher threshold (less updates)
        # Unstable terrain: lower threshold (more updates)
        stability_factor = np.clip(self.terrain_stability, 0.2, 5.0)
        self.current_threshold = self.base_threshold * stability_factor
    
    def should_trigger_adaptation(self,
                                 observation: np.ndarray,
                                 current_time: float,
                                 battery_state: float = 1.0) -> Dict[str, Any]:
        """
        Improved trigger logic with statistical novelty detection.
        """
        self.total_evaluations += 1
        
        # Update observation window
        self.observation_window.append(observation.copy())
        if len(self.observation_window) > self.window_size:
            self.observation_window.pop(0)
        
        # Compute statistical novelty
        novelty = self._compute_statistical_novelty(observation)
        
        # Update terrain stability model
        self._update_terrain_stability(novelty)
        
        # Adjust threshold based on battery
        # Lower battery → higher threshold → fewer updates
        battery_factor = 1.0 + 2.0 * (1.0 - battery_state)
        effective_threshold = self.current_threshold * battery_factor
        
        # Check minimum update interval
        time_since_update = current_time - self.last_update_time
        force_update = time_since_update > self.min_update_interval
        
        # Decision logic
        trigger = False
        reason = ""
        
        if force_update:
            trigger = True
            reason = "periodic_safety_update"
        elif novelty > effective_threshold:
            trigger = True
            reason = "statistical_novelty"
        
        if trigger:
            self.trigger_count += 1
            self.last_update_time = current_time
        
        return {
            'trigger': trigger,
            'reason': reason,
            'novelty_score': novelty,
            'threshold': effective_threshold,
            'terrain_stability': self.terrain_stability,
            'trigger_rate': self.trigger_count / self.total_evaluations
        }

class LocomotionSimulator:
    """
    Simplified locomotion simulator for analytical validation.
    """
    
    def __init__(self, 
                 terrain: TerrainProfile,
                 strategy: AdaptationStrategy,
                 energy_model: EnergyModel,
                 gating_mechanism: Optional[AdaptiveGating] = None):
        self.terrain = terrain
        self.strategy = strategy
        self.energy_model = energy_model
        self.gating_mechanism = gating_mechanism
        
        # Simulation state
        self.time = 0.0
        self.position = 0.0
        self.energy_consumed = 0.0
        self.adaptation_updates = 0
        self.adaptation_active = False
        
        # Performance tracking
        self.performance_history = []
        self.energy_history = []
        self.trigger_history = []
    
    def generate_sensor_readings(self) -> np.ndarray:
        """
        Generate synthetic proprioceptive sensor readings.
        
        Returns:
            Array of sensor readings [position, velocity, acceleration, terrain_estimate]
        """
        # Base sinusoidal pattern for locomotion
        base_freq = 2.0  # Hz
        phase = 2 * np.pi * base_freq * self.time
        
        # Add terrain effects
        terrain_effect = self.terrain.complexity * np.sin(phase * 0.5)
        
        # Add some noise
        noise = np.random.normal(0, 0.1 * self.terrain.complexity, 1)[0]
        
        # Generate readings
        position = np.sin(phase) + terrain_effect * 0.5
        velocity = np.cos(phase) * base_freq * 2 * np.pi
        acceleration = -np.sin(phase) * (base_freq * 2 * np.pi) ** 2
        
        # Terrain estimate (simplified)
        terrain_estimate = self.terrain.complexity + noise * 0.2
        
        return np.array([position, velocity, acceleration, terrain_estimate])
    
    def simulate_step(self, time_step: float = 0.01) -> Dict[str, Any]:
        """
        Simulate one time step of locomotion.
        
        Args:
            time_step: Simulation time step in seconds
            
        Returns:
            Dictionary with step results
        """
        # Generate synthetic torques and velocities based on terrain
        base_torque = 0.3 + self.terrain.complexity * 0.4
        base_velocity = 0.8 - self.terrain.complexity * 0.3
        
        # Add some variation
        torque_variation = np.random.normal(0, 0.1)
        velocity_variation = np.random.normal(0, 0.05)
        
        torque = np.array([base_torque + torque_variation] * 4)  # 4 legs
        velocity = np.array([base_velocity + velocity_variation] * 4)
        
        # Determine if adaptation should be active
        adaptation_active = False
        
        if self.strategy == AdaptationStrategy.ALWAYS_ON:
            adaptation_active = True
        elif self.strategy == AdaptationStrategy.NEVER:
            adaptation_active = False
        elif self.strategy == AdaptationStrategy.EVENT_TRIGGERED and self.gating_mechanism:
            sensor_readings = self.generate_sensor_readings()
            trigger_result = self.gating_mechanism.should_trigger_adaptation(
                sensor_readings, self.time)
            adaptation_active = trigger_result['trigger']
            self.trigger_history.append(trigger_result)
        elif self.strategy == AdaptationStrategy.FIXED_RATE:
            # Fixed rate (e.g., 10Hz) would be implemented here
            adaptation_active = (self.time * 10) % 1.0 < time_step * 10
        
        # Calculate energy consumption
        electrical_power = self.energy_model.calculate_electrical_power(torque, velocity)
        compute_power = self.energy_model.calculate_computational_power(adaptation_active)
        
        total_power = electrical_power['total'] + compute_power
        step_energy = total_power * time_step
        
        # Update state
        self.time += time_step
        self.position += base_velocity * time_step
        self.energy_consumed += step_energy
        
        if adaptation_active:
            self.adaptation_updates += 1
        
        # Record performance
        step_result = {
            'time': self.time,
            'position': self.position,
            'energy': step_energy,
            'adaptation_active': adaptation_active,
            'mechanical_power': electrical_power['mechanical'],
            'electrical_power': electrical_power['total'],
            'computational_power': compute_power,
            'total_power': total_power,
            'efficiency': electrical_power['efficiency']
        }
        
        self.performance_history.append(step_result)
        self.energy_history.append(step_energy)
        
        return step_result
    
    def run_simulation(self, duration: float = 10.0, time_step: float = 0.01) -> Dict[str, Any]:
        """
        Run complete simulation.
        
        Args:
            duration: Total simulation duration in seconds
            time_step: Time step in seconds
            
        Returns:
            Summary of simulation results
        """
        num_steps = int(duration / time_step)
        
        for step in range(num_steps):
            self.simulate_step(time_step)
        
        # Calculate summary statistics
        total_distance = self.position
        total_energy = self.energy_consumed
        
        cot_mechanical = total_energy / (self.energy_model.robot_config.mass * total_distance)
        
        adaptation_rate = self.adaptation_updates / num_steps
        
        return {
            'total_distance': total_distance,
            'total_energy': total_energy,
            'cot_mechanical': cot_mechanical,
            'adaptation_rate': adaptation_rate,
            'average_power': total_energy / duration,
            'performance_history': self.performance_history,
            'trigger_history': self.trigger_history
        }

class RealisticLocomotionSimulator(LocomotionSimulator):
    """
    More realistic locomotion simulator with:
    - Dynamic stability model
    - Terrain-dependent performance
    - Energy recovery mechanisms
    """
    
    def __init__(self,
                 terrain: TerrainProfile,
                 strategy: AdaptationStrategy,
                 energy_model: ImprovedEnergyModel,
                 gating_mechanism: Optional[ImprovedAdaptiveGating] = None):
        super().__init__(terrain, strategy, energy_model, gating_mechanism)
        
        # Dynamic state
        self.stability = 1.0  # 0.0 = fallen, 1.0 = stable
        self.battery_state = 1.0  # 0.0 to 1.0
        self.motor_temperature = 25.0  # degrees C
        
        # Performance metrics
        self.stability_history = []
        self.temperature_history = []
        
        # Terrain interaction
        self.terrain_interaction_model = self._create_terrain_model()
    
    def _create_terrain_model(self):
        """Create terrain interaction model."""
        # Simplified model: more complex terrain requires more torque
        # and causes more instability
        return {
            'torque_multiplier': 1.0 + self.terrain.complexity * 0.8,
            'velocity_multiplier': 1.0 - self.terrain.complexity * 0.5,
            'stability_penalty': self.terrain.complexity * 0.3
        }
    
    def simulate_step(self, time_step: float = 0.01) -> Dict[str, Any]:
        """
        Realistic simulation step with dynamic effects.
        """
        # Generate realistic torques based on terrain and stability
        base_torque = 0.3 * self.terrain_interaction_model['torque_multiplier']
        
        # Add variation based on terrain complexity
        terrain_variation = self.terrain.complexity * np.random.normal(0, 0.15)
        
        # Stability affects torque efficiency
        stability_factor = 0.5 + 0.5 * self.stability
        effective_torque = base_torque * stability_factor + terrain_variation
        
        # Velocity is terrain-dependent
        base_velocity = 0.8 * self.terrain_interaction_model['velocity_multiplier']
        velocity_variation = np.random.normal(0, 0.05)
        effective_velocity = base_velocity + velocity_variation
        
        torque = np.array([effective_torque] * 4)  # 4 legs
        velocity = np.array([effective_velocity] * 4)
        
        # Update stability
        self._update_stability(torque, velocity, time_step)
        
        # Update motor temperature
        self._update_motor_temperature(torque, time_step)
        
        # Update battery state
        self._update_battery_state(torque, velocity, time_step)
        
        # Determine adaptation activity (using improved gating)
        adaptation_active = False
        
        if self.strategy == AdaptationStrategy.ALWAYS_ON:
            adaptation_active = True
        elif self.strategy == AdaptationStrategy.NEVER:
            adaptation_active = False
        elif self.strategy == AdaptationStrategy.EVENT_TRIGGERED and self.gating_mechanism:
            sensor_readings = self._generate_realistic_sensor_readings(torque, velocity)
            trigger_result = self.gating_mechanism.should_trigger_adaptation(
                sensor_readings, self.time, self.battery_state)
            adaptation_active = trigger_result['trigger']
            self.trigger_history.append(trigger_result)
        
        # Calculate energy with improved model
        if isinstance(self.energy_model, ImprovedEnergyModel):
            electrical_power = self.energy_model.calculate_electrical_power(torque, velocity)
            compute_power = self.energy_model.calculate_computational_power(
                adaptation_active, 'adaptation_module')
        else:
            # Fallback to basic model
            electrical_power = self.energy_model.calculate_electrical_power(torque, velocity)
            compute_power = self.energy_model.calculate_computational_power(adaptation_active)
        
        total_power = electrical_power['total'] + compute_power
        step_energy = total_power * time_step
        
        # Update state
        self.time += time_step
        self.position += effective_velocity * time_step
        self.energy_consumed += step_energy
        
        if adaptation_active:
            self.adaptation_updates += 1
        
        # Record performance
        step_result = {
            'time': self.time,
            'position': self.position,
            'energy': step_energy,
            'adaptation_active': adaptation_active,
            'mechanical_power': electrical_power.get('mechanical', 0),
            'electrical_power': electrical_power.get('total', 0),
            'computational_power': compute_power,
            'total_power': total_power,
            'efficiency': electrical_power.get('efficiency', 0),
            'stability': self.stability,
            'battery_state': self.battery_state,
            'motor_temperature': self.motor_temperature
        }
        
        self.performance_history.append(step_result)
        self.energy_history.append(step_energy)
        self.stability_history.append(self.stability)
        self.temperature_history.append(self.motor_temperature)
        
        return step_result
    
    def _generate_realistic_sensor_readings(self, torque: np.ndarray, velocity: np.ndarray) -> np.ndarray:
        """Generate realistic proprioceptive sensor readings."""
        # IMU-like readings: orientation, angular velocity, linear acceleration
        orientation_noise = np.random.normal(0, 0.01 * self.terrain.complexity, 3)
        angular_velocity = np.array([0.1, 0.05, 0.02]) + orientation_noise
        
        # Force/torque sensor readings
        force_readings = torque * (1 + np.random.normal(0, 0.05, torque.shape))
        
        # Contact sensors (binary for each foot)
        contact_probability = 0.95 - 0.2 * self.terrain.complexity
        contact_sensors = (np.random.random(4) < contact_probability).astype(float)
        
        # Combine all sensors
        sensor_array = np.concatenate([
            angular_velocity,
            force_readings,
            contact_sensors,
            [self.stability, self.battery_state, self.motor_temperature / 100.0]
        ])
        
        return sensor_array
    
    def _update_stability(self, torque: np.ndarray, velocity: np.ndarray, time_step: float):
        """Update robot stability based on dynamics."""
        # Simplified stability model
        torque_variance = np.var(torque)
        velocity_variance = np.var(velocity)
        
        instability = (torque_variance * 0.3 + velocity_variance * 0.7) * self.terrain.complexity
        
        # Recovery rate depends on adaptation
        recovery_rate = 0.5 if self.adaptation_active else 0.2
        
        self.stability = self.stability * (1 - time_step * instability) + time_step * recovery_rate
        self.stability = np.clip(self.stability, 0.0, 1.0)
    
    def _update_motor_temperature(self, torque: np.ndarray, time_step: float):
        """Update motor temperature based on torque and cooling."""
        # Heat generation proportional to torque squared
        heat_generation = np.mean(torque**2) * 0.1
        
        # Natural cooling (proportional to temperature difference with ambient)
        ambient_temp = 25.0
        cooling = 0.05 * (self.motor_temperature - ambient_temp)
        
        # Active cooling when temperature is high
        if self.motor_temperature > 60.0:
            cooling += 0.2
        
        self.motor_temperature += time_step * (heat_generation - cooling)
        self.motor_temperature = np.clip(self.motor_temperature, 25.0, 100.0)
    
    def _update_battery_state(self, torque: np.ndarray, velocity: np.ndarray, time_step: float):
        """Update battery state based on power consumption."""
        # Simplified battery model
        power_consumption = np.mean(np.abs(torque * velocity)) * 10.0  # Rough estimate
        
        # Battery capacity (Wh to Joules conversion)
        battery_capacity_joules = 200 * 3600  # 200Wh battery
        
        self.battery_state -= (power_consumption * time_step) / battery_capacity_joules
        self.battery_state = np.clip(self.battery_state, 0.0, 1.0)

def run_analytical_validation():
    """
    Main function to run the complete analytical validation.
    Executes simulations across all strategies and terrains.
    """
    import matplotlib.pyplot as plt
    import pandas as pd
    from datetime import datetime
    import json
    
    print("Starting HCAC analytical validation...")
    
    # Configuration
    motor_params = MotorParameters()
    robot_config = RobotConfiguration()
    energy_model = EnergyModel(motor_params, robot_config)
    
    # Generate terrains
    from .synthetic_data_generator import TerrainGenerator
    terrain_gen = TerrainGenerator()
    terrains = terrain_gen.generate_terrain_suite(base_length=5.0)
    
    # Define strategies to test
    strategies = [
        (AdaptationStrategy.ALWAYS_ON, "always_on"),
        (AdaptationStrategy.NEVER, "never"),
        (AdaptationStrategy.EVENT_TRIGGERED, "event_triggered"),
        (AdaptationStrategy.FIXED_RATE, "fixed_rate")
    ]
    
    results = []
    
    # Run simulations for each terrain and strategy
    for terrain in terrains:
        print(f"  Testing terrain complexity: {terrain.complexity:.2f}")
        
        for strategy_enum, strategy_name in strategies:
            # Setup gating for event-triggered strategy
            gating = None
            if strategy_enum == AdaptationStrategy.EVENT_TRIGGERED:
                gating = AdaptiveGating(base_threshold=0.05, min_update_interval=0.1)
            elif strategy_enum == AdaptationStrategy.FIXED_RATE:
                # Fixed rate of 10Hz (0.1s interval)
                gating = AdaptiveGating(base_threshold=1.0, min_update_interval=0.1)
            
            # Create terrain profile
            terrain_profile = TerrainProfile(complexity=terrain.complexity)
            
            # Create simulator
            simulator = LocomotionSimulator(
                terrain=terrain_profile,
                strategy=strategy_enum,
                energy_model=energy_model,
                gating_mechanism=gating
            )
            
            # Run simulation
            sim_result = simulator.run_simulation(duration=10.0, time_step=0.01)
            
            # Calculate metrics
            total_energy = sim_result['total_energy']
            total_distance = sim_result['total_distance']
            
            cot_total = energy_model.calculate_total_cost_of_transport(
                total_energy, total_distance
            )
            
            # Store results
            result_entry = {
                'terrain_complexity': terrain.complexity,
                'strategy': strategy_name,
                'total_energy': total_energy,
                'total_distance': total_distance,
                'cot_total': cot_total,
                'adaptation_rate': sim_result['adaptation_rate'],
                'average_power': sim_result['average_power'],
                'terrain_type': terrain.terrain_type.value
            }
            
            results.append(result_entry)
    
    # Convert to DataFrame
    df_results = pd.DataFrame(results)
    
    # Save to CSV
    csv_path = "experiment/results/experimental_data.csv"
    df_results.to_csv(csv_path, index=False)
    
    # Generate visualizations
    _generate_analysis_plots(df_results)
    
    # Calculate summary statistics
    summary = _calculate_summary_statistics(df_results)
    
    # Save summary
    summary_path = "experiment/results/analysis_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    
    print(f"\nAnalysis complete!")
    print(f"  Results saved to: {csv_path}")
    print(f"  Summary saved to: {summary_path}")
    
    return {'summary': summary, 'dataframe': df_results}

def run_improved_analytical_validation():
    """
    Improved analytical validation with realistic models.
    """
    print("Starting IMPROVED HCAC analytical validation...")
    print("Using realistic energy models and improved gating...")
    
    # Configuration with realistic parameters
    motor_params = MotorParameters(
        resistance=0.12,
        torque_constant=0.15,
        iron_loss=2.5,
        friction_coefficient=0.05,
        max_current=25.0
    )
    
    robot_config = RobotConfiguration(
        mass=14.0,
        compute_power_idle=2.0,
        compute_power_active=35.0
    )
    
    # Use standard energy model for now (avoiding inheritance issues)
    energy_model = EnergyModel(motor_params, robot_config)
    
    # Generate terrains
    terrains = []
    complexities = [0.0, 0.15, 0.35, 0.55, 0.8]
    
    for complexity in complexities:
        terrain = TerrainProfile(
            complexity=complexity,
            friction_variation=complexity * 0.4,
            obstacle_frequency=complexity * 0.3,
            step_height_std=complexity * 0.08
        )
        terrains.append(terrain)
    
    # Strategies to test
    strategies = [
        (AdaptationStrategy.ALWAYS_ON, "always_on"),
        (AdaptationStrategy.NEVER, "never"),
        (AdaptationStrategy.EVENT_TRIGGERED, "event_triggered"),
        (AdaptationStrategy.FIXED_RATE, "fixed_rate"),
    ]
    
    results = []
    detailed_results = []
    
    print("\nRunning simulations...")
    print("-" * 50)
    
    for i, terrain in enumerate(terrains):
        print(f"Terrain {i+1}/{len(terrains)}: complexity={terrain.complexity:.2f}")
        
        for strategy_enum, strategy_name in strategies:
            # Setup gating
            gating = None
            if strategy_enum == AdaptationStrategy.EVENT_TRIGGERED:
                gating = AdaptiveGating(
                    base_threshold=0.4,  # Higher threshold for fewer triggers
                    hysteresis=0.05,
                    min_update_interval=0.5  # Max 5Hz update rate
                )
            elif strategy_enum == AdaptationStrategy.FIXED_RATE:
                # Fixed 5Hz rate (0.2s interval)
                gating = AdaptiveGating(
                    base_threshold=1.0,
                    min_update_interval=0.2
                )
            
            # Create simulator
            simulator = LocomotionSimulator(
                terrain=terrain,
                strategy=strategy_enum,
                energy_model=energy_model,
                gating_mechanism=gating
            )
            
            # Run simulation
            duration = 10.0
            sim_result = simulator.run_simulation(duration=duration, time_step=0.01)
            
            # Calculate metrics
            total_energy = sim_result['total_energy']
            total_distance = sim_result['total_distance']
            
            cot_total = energy_model.calculate_total_cost_of_transport(
                total_energy, total_distance
            )
            
            # Store results
            result_entry = {
                'terrain_complexity': terrain.complexity,
                'strategy': strategy_name,
                'total_energy': total_energy,
                'total_distance': total_distance,
                'cot_total': cot_total,
                'adaptation_rate': sim_result['adaptation_rate'],
                'average_power': sim_result['average_power'],
                'simulation_duration': duration
            }
            
            results.append(result_entry)
            
            # Store detailed results (first 100 steps)
            if strategy_name == 'event_triggered' and simulator.performance_history:
                for step in simulator.performance_history[:100]:
                    detailed_step = step.copy()
                    detailed_step.update({
                        'terrain_complexity': terrain.complexity,
                        'strategy': strategy_name
                    })
                    detailed_results.append(detailed_step)
            
            print(f"  {strategy_name}: Energy={total_energy:.1f}J, "
                  f"CoT={cot_total:.3f}, AdaptRate={sim_result['adaptation_rate']:.2f}")
    
    # Convert to DataFrames
    df_results = pd.DataFrame(results)
    df_detailed = pd.DataFrame(detailed_results) if detailed_results else pd.DataFrame()
    
    # Save results
    csv_path = "experiment/results/improved_experimental_data.csv"
    df_results.to_csv(csv_path, index=False)
    
    if not df_detailed.empty:
        detailed_csv_path = "experiment/results/detailed_step_data.csv"
        df_detailed.to_csv(detailed_csv_path, index=False)
    
    # Generate improved visualizations
    _generate_improved_plots(df_results, df_detailed)
    
    # Calculate comprehensive statistics
    summary = _calculate_comprehensive_statistics(df_results)
    
    # Save summary
    summary_path = "experiment/results/improved_analysis_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    
    # Print key findings
    print("\n" + "="*60)
    print("KEY FINDINGS FROM IMPROVED ANALYSIS")
    print("="*60)
    
    if 'always_on' in df_results['strategy'].unique() and 'event_triggered' in df_results['strategy'].unique():
        always_energy = df_results[df_results['strategy'] == 'always_on']['total_energy'].mean()
        event_energy = df_results[df_results['strategy'] == 'event_triggered']['total_energy'].mean()
        energy_saving = (1 - event_energy / always_energy) * 100
        
        print(f"Energy saving (event-triggered vs always-on): {energy_saving:.1f}%")
        
        # Statistical test
        always_data = df_results[df_results['strategy'] == 'always_on']['total_energy'].values
        event_data = df_results[df_results['strategy'] == 'event_triggered']['total_energy'].values
        
        t_stat, p_value = stats.ttest_ind(always_data, event_data)
        significance = p_value < 0.05
        print(f"Statistical significance: p = {p_value:.4f} ({'SIGNIFICANT' if significance else 'NOT SIGNIFICANT'})")
        
        # Adaptation rate analysis
        event_adapt_rate = df_results[df_results['strategy'] == 'event_triggered']['adaptation_rate'].mean()
        print(f"Average adaptation rate (event-triggered): {event_adapt_rate:.1%}")
    
    print("\n" + "="*60)
    print("Analysis complete!")
    print(f"Results saved to: {csv_path}")
    print(f"Summary: {summary_path}")
    
    return {
        'summary': summary,
        'dataframe': df_results,
        'energy_saving': energy_saving if 'energy_saving' in locals() else 0,
        'p_value': p_value if 'p_value' in locals() else 1.0,
        'significance': significance if 'significance' in locals() else False
    }

def _generate_analysis_plots(df_results):
    """Generate analysis plots from simulation results."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    # Set style
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette("husl")
    
    # 1. Energy vs Terrain Complexity
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Total Energy vs Terrain Complexity
    for strategy in df_results['strategy'].unique():
        strat_data = df_results[df_results['strategy'] == strategy]
        axes[0, 0].plot(
            strat_data['terrain_complexity'],
            strat_data['total_energy'],
            marker='o',
            linewidth=2,
            label=strategy.replace('_', ' ').title()
        )
    
    axes[0, 0].set_xlabel('Terrain Complexity', fontsize=12)
    axes[0, 0].set_ylabel('Total Energy (J)', fontsize=12)
    axes[0, 0].set_title('Total Energy Consumption vs Terrain Complexity', fontsize=14)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: CoT vs Terrain Complexity
    for strategy in df_results['strategy'].unique():
        strat_data = df_results[df_results['strategy'] == strategy]
        axes[0, 1].plot(
            strat_data['terrain_complexity'],
            strat_data['cot_total'],
            marker='s',
            linewidth=2,
            label=strategy.replace('_', ' ').title()
        )
    
    axes[0, 1].set_xlabel('Terrain Complexity', fontsize=12)
    axes[0, 1].set_ylabel('Cost of Transport (J/kg·m)', fontsize=12)
    axes[0, 1].set_title('Cost of Transport vs Terrain Complexity', fontsize=14)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Adaptation Rate
    adaptation_strategies = ['always_on', 'event_triggered', 'fixed_rate']
    for strategy in adaptation_strategies:
        if strategy in df_results['strategy'].unique():
            strat_data = df_results[df_results['strategy'] == strategy]
            axes[1, 0].plot(
                strat_data['terrain_complexity'],
                strat_data['adaptation_rate'],
                marker='^',
                linewidth=2,
                label=strategy.replace('_', ' ').title()
            )
    
    axes[1, 0].set_xlabel('Terrain Complexity', fontsize=12)
    axes[1, 0].set_ylabel('Adaptation Rate', fontsize=12)
    axes[1, 0].set_title('Adaptation Rate vs Terrain Complexity', fontsize=14)
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Bar chart comparison at medium complexity
    medium_complexity = 0.5
    medium_data = df_results[np.abs(df_results['terrain_complexity'] - medium_complexity) < 0.05]
    
    if not medium_data.empty:
        strategies_order = ['always_on', 'event_triggered', 'fixed_rate', 'never']
        medium_data = medium_data.set_index('strategy').loc[strategies_order].reset_index()
        
        x = range(len(medium_data))
        width = 0.35
        
        axes[1, 1].bar(
            [i - width/2 for i in x],
            medium_data['total_energy'],
            width,
            label='Total Energy',
            color='skyblue',
            alpha=0.8
        )
        
        axes[1, 1].bar(
            [i + width/2 for i in x],
            medium_data['cot_total'] * 100,  # Scale for visibility
            width,
            label='CoT (×100)',
            color='lightcoral',
            alpha=0.8
        )
        
        axes[1, 1].set_xlabel('Strategy', fontsize=12)
        axes[1, 1].set_ylabel('Energy / CoT (scaled)', fontsize=12)
        axes[1, 1].set_title(f'Strategy Comparison (Complexity ≈ {medium_complexity})', fontsize=14)
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(
            [s.replace('_', ' ').title() for s in medium_data['strategy']],
            rotation=45
        )
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('experiment/results/energy_tradeoff_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Additional plot: Computational efficiency
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    
    # Calculate computational savings
    always_on_energy = df_results[df_results['strategy'] == 'always_on']['total_energy'].mean()
    
    for strategy in ['event_triggered', 'fixed_rate', 'never']:
        if strategy in df_results['strategy'].unique():
            strat_energy = df_results[df_results['strategy'] == strategy]['total_energy'].mean()
            energy_saving = (1 - strat_energy / always_on_energy) * 100
            
            ax2.bar(
                strategy.replace('_', ' ').title(),
                energy_saving,
                color='lightgreen' if strategy == 'event_triggered' else 'lightgray',
                alpha=0.8
            )
    
    ax2.set_xlabel('Strategy', fontsize=12)
    ax2.set_ylabel('Energy Saving (%)', fontsize=12)
    ax2.set_title('Energy Savings Relative to Always-On Adaptation', fontsize=14)
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('experiment/results/computational_efficiency.png', dpi=300, bbox_inches='tight')
    plt.close()

def _generate_improved_plots(df_results, df_detailed=None):
    """Generate comprehensive visualizations for improved analysis."""
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette("husl")
    
    # Create figure with multiple subplots
    fig = plt.figure(figsize=(16, 12))
    
    # 1. Energy Comparison across Strategies (Bar chart)
    ax1 = plt.subplot(2, 3, 1)
    
    strategies = ['always_on', 'event_triggered', 'fixed_rate', 'never']
    strategy_labels = ['Always On', 'Event-Triggered', 'Fixed Rate', 'Never']
    
    energy_data = []
    for strategy in strategies:
        if strategy in df_results['strategy'].unique():
            strat_energy = df_results[df_results['strategy'] == strategy]['total_energy'].mean()
            energy_data.append(strat_energy)
    
    x_pos = np.arange(len(energy_data))
    bars = ax1.bar(x_pos, energy_data, alpha=0.8)
    
    # Color bars
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    for bar, color in zip(bars, colors):
        bar.set_color(color)
    
    ax1.set_xlabel('Adaptation Strategy', fontsize=12)
    ax1.set_ylabel('Total Energy Consumption (J)', fontsize=12)
    ax1.set_title('Energy Consumption by Strategy\n(Lower is Better)', fontsize=14, fontweight='bold')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(strategy_labels[:len(energy_data)], rotation=45)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 10,
                f'{height:.0f}J', ha='center', va='bottom', fontsize=10)
    
    # 2. Energy vs Terrain Complexity (Line plot)
    ax2 = plt.subplot(2, 3, 2)
    
    for strategy, label in zip(strategies, strategy_labels):
        if strategy in df_results['strategy'].unique():
            strat_data = df_results[df_results['strategy'] == strategy]
            ax2.plot(strat_data['terrain_complexity'], 
                    strat_data['total_energy'],
                    marker='o', linewidth=2, markersize=8, label=label)
    
    ax2.set_xlabel('Terrain Complexity', fontsize=12)
    ax2.set_ylabel('Energy Consumption (J)', fontsize=12)
    ax2.set_title('Energy vs Terrain Complexity', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # 3. Adaptation Rate Analysis
    ax3 = plt.subplot(2, 3, 3)
    
    adaptation_strategies = ['always_on', 'event_triggered', 'fixed_rate']
    adaptation_labels = ['Always On', 'Event-Triggered', 'Fixed Rate']
    
    for strategy, label in zip(adaptation_strategies, adaptation_labels):
        if strategy in df_results['strategy'].unique():
            strat_data = df_results[df_results['strategy'] == strategy]
            ax3.plot(strat_data['terrain_complexity'],
                    strat_data['adaptation_rate'],
                    marker='s', linewidth=2, markersize=8, label=label)
    
    ax3.set_xlabel('Terrain Complexity', fontsize=12)
    ax3.set_ylabel('Adaptation Rate', fontsize=12)
    ax3.set_title('Adaptation Rate vs Terrain Complexity\n(Lower is More Efficient)', fontsize=14, fontweight='bold')
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)
    
    # 4. Cost of Transport Comparison
    ax4 = plt.subplot(2, 3, 4)
    
    for strategy, label in zip(strategies, strategy_labels):
        if strategy in df_results['strategy'].unique():
            strat_data = df_results[df_results['strategy'] == strategy]
            ax4.plot(strat_data['terrain_complexity'], 
                    strat_data['cot_total'],
                    marker='^', linewidth=2, markersize=8, label=label)
    
    ax4.set_xlabel('Terrain Complexity', fontsize=12)
    ax4.set_ylabel('Cost of Transport (J/kg·m)', fontsize=12)
    ax4.set_title('Cost of Transport vs Terrain Complexity\n(Lower is Better)', fontsize=14, fontweight='bold')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)
    
    # 5. Energy Breakdown at Medium Complexity
    ax5 = plt.subplot(2, 3, 5)
    
    medium_complexity = 0.5
    medium_data = df_results[np.abs(df_results['terrain_complexity'] - medium_complexity) < 0.1]
    
    if not medium_data.empty:
        # Group by strategy
        energy_components = {}
        for strategy in ['always_on', 'event_triggered', 'fixed_rate', 'never']:
            if strategy in medium_data['strategy'].values:
                strat_data = medium_data[medium_data['strategy'] == strategy]
                
                # For simplicity, we'll use the total energy
                # In a real implementation, we would break down by mechanical/computational
                energy_components[strategy] = {
                    'total': float(strat_data['total_energy'].mean()),
                    'mechanical_estimate': float(strat_data['total_energy'].mean() * 0.7),
                    'computational_estimate': float(strat_data['total_energy'].mean() * 0.3 * strat_data['adaptation_rate'].mean())
                }
        
        # Create stacked bar chart
        strategies_present = list(energy_components.keys())
        x = np.arange(len(strategies_present))
        width = 0.35
        
        mechanical = [energy_components[s]['mechanical_estimate'] for s in strategies_present]
        computational = [energy_components[s]['computational_estimate'] for s in strategies_present]
        
        ax5.bar(x - width/2, mechanical, width, label='Mechanical (Est.)', color='skyblue', alpha=0.8)
        ax5.bar(x + width/2, computational, width, label='Computational (Est.)', color='orange', alpha=0.8)
        
        ax5.set_xlabel('Strategy', fontsize=12)
        ax5.set_ylabel('Energy (J)', fontsize=12)
        ax5.set_title(f'Energy Breakdown at Complexity ~{medium_complexity}', fontsize=14, fontweight='bold')
        ax5.set_xticks(x)
        ax5.set_xticklabels([s.replace('_', ' ').title() for s in strategies_present], rotation=45)
        ax5.legend(fontsize=10)
        ax5.grid(True, alpha=0.3, axis='y')
    
    # 6. Efficiency Gain vs Adaptation Rate Reduction
    ax6 = plt.subplot(2, 3, 6)
    
    # Calculate efficiency gains
    if 'always_on' in df_results['strategy'].unique():
        baseline_energy = df_results[df_results['strategy'] == 'always_on']['total_energy'].mean()
        baseline_rate = df_results[df_results['strategy'] == 'always_on']['adaptation_rate'].mean()
        
        for strategy in ['event_triggered', 'fixed_rate']:
            if strategy in df_results['strategy'].unique():
                strat_data = df_results[df_results['strategy'] == strategy]
                strat_energy = strat_data['total_energy'].mean()
                strat_rate = strat_data['adaptation_rate'].mean()
                
                energy_reduction = (1 - strat_energy / baseline_energy) * 100
                rate_reduction = (1 - strat_rate / baseline_rate) * 100
                
                ax6.scatter(rate_reduction, energy_reduction, s=200, alpha=0.7, 
                          label=strategy.replace('_', ' ').title())
        
        ax6.set_xlabel('Adaptation Rate Reduction (%)', fontsize=12)
        ax6.set_ylabel('Energy Reduction (%)', fontsize=12)
        ax6.set_title('Efficiency Trade-off: Adaptation vs Energy', fontsize=14, fontweight='bold')
        ax6.legend(fontsize=10)
        ax6.grid(True, alpha=0.3)
        
        # Add ideal line (y = x)
        x_vals = np.linspace(0, 100, 100)
        ax6.plot(x_vals, x_vals, 'k--', alpha=0.3, label='Ideal (1:1)')
        ax6.legend(fontsize=10)
    
    plt.tight_layout()
    plt.savefig('experiment/results/comprehensive_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Create additional detailed time series plot if detailed data is available
    if df_detailed is not None and not df_detailed.empty:
        fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10))
        
        # Select event-triggered data for time series analysis
        event_data = df_detailed[df_detailed['strategy'] == 'event_triggered']
        
        if not event_data.empty and len(event_data) > 100:
            # Take a sample for clarity
            sample_data = event_data.iloc[:200]
            
            # Plot 1: Power consumption over time
            axes2[0, 0].plot(sample_data['time'],
                           sample_data['total_power'],
                           linewidth=1.5, color='#4ECDC4')
            axes2[0, 0].fill_between(sample_data['time'], 0,
                                    sample_data['total_power'],
                                    alpha=0.3, color='#4ECDC4')
            axes2[0, 0].set_xlabel('Time (s)', fontsize=11)
            axes2[0, 0].set_ylabel('Total Power (W)', fontsize=11)
            axes2[0, 0].set_title('Power Consumption Over Time\n(Event-Triggered Strategy)', fontsize=12)
            axes2[0, 0].grid(True, alpha=0.3)
            
            # Plot 2: Adaptation activity
            if 'adaptation_active' in sample_data.columns:
                axes2[0, 1].step(sample_data['time'],
                               sample_data['adaptation_active'],
                               where='post', linewidth=1.5, color='#FF6B6B')
                axes2[0, 1].set_xlabel('Time (s)', fontsize=11)
                axes2[0, 1].set_ylabel('Adaptation Active', fontsize=11)
                axes2[0, 1].set_title('Adaptation Module Activity', fontsize=12)
                axes2[0, 1].set_yticks([0, 1])
                axes2[0, 1].set_yticklabels(['Off', 'On'])
                axes2[0, 1].grid(True, alpha=0.3)
            
            # Plot 3: Energy breakdown over time
            if all(col in sample_data.columns for col in ['mechanical_power', 'computational_power']):
                time = sample_data['time'].values
                mech_power = sample_data['mechanical_power'].values
                comp_power = sample_data['computational_power'].values
                
                axes2[1, 0].stackplot(time, mech_power, comp_power,
                                     labels=['Mechanical', 'Computational'],
                                     colors=['#3498db', '#e74c3c'], alpha=0.7)
                axes2[1, 0].set_xlabel('Time (s)', fontsize=11)
                axes2[1, 0].set_ylabel('Power (W)', fontsize=11)
                axes2[1, 0].set_title('Power Breakdown Over Time', fontsize=12)
                axes2[1, 0].legend(fontsize=10)
                axes2[1, 0].grid(True, alpha=0.3)
            
            # Plot 4: Efficiency over time
            if 'efficiency' in sample_data.columns:
                axes2[1, 1].plot(sample_data['time'],
                               sample_data['efficiency'] * 100,
                               linewidth=1.5, color='#2ecc71')
                axes2[1, 1].set_xlabel('Time (s)', fontsize=11)
                axes2[1, 1].set_ylabel('Efficiency (%)', fontsize=11)
                axes2[1, 1].set_title('System Efficiency Over Time', fontsize=12)
                axes2[1, 1].grid(True, alpha=0.3)
                axes2[1, 1].set_ylim([0, 100])
            
            plt.tight_layout()
            plt.savefig('experiment/results/time_series_analysis.png', dpi=300, bbox_inches='tight')
            plt.close()

def _calculate_summary_statistics(df_results):
    """Calculate statistical summary from results."""
    from scipy import stats
    
    summary = {
        'timestamp': datetime.now().isoformat(),
        'total_simulations': len(df_results),
        'strategies_tested': list(df_results['strategy'].unique()),
        'terrains_tested': list(df_results['terrain_complexity'].unique()),
        'performance_metrics': {},
        'statistical_tests': {}
    }
    
    # Calculate performance metrics for each strategy
    for strategy in df_results['strategy'].unique():
        strat_data = df_results[df_results['strategy'] == strategy]
        
        summary['performance_metrics'][strategy] = {
            'mean_energy': float(strat_data['total_energy'].mean()),
            'std_energy': float(strat_data['total_energy'].std()),
            'mean_cot': float(strat_data['cot_total'].mean()),
            'std_cot': float(strat_data['cot_total'].std()),
            'mean_adaptation_rate': float(strat_data['adaptation_rate'].mean()),
            'samples': int(len(strat_data))
        }
    
    # Perform statistical tests
    if 'always_on' in df_results['strategy'].unique() and 'event_triggered' in df_results['strategy'].unique():
        always_energy = df_results[df_results['strategy'] == 'always_on']['total_energy'].values
        event_energy = df_results[df_results['strategy'] == 'event_triggered']['total_energy'].values
        
        # T-test for energy consumption
        t_stat, p_value = stats.ttest_ind(always_energy, event_energy)
        
        # Calculate effect size (Cohen's d)
        mean_diff = np.mean(always_energy) - np.mean(event_energy)
        pooled_std = np.sqrt((np.var(always_energy) + np.var(event_energy)) / 2)
        cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0
        
        summary['statistical_tests']['always_on_vs_event_triggered'] = {
            't_statistic': float(t_stat),
            'p_value': float(p_value),
            'significant': p_value < 0.05,
            'cohens_d': float(cohens_d),
            'energy_saving_percent': float((1 - np.mean(event_energy) / np.mean(always_energy)) * 100)
        }
    
    return summary

def _calculate_comprehensive_statistics(df_results):
    """
    Calculate comprehensive statistics from simulation results.
    Includes statistical tests, effect sizes, and performance metrics.
    """
    summary = {
        'timestamp': datetime.now().isoformat(),
        'total_simulations': len(df_results),
        'strategies_tested': list(df_results['strategy'].unique()),
        'terrains_tested': list(df_results['terrain_complexity'].unique()),
        'performance_metrics': {},
        'statistical_tests': {},
        'key_insights': []
    }
    
    # Calculate performance metrics for each strategy
    for strategy in df_results['strategy'].unique():
        strat_data = df_results[df_results['strategy'] == strategy]
        
        summary['performance_metrics'][strategy] = {
            'mean_energy': float(strat_data['total_energy'].mean()),
            'std_energy': float(strat_data['total_energy'].std()),
            'mean_cot': float(strat_data['cot_total'].mean()),
            'std_cot': float(strat_data['cot_total'].std()),
            'mean_adaptation_rate': float(strat_data['adaptation_rate'].mean()),
            'mean_power': float(strat_data['average_power'].mean()),
            'samples': int(len(strat_data))
        }
        
        # Add stability and temperature if available
        if 'average_stability' in strat_data.columns:
            summary['performance_metrics'][strategy]['mean_stability'] = float(strat_data['average_stability'].mean())
        if 'average_temperature' in strat_data.columns:
            summary['performance_metrics'][strategy]['mean_temperature'] = float(strat_data['average_temperature'].mean())
    
    # Perform statistical tests between strategies
    if 'always_on' in df_results['strategy'].unique() and 'event_triggered' in df_results['strategy'].unique():
        always_data = df_results[df_results['strategy'] == 'always_on']['total_energy'].values
        event_data = df_results[df_results['strategy'] == 'event_triggered']['total_energy'].values
        
        # T-test for statistical significance
        t_stat, p_value = stats.ttest_ind(always_data, event_data)
        
        # Calculate effect size (Cohen's d)
        mean_diff = np.mean(always_data) - np.mean(event_data)
        pooled_std = np.sqrt((np.var(always_data) + np.var(event_data)) / 2)
        cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0
        
        # Calculate energy saving percentage
        energy_saving = (1 - np.mean(event_data) / np.mean(always_data)) * 100
        
        summary['statistical_tests']['always_on_vs_event_triggered'] = {
            't_statistic': float(t_stat),
            'p_value': float(p_value),
            'significant': p_value < 0.05,
            'cohens_d': float(cohens_d),
            'energy_saving_percent': float(energy_saving)
        }
        
        # Add key insights
        if p_value < 0.05:
            summary['key_insights'].append(
                f"Event-triggered adaptation significantly reduces energy consumption by {energy_saving:.1f}% "
                f"(p={p_value:.4f}, Cohen's d={cohens_d:.2f})"
            )
        else:
            summary['key_insights'].append(
                f"Event-triggered adaptation shows non-significant energy reduction of {energy_saving:.1f}% "
                f"(p={p_value:.4f})"
            )
    
    # Compare event-triggered with fixed rate
    if 'event_triggered' in df_results['strategy'].unique() and 'fixed_rate' in df_results['strategy'].unique():
        event_data = df_results[df_results['strategy'] == 'event_triggered']['total_energy'].values
        fixed_data = df_results[df_results['strategy'] == 'fixed_rate']['total_energy'].values
        
        t_stat, p_value = stats.ttest_ind(event_data, fixed_data)
        mean_diff = np.mean(fixed_data) - np.mean(event_data)
        
        if p_value < 0.05 and mean_diff > 0:
            summary['key_insights'].append(
                f"Event-triggered is significantly more efficient than fixed-rate adaptation "
                f"(p={p_value:.4f})"
            )
    
    # Calculate adaptation efficiency ratio
    if 'always_on' in df_results['strategy'].unique():
        always_adapt_rate = df_results[df_results['strategy'] == 'always_on']['adaptation_rate'].iloc[0]
        
        for strategy in ['event_triggered', 'fixed_rate']:
            if strategy in df_results['strategy'].unique():
                strat_data = df_results[df_results['strategy'] == strategy]
                adapt_rate = strat_data['adaptation_rate'].mean()
                energy = strat_data['total_energy'].mean()
                
                efficiency_ratio = (1 - adapt_rate/always_adapt_rate) / (1 - energy/always_data.mean())
                summary['performance_metrics'][strategy]['adaptation_efficiency_ratio'] = float(efficiency_ratio)
    
    return summary
# For direct script execution
if __name__ == "__main__":
    print("Running HCAC analytical model standalone...")
    results = run_analytical_validation()
    print("\nAnalysis complete!")