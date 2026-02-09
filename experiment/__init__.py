"""
HCAC Analytical Validation Package.
"""

__version__ = "0.1.0"
__author__ = "HCAC Research Team"

# Export main classes and functions
from .hcac_analytical_model import (
    AdaptationStrategy,
    MotorParameters,
    RobotConfiguration,
    TerrainProfile,
    EnergyModel,
    AdaptiveGating,
    LocomotionSimulator,
    run_analytical_validation
)

from .synthetic_data_generator import (
    TerrainType,
    SyntheticTerrain,
    TerrainGenerator,
    calculate_terrain_metrics
)

__all__ = [
    # From hcac_analytical_model
    'AdaptationStrategy',
    'MotorParameters',
    'RobotConfiguration', 
    'TerrainProfile',
    'EnergyModel',
    'AdaptiveGating',
    'LocomotionSimulator',
    'run_analytical_validation',
    
    # From synthetic_data_generator
    'TerrainType',
    'SyntheticTerrain',
    'TerrainGenerator',
    'calculate_terrain_metrics'
]