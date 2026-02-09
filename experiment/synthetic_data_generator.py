"""
Synthetic data generator for terrain and sensor profiles.
Provides realistic data for analytical model validation.
"""

import numpy as np
from typing import List, Dict, Tuple
from dataclasses import dataclass
from enum import Enum

class TerrainType(Enum):
    """Types of terrain for synthetic generation."""
    FLAT = "flat"
    ROUGH = "rough"
    STAIRS = "stairs"
    SLOPED = "sloped"
    OBSTACLES = "obstacles"
    MIXED = "mixed"

@dataclass
class SyntheticTerrain:
    """Synthetic terrain profile with physical properties."""
    terrain_type: TerrainType
    length: float  # meters
    complexity: float  # 0.0 to 1.0
    height_profile: np.ndarray
    friction_profile: np.ndarray
    resolution: float = 0.01  # meters per sample
    
    @property
    def sample_count(self) -> int:
        """Number of samples in the profile."""
        return len(self.height_profile)
    
    @property
    def slope_profile(self) -> np.ndarray:
        """Calculate slope from height profile."""
        return np.gradient(self.height_profile) / self.resolution

class TerrainGenerator:
    """
    Generate synthetic terrain profiles for simulation.
    """
    
    def __init__(self, seed: int = 42):
        np.random.seed(seed)
    
    def generate_flat_terrain(self, length: float = 10.0) -> SyntheticTerrain:
        """Generate perfectly flat terrain."""
        samples = int(length / 0.01)
        height = np.zeros(samples)
        friction = np.ones(samples) * 0.8  # Consistent high friction
        
        return SyntheticTerrain(
            terrain_type=TerrainType.FLAT,
            length=length,
            complexity=0.0,
            height_profile=height,
            friction_profile=friction
        )
    
    def generate_rough_terrain(self, 
                             length: float = 10.0,
                             roughness: float = 0.5) -> SyntheticTerrain:
        """
        Generate rough terrain with specified roughness.
        
        Args:
            length: Terrain length in meters
            roughness: Roughness factor (0.0 to 1.0)
        """
        samples = int(length / 0.01)
        
        # Generate fractal noise for realistic roughness
        x = np.linspace(0, length, samples)
        
        # Multiple frequencies for fractal appearance
        height = np.zeros(samples)
        for freq in [1, 2, 4, 8, 16]:
            scale = roughness / freq
            height += scale * np.sin(2 * np.pi * freq * x / length + 
                                   np.random.random() * 2 * np.pi)
        
        # Add some random peaks
        num_peaks = int(roughness * 20)
        for _ in range(num_peaks):
            pos = np.random.randint(0, samples)
            width = np.random.randint(10, 100)
            height += roughness * 0.3 * np.exp(-((x - x[pos]) ** 2) / (2 * (width/1000) ** 2))
        
        # Friction varies with height changes
        slope = np.abs(np.gradient(height))
        friction = 0.8 - 0.4 * slope / np.max(slope) if np.max(slope) > 0 else 0.8
        
        return SyntheticTerrain(
            terrain_type=TerrainType.ROUGH,
            length=length,
            complexity=roughness,
            height_profile=height,
            friction_profile=np.full(samples, friction)
        )
    
    def generate_stair_terrain(self, 
                             length: float = 10.0,
                             step_height: float = 0.05,
                             step_width: float = 0.3) -> SyntheticTerrain:
        """Generate stair-like terrain."""
        samples = int(length / 0.01)
        x = np.linspace(0, length, samples)
        
        # Create stair pattern
        height = np.zeros(samples)
        num_steps = int(length / step_width)
        
        for i in range(num_steps):
            step_start = i * step_width
            step_end = (i + 1) * step_width
            mask = (x >= step_start) & (x < step_end)
            height[mask] = i * step_height
        
        # Adjust for final segment
        final_mask = x >= num_steps * step_width
        height[final_mask] = num_steps * step_height
        
        # Friction is consistent on steps, lower on edges
        friction = np.ones(samples) * 0.7
        for i in range(num_steps):
            edge_pos = i * step_width
            edge_idx = int(edge_pos / 0.01)
            if 0 <= edge_idx < samples:
                friction[edge_idx:edge_idx+5] = 0.5  # Lower friction on edges
        
        complexity = min(step_height * 10, 1.0)  # Higher steps = more complex
        
        return SyntheticTerrain(
            terrain_type=TerrainType.STAIRS,
            length=length,
            complexity=complexity,
            height_profile=height,
            friction_profile=friction
        )
    
    def generate_terrain_suite(self, 
                             base_length: float = 5.0) -> List[SyntheticTerrain]:
        """
        Generate a comprehensive suite of terrains for testing.
        
        Returns:
            List of terrain profiles with varying complexity
        """
        terrains = []
        
        # Generate terrains with increasing complexity
        complexities = [0.0, 0.2, 0.4, 0.6, 0.8]
        
        for complexity in complexities:
            if complexity == 0.0:
                terrain = self.generate_flat_terrain(base_length)
            elif complexity < 0.3:
                terrain = self.generate_rough_terrain(base_length, complexity)
            elif complexity < 0.7:
                terrain = self.generate_stair_terrain(
                    base_length, 
                    step_height=complexity * 0.08,
                    step_width=0.4 - complexity * 0.1
                )
            else:
                # Mixed complex terrain
                terrain = self.generate_rough_terrain(base_length, 0.7)
                # Add stairs on top
                stairs = self.generate_stair_terrain(
                    base_length,
                    step_height=0.06,
                    step_width=0.25
                )
                terrain.height_profile += stairs.height_profile * 0.5
                terrain.complexity = complexity
            
            # Add missing attributes needed by TerrainProfile
            terrain.friction_variation = np.std(terrain.friction_profile)
            terrain.obstacle_frequency = complexity * 0.2  # Simulated value
            terrain.step_height_std = np.std(terrain.height_profile)
            
            terrains.append(terrain)
        
        return terrains

def calculate_terrain_metrics(terrain: SyntheticTerrain) -> Dict[str, float]:
    """
    Calculate comprehensive metrics for terrain analysis.
    
    Args:
        terrain: Synthetic terrain profile
        
    Returns:
        Dictionary of terrain metrics
    """
    height = terrain.height_profile
    slope = terrain.slope_profile
    
    metrics = {
        'max_height': np.max(height),
        'min_height': np.min(height),
        'height_range': np.ptp(height),
        'mean_height': np.mean(height),
        'height_std': np.std(height),
        'max_slope': np.max(np.abs(slope)),
        'mean_slope': np.mean(np.abs(slope)),
        'slope_std': np.std(slope),
        'roughness_index': np.mean(np.abs(np.diff(height))),
        'friction_mean': np.mean(terrain.friction_profile),
        'friction_std': np.std(terrain.friction_profile)
    }
    
    return metrics

if __name__ == "__main__":
    # Test the terrain generator
    generator = TerrainGenerator()
    
    print("Testing Terrain Generator")
    print("-" * 40)
    
    # Generate a few sample terrains
    flat = generator.generate_flat_terrain(5.0)
    rough = generator.generate_rough_terrain(5.0, 0.5)
    stairs = generator.generate_stair_terrain(5.0)
    
    print(f"Flat terrain: complexity={flat.complexity:.2f}, samples={flat.sample_count}")
    print(f"Rough terrain: complexity={rough.complexity:.2f}, height_std={np.std(rough.height_profile):.3f}")
    print(f"Stair terrain: complexity={stairs.complexity:.2f}, steps={int(5.0/0.3)}")
    
    # Generate complete suite
    suite = generator.generate_terrain_suite()
    print(f"\nGenerated terrain suite with {len(suite)} terrains")
    
    for i, terrain in enumerate(suite):
        metrics = calculate_terrain_metrics(terrain)
        print(f"Terrain {i}: type={terrain.terrain_type.value}, "
              f"complexity={terrain.complexity:.2f}, "
              f"roughness={metrics['roughness_index']:.3f}")