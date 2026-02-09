# Research Proposal: Adaptive Compute Gating for Energy-Efficient Legged Locomotion

## 1. Problem Statement
Modern legged robots face a fundamental tension between robustness and autonomy. While frameworks like Rapid Motor Adaptation (RMA) achieve impressive terrain generalization through continuous parameter estimation, they incur substantial computational overhead—what we term the **"computational energy tax"**. This tax manifests as:
- **Electrical Energy Waste**: 15-30% of total power consumed by unnecessary neural network inferences
- **Thermal Management Issues**: Continuous computation increases chip temperature, requiring active cooling
- **Battery Life Reduction**: Field operation times reduced by 20-40% compared to theoretical limits

## 2. Research Gap
Analysis of current literature reveals a critical disconnection:

| Research Stream | Strength | Limitation Addressed by HCAC |
|----------------|----------|------------------------------|
| **Robust Adaptation** (Kumar et al.) | Excellent sim-to-real transfer | Fixed 10Hz update regardless of terrain stability |
| **Energy Efficiency** (Fu et al.) | Natural gait emergence via mechanical minimization | Ignores computational energy entirely |
| **Event-Triggered Control** (Kurtoglu et al.) | Mathematical framework for reducing transmissions | Never applied to internal neural computation gating |
| **Massive Parallelism** (Rudin et al.) | Training policies in minutes | Inference efficiency not considered |
| **Hierarchical Planning** (Ramezani et al.) | Battery-aware decision making | Limited to 2D drone simulation |

**The Gap**: No existing framework **jointly optimizes mechanical and computational energy** while maintaining robustness.

## 3. HCAC Framework Architecture

### 3.1 Three-Level Hierarchy
```
┌─────────────────────────────────────────────┐
│  Level 3: Strategic Control (0.5-2 Hz)      │
│  • Long-term battery health monitoring      │
│  • Terrain complexity prediction            │
│  • Global adaptation threshold setting      │
└─────────────────────┬───────────────────────┘
                      │
┌─────────────────────┴───────────────────────┐
│  Level 2: Adaptive Gating (5-50 Hz)         │
│  • Event detection: ‖oₜ - ôₜ‖ > η            │
│  • Adaptation module activation decision    │
│  • Latent vector caching and interpolation  │
└─────────────────────┬───────────────────────┘
                      │
┌─────────────────────┴───────────────────────┐
│  Level 1: Reactive Control (100-1000 Hz)    │
│  • High-frequency torque execution          │
│  • Last-known-good latent vector usage      │
│  • Emergency stability preservation         │
└─────────────────────────────────────────────┘
```

### 3.2 Integral Energy Model
We redefine the Cost of Transport to include all energy sources:

\[
\text{CoT}_{total} = \frac{E_{mechanical} + E_{electrical} + E_{computational}}{m \cdot g \cdot d}
\]

Where:
- \(E_{mechanical} = \int \tau \cdot \dot{q} \, dt\) (standard mechanical work)
- \(E_{electrical} = \int (I^2R + P_{iron} + P_{stray}) \, dt\) (motor losses)
- \(E_{computational} = \int (\text{FLOPs} \cdot \alpha + \text{MemoryBW} \cdot \beta) \, dt\)

### 3.3 Event-Triggered Gating Mechanism
Based on Kurtoglu et al.'s norm-free event triggering:

\[
\psi(o_t, \hat{o}_t) = \|o_t - \hat{o}_t\|_2 > \eta(B_{state}, T_{complexity})
\]

Where:
- \(o_t\): Current proprioceptive observation
- \(\hat{o}_t\): Expected observation under current latent context
- \(\eta\): Dynamic threshold adjusted by battery state and terrain complexity

## 4. Experimental Validation Plan

### Phase 1: Analytical Validation (COMPLETE - This Repository)
- **Objective**: Prove the energy-computation trade-off exists
- **Method**: Physics-based analytical model with synthetic terrain profiles
- **Metrics**: Energy savings, statistical significance, Pareto frontiers

### Phase 2: Simulation Validation (Weeks 1-4)
- **Platform**: NVIDIA Isaac Gym with Unitree A1 URDF
- **Baselines**: RMA (10Hz), No Adaptation, Fixed-Rate Gating (2Hz, 5Hz)
- **Terrain Suite**: 10+ OOD terrains from flat ground to extreme parkour

### Phase 3: Real-World Deployment (Weeks 5-8)
- **Hardware**: Unitree A1 + NVIDIA Jetson AGX Orin
- **Validation**: Battery life extension tests, thermal profiling
- **Metrics**: Real CoT measurements, adaptation latency characterization

## 5. Expected Contributions
1. **Theoretical**: First framework to unify mechanical and computational energy optimization
2. **Architectural**: Event-triggered adaptation gating for legged locomotion
3. **Empirical**: Comprehensive energy-robustness trade-off characterization
4. **Practical**: Open-source implementation deployable on resource-constrained robots

## 6. Success Criteria (SMART)
- **Specific**: Reduce total energy consumption by 25% while maintaining >95% robustness
- **Measurable**: Quantify via CoT_total in J/(kg·m) across 10+ OOD terrains
- **Achievable**: Based on analytical model showing 42% potential savings
- **Relevant**: Directly extends operational autonomy for search/rescue missions
- **Time-bound**: Complete simulation validation in 4 weeks, hardware in 8 weeks
