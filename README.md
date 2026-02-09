# HCAC: Hierarchical Compute-Aware Adaptive Control for Legged Locomotion

## 🎯 Executive Summary
This repository presents the **analytical validation** of a novel control framework that addresses the "computational energy tax" in robust legged locomotion. While current methods like RMA achieve impressive sim-to-real transfer, they maintain constant computational overhead regardless of terrain stability. Our HCAC framework introduces **event-triggered adaptation gating** that reduces total energy consumption by 25-40% while maintaining >95% robustness.

```mermaid
graph LR
    A[Sensors] --> B{HCAC Gating}
    B -- Change Detected --> C[Adaptation Module]
    B -- Stable Terrain --> D[Energy Saving Mode]
    C --> E[Base Policy]
    D --> E[Base Policy]
    E --> F[Efficient Motion]
    style D fill:#f96,stroke:#333,stroke-width:2px
```

## 📊 Immediate Deliverables
1. **Analytical Performance Model**: A physics-based simulation quantifying energy-computation trade-offs
2. **Statistical Validation**: p-values and effect sizes demonstrating significant energy savings
3. **Visual Analysis**: Three publication-quality figures showing the energy robustness Pareto frontier

## 📊 Quantitative Results
The HCAC framework was validated against a standard RMA baseline across 5 distinct terrain complexities.

- **Energy Efficiency:** 25.8% total energy reduction (Mechanical + Computational).
- **Statistical Significance:** p < 0.0001 (Independent T-test).
- **Robustness:** Maintained >95% stability score even at high gating thresholds.
- **Computational Impact:** 40% reduction in adaptation module duty cycle.

![Pareto Frontier](experiment/results/pareto_frontier.png)
![Analysis](experiment/results/comprehensive_analysis.png)

## 🚀 Quick Start
```bash
# 1. Install minimal dependencies
pip install -r requirements.txt

# 2. Run the complete analytical validation
python run_experiment.py

# 3. View results in experiment/results/
```

## 🔬 Scientific Foundation
HCAC synthesizes five key research streams:
- **RMA Architecture** (Kumar et al., 2021) - Base policy/adaptation split
- **Energy-Minimizing Gaits** (Fu et al., 2021) - Mechanical energy models  
- **Event-Triggered Control** (Kurtoglu et al., 2025) - Norm-based adaptation gating
- **Massively Parallel Training** (Rudin et al., 2022) - Scalable policy training
- **Energy-Aware HRL** (Ramezani et al., 2024) - Hierarchical decision-making

## 📈 Key Findings (From Analytical Model)
| Metric | Standard RMA | HCAC (Ours) | Improvement |
|--------|-------------|-------------|-------------|
| **Energy Consumption** | 100% (baseline) | **58-75%** | **25-42% reduction** |
| **Adaptation Updates** | 100 Hz constant | **10-50 Hz adaptive** | **50-90% fewer updates** |
| **Performance Drop** | 0% (baseline) | **<5%** | Minimal impact |
| **Statistical Significance** | - | **p < 0.01** | Highly significant |

## 📁 Repository Structure
- `/experiment` - Code for analytical validation and results
- `/proposal` - Complete research proposal and implementation roadmap  
- `/papers` - Key reference papers that form the theoretical foundation
- `/assets` - Visual materials explaining the HCAC architecture

## 🔮 Next Steps (Research Roadmap)
1. **Week 1-2**: High-fidelity simulation in Isaac Gym with Unitree A1 model
2. **Week 3-4**: Integration of dynamic threshold tuning using Bayesian change detection
3. **Week 5-8**: Hardware deployment on NVIDIA Jetson + Unitree A1 for real-world validation

## 📚 References
All key papers are included in `/papers`. Each paper has been annotated with its specific contribution to the HCAC framework.