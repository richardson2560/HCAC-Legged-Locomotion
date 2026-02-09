# HCAC System Architecture & Logic Diagrams

## 1. High-Level Control Loop (Sequence Diagram)
This diagram illustrates the data flow between the robot's sensors, the HCAC Gating mechanism, and the motor controllers.

```mermaid
sequenceDiagram
    participant S as Proprioceptive Sensors
    participant G as HCAC Gating Logic
    participant AM as Adaptation Module (CNN/LSTM)
    participant P as Base Policy (MLP)
    participant M as Motor Actuators (PD/Torque)

    loop Every 1ms (1kHz)
        S->>G: Send Proprioceptive State (o_t)
        
        alt Novelty Score ||o_t - o_hat|| > Threshold (η)
            G->>AM: TRIGGER: Activate Adaptation
            AM->>AM: Update Latent Vector (z_t)
            AM-->>G: Return updated z_t
        else Stability Detected
            G->>G: Use Cached Latent Vector (z_cached)
        end

        G->>P: Provide [o_t, z]
        P->>M: Compute Joint Torques (τ)
        M-->>S: Resulting Movement
    end
```

## 2. Adaptation State Machine (State Diagram)
This diagram defines the logic governing the "Computational Energy Tax" reduction.

```mermaid
stateDiagram-v2
    [*] --> Idle_LowPower
    
    state Idle_LowPower {
        direction lr
        [*] --> Compute_Base_Policy
        Compute_Base_Policy --> Check_Trigger
    }

    Idle_LowPower --> Active_HighPower : Event Triggered (Novelty > η)
    Idle_LowPower --> Active_HighPower : Safety Timeout (Force Update)

    state Active_HighPower {
        direction lr
        [*] --> Update_Environmental_Latents
        Update_Environmental_Latents --> Recalibrate_Control
    }

    Active_HighPower --> Idle_LowPower : Convergence Reached
    Active_HighPower --> Idle_LowPower : Error < η - Hysteresis
```

## 3. Three-Level Hierarchy (Class/Block Diagram)
Detailed view of the HCAC hierarchical decision-making process.

```mermaid
graph TD
    subgraph Level_3 [Level 3: Strategic - 1Hz]
        A[Battery Monitoring] --> B[Terrain Complexity Estimation]
        B --> C[Dynamic Threshold Tuning]
    end

    subgraph Level_2 [Level 2: Adaptive Gating - 10-50Hz]
        C --> D{Event Trigger}
        D -- "Novelty > η" --> E[Adaptation Module]
        D -- "Novelty < η" --> F[Latent Caching]
    end

    subgraph Level_1 [Level 1: Reactive - 1kHz]
        E --> G[Base Policy MLP]
        F --> G
        G --> H[Torque Commands]
    end

    H --> I[Physical Robot/Sim]
    I -- Proprioception --> A
    I -- Observations --> D
```