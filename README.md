# Multi-Shot Full Waveform Inversion (FWI/EFWI) – Python Workflow (Single-Cell Summary)

1. **Environment Setup**
   - Install: numpy, scipy, matplotlib, devito (or similar solver)
   - Enable parallelization (MPI / multiprocessing / GPU)

2. **Model Initialization**
   - Define grid: (nx, nz[, ny], dx, dz[, dy], nt, dt)
   - Initialize model parameters:
     - Acoustic FWI → velocity (v)
     - Elastic FWI → Vp, Vs, ρ

3. **Survey Geometry (Multi-Shot Setup)**
   - Define multiple source locations (shots): S = {s₁, s₂, ..., sN}
   - Define receiver arrays for each shot
   - Assign source wavelet (e.g., Ricker)

4. **Observed Data (d_obs)**
   - Load field data OR simulate using true model
   - Organize per shot:
     d_obs = {d₁, d₂, ..., dN}

5. **Forward Modeling (Per Shot)**
   - For each shot sᵢ:
     - Solve wave equation
     - Generate synthetic data d_synᵢ

6. **Misfit Function (Global Objective)**
   - Total misfit over all shots:
     Φ(m) = 0.5 * Σᵢ ||d_obsᵢ - d_synᵢ||²

7. **Gradient Computation (Adjoint-State, Per Shot)**
   - For each shot sᵢ:
     - Forward propagate wavefield
     - Compute residual rᵢ = d_obsᵢ - d_synᵢ
     - Backpropagate residuals (adjoint wavefield)
     - Compute gradient contribution gᵢ

8. **Gradient Accumulation**
   - Sum contributions from all shots:
     g_total = Σᵢ gᵢ

9. **Preconditioning (Optional)**
   - Illumination compensation
   - Shot-wise normalization
   - Scaling for Vp, Vs, ρ (elastic case)

10. **Optimization Loop**
    - For each iteration:
      - Initialize total gradient = 0
      - Initialize total misfit = 0
      - Loop over all shots:
        - Forward modeling → d_synᵢ
        - Compute residual rᵢ
        - Accumulate misfit
        - Compute gradient gᵢ
        - Accumulate gradient
      - Update model:
        m_new = m_old - α * g_total
      - Optionally apply line search / L-BFGS

11. **Parallelization Strategy**
    - Distribute shots across CPUs/GPUs
    - Each processor handles one or more shots
    - Reduce (sum) gradients across processes

12. **Regularization**
    - Apply smoothing to model after update
    - Add constraints (bounds, TV, damping)

13. **Multi-Scale Strategy**
    - Start with low-frequency data
    - Gradually incorporate higher frequencies
    - Helps mitigate cycle skipping

14. **Shot Selection Strategy (Optional)**
    - Use subset of shots per iteration (stochastic FWI)
    - Random or cyclic batching for efficiency

15. **Stopping Criteria**
    - Max iterations OR
    - Misfit convergence OR
    - Gradient norm threshold

16. **Output & Validation**
    - Final inverted model
    - Compare observed vs synthetic data (per shot)
    - Analyze shot gathers for consistency

17. **Extensions**
    - 3D multi-shot inversion
    - Elastic multi-parameter inversion
    - Time-lapse (4D) multi-shot FWI
    - AI-assisted shot selection / optimization
