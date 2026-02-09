import sys
import os
import time
from pathlib import Path

def setup_environment():
    """Ensure required directories exist."""
    dirs_to_create = ['experiment/results', 'experiment/logs', 'assets']
    for dir_path in dirs_to_create:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
    print("✓ Environment setup complete")

def check_dependencies():
    """Verify all required packages are installed."""
    required = ['numpy', 'scipy', 'pandas', 'matplotlib', 'seaborn']
    missing = []
    for package in required:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)
    
    if missing:
        print(f"✗ Missing: {missing}. Install with: pip install " + " ".join(missing))
        return False
    print("✓ Dependencies satisfied")
    return True

def main():
    print("\n" + "="*60)
    print("HCAC: HIERARCHICAL COMPUTE-AWARE ADAPTIVE CONTROL")
    print("Master Validation Pipeline")
    print("="*60)
    
    setup_environment()
    if not check_dependencies(): sys.exit(1)
    
    try:
        # Import experiment modules
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from experiment.hcac_analytical_model import run_improved_analytical_validation
        from experiment.generate_pareto_analysis import run_pareto_analysis
        
        # Phase 1: Statistical Validation
        print("\n[PHASE 1] Running Statistical Validation...")
        results = run_improved_analytical_validation()
        
        # Phase 2: Pareto Frontier Analysis
        print("\n[PHASE 2] Generating Pareto Frontier Analysis...")
        pareto_success = run_pareto_analysis()
        
        if results and pareto_success:
            print("\n" + "="*60)
            print("PIPELINE COMPLETE - SUCCESS")
            print(f"  Energy Savings: {results.get('energy_saving', 0):.1f}%")
            print(f"  P-Value: {results.get('p_value', 0):.4f}")
            print(f"  Artifacts: experiment/results/")
            print("="*60)
        
        return 0
        
    except Exception as e:
        print(f"\n✗ Critical Pipeline Error: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())