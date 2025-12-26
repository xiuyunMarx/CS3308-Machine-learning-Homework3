import os
# Import standard libsvm functions
from libsvm.svmutil import svm_read_problem, svm_train, svm_predict
from typing import List, Tuple, Optional
def run_svm_experiments(sample_size:Optional[int]=None, 
                        cost:Optional[float] = None, 
                        gamma:Optional[float] = None,
                        dim:Optional[int]=None):
    dataset_path = 'w2a'
    
    
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset '{dataset_path}' not found.")
        return

    print(f"Loading dataset: {dataset_path}...")
    # y: labels, x: features

    y, x = svm_read_problem(dataset_path)
    if sample_size is not None:
        y = y[:sample_size]
        x = x[:sample_size]
        print(f"Using a sample size of {sample_size}.")
        
    # If dim is specified, reduce feature dimensions
    if dim is not None:
        print(f"Reducing feature dimensions to {dim}.")
        for i in range(len(x)):
            x[i] = {k: v for k, v in x[i].items() if k <= dim}
            
            
    # Define a list of parameter configurations to test
    configurations = []

    # If specific parameters are provided, run a custom experiment
    if cost is not None or gamma is not None:
        # Default values if not provided
        c_val = cost if cost is not None else 1.0
        # Default to RBF kernel (-t 2)
        param_str = f"-t 2 -c {c_val}"
        name_str = f"Custom RBF, C={c_val}"

        if gamma is not None:
            param_str += f" -g {gamma}"
            name_str += f", gamma={gamma}"
        
        configurations.append({'params': param_str, 'name': name_str})
    else:
        # Default configurations if no parameters are specified
        configurations = [
            # Linear Kernel experiments
            {'params': '-t 0 -c 1',    'name': 'Linear, C=1'},
            {'params': '-t 0 -c 10',   'name': 'Linear, C=10'},
            
            # RBF Kernel experiments
            {'params': '-t 2 -c 1 -g 1',    'name': 'RBF, C=1, gamma=1'},
            {'params': '-t 2 -c 10 -g 1',   'name': 'RBF, C=10, gamma=1'},
            {'params': '-t 2 -c 10 -g 0.1', 'name': 'RBF, C=10, gamma=0.1'},
        ]

    print("\n--- Performance Comparison (5-fold Cross Validation) ---")
    
    for config in configurations:
        print(f"\nExperiment: {config['name']}")
        print(f"Parameters: {config['params']}")
        
        # Add '-v 5' to perform 5-fold cross-validation
        # When -v is specified, svm_train returns the accuracy
        svm_train(y, x, config['params'] + ' -v 5')

    # Train a final model using the last configuration or specific defaults
    if configurations:
        last_config = configurations[-1]
        print(f"\n--- Final Model Training ({last_config['name']}) ---")
        model = svm_train(y, x, last_config['params'])
        
        print("Predicting on training data...")
        # svm_predict returns: predicted_labels, (accuracy, mse, squared_correlation), decision_values
        p_labels, p_acc, p_vals = svm_predict(y, x, model)
        print(f"Training Accuracy: {p_acc[0]}%")
        return p_acc[0]

if __name__ == "__main__":
    # Example 1: Run default benchmark
    # print("=== Running Default Benchmark ===")
    # run_svm_experiments()

    # Example 2: Run with specific parameters (Sample size=500, Dim=100, Cost=5, Gamma=0.5)
    accuracy:List[dict] = []
    print("\n=== Running Custom Experiment ===")
    for sample_size in [500, 1000, 2000]:
        for dim in [50, 100, 200]:
            for cost in [1, 5, 10]:
                for gamma in [0.1, 0.5, 1]:
                    acc = run_svm_experiments(sample_size=sample_size, dim=dim, cost=cost, gamma=gamma)
                    accuracy.append({
                        'sample_size': sample_size,
                        'dim': dim,
                        'cost': cost,
                        'gamma': gamma,
                        'accuracy': acc
                    })
    print("\n=== Summary of Custom Experiments ===")
    print("SampleSize\tDim\tCost\tGamma\tAccuracy")
    for result in accuracy:
        print(f"{result['sample_size']}\t{result['dim']}\t{result['cost']}\t{result['gamma']}\t{result['accuracy']}")