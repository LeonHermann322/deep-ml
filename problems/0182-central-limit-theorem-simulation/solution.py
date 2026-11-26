import numpy as np

def simulate_clt(distribution: str, n: int, runs: int = 10000, seed: int = 42) -> dict:
    """
    Simulate the Central Limit Theorem.


    Args:
        distribution (str): The distribution to sample from ('uniform', 'exponential', 'bernoulli').
        n (int): Sample size.
        runs (int): Number of repeated experiments.
        seed (int): Random seed for reproducibility.


    Returns:
        dict: {'mean': float, 'std': float} of the standardized sample means.
    """
    np.random.seed(seed)
    
    if distribution == "uniform":
        samples = np.random.uniform(0, 1, size=(runs, n))
        # For uniform(0,1): μ = 0.5, σ = √(1/12)
        population_mean = 0.5
        population_std = np.sqrt(1/12)
    elif distribution == "exponential":
        samples = np.random.exponential(1.0, size=(runs, n))
        # For exponential(scale=1.0): μ = 1.0, σ = 1.0
        population_mean = 1.0
        population_std = 1.0
    elif distribution == "bernoulli":
        samples = (np.random.rand(runs, n) < 0.3).astype(float)
        # For bernoulli(p=0.3): μ = 0.3, σ = √(0.3*0.7)
        population_mean = 0.3
        population_std = np.sqrt(0.3 * 0.7)
    else:
        raise ValueError()
    
    # Compute sample means for each run (shape: (runs,))
    sample_means = samples.mean(axis=1)
    
    # Standardize the sample means using CLT formula: (X̄ - μ) / (σ/√n)
    standardized_means = (sample_means - population_mean) / (population_std / np.sqrt(n))
    
    # Return mean and std of the standardized values
    return {'mean': standardized_means.mean(), 'std': standardized_means.std()}