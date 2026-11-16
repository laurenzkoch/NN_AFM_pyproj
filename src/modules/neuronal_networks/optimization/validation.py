"""Validate architecture-search sizes and worker budgets."""


def validate_search_settings(
    max_layers: int, max_neurons: int, step: int, trials: int, workers: int
) -> None:
    values = (max_layers, max_neurons, step, trials, workers)
    if any(type(value) is not int or value < 1 for value in values):
        raise ValueError("Search sizes must be positive integers")
    if max_neurons < step:
        raise ValueError("max_neurons must be >= neuron_step")
