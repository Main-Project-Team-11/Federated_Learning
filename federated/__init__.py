"""
federated package
FedMed Federated Infrastructure, FedAvg/FedProx Server & Simulation Package.
"""
from federated.fedprox import (
    compute_proximal_loss,
    select_participating_clients,
    snapshot_global_parameters,
)
from federated.server import aggregate_updates, federated_averaging

__all__ = [
    "federated_averaging",
    "aggregate_updates",
    "compute_proximal_loss",
    "snapshot_global_parameters",
    "select_participating_clients",
]
