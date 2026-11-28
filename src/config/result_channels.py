"""Motor-CAD result channels in CSV order, with explicit NN participation."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ResultChannel:
    name: str
    label: str
    unit: str
    use_for_training: bool


RESULT_CHANNELS: tuple[ResultChannel, ...] = (
    ResultChannel("ShaftTorque", "Torque", "Nm", True),
    ResultChannel("SystemEfficiency", "System efficiency", "%", True),
    ResultChannel("BMean_AirGap", "Average air-gap flux density", "T", True),
    ResultChannel("ConductorLoss", "Winding losses", "W", True),
    ResultChannel("MagnetLoss", "Magnetverluste", "W", False),
    ResultChannel("StatorIronLoss_Total", "Stator iron losses", "W", True),
    ResultChannel("RotorIronLoss_Total", "Rotor iron losses", "W", True),
)
