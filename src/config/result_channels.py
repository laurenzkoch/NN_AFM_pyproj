"""Motor-CAD result channels in CSV order, with explicit NN participation."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ResultChannel:
    name: str
    label: str
    unit: str
    use_for_training: bool


RESULT_CHANNELS: tuple[ResultChannel, ...] = (
    ResultChannel("ShaftTorque", "Drehmoment", "Nm", True),
    ResultChannel("SystemEfficiency", "Systemeffizienz", "%", True),
    ResultChannel(
        "BMean_AirGap", "Durchschnittliche Flussdichte im Luftspalt", "T", True
    ),
    ResultChannel("ConductorLoss", "Wicklungsverluste", "W", True),
    ResultChannel("MagnetLoss", "Magnetverluste", "W", False),
    ResultChannel("StatorIronLoss_Total", "Eisenverluste im Stator", "W", True),
    ResultChannel("RotorIronLoss_Total", "Eisenverluste im Rotor", "W", True),
)
