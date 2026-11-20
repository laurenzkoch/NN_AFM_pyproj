"""Check AFM geometry without opening Motor-CAD."""

import math
from collections.abc import Mapping

_CORE_KEYS = frozenset(
    {
        "AFM_D_Rotor",
        "Airgap",
        "Magnet_Embed_Depth",
        "Magnet_Length",
        "Magnet_Thickness",
        "Motor_Length",
        "Pole_Number",
        "Rotor_Lam_Length",
        "Slot_Depth",
        "Slot_Number",
        "Slot_Opening",
        "Slot_Width",
        "Stator_Bore",
        "Stator_Lam_Dia",
        "Stator_Lam_Length",
        "Tooth_Tip_Depth",
    }
)


def geometry_rejection_reason(parameters: Mapping[str, float]) -> str | None:
    """Return the first failed check for the geometry values available."""
    for name in ("Slot_Number", "Pole_Number", "MagPhases"):
        value = parameters.get(name)
        if value is not None and (
            not math.isfinite(value) or value <= 0 or value != int(value)
        ):
            return f"{name} must be a positive integer."

    pole_count = parameters.get("Pole_Number")
    if pole_count is not None and int(pole_count) % 2:
        return "Pole_Number must be even."

    if not _CORE_KEYS.issubset(parameters):
        return None

    if any(not math.isfinite(parameters[name]) for name in _CORE_KEYS):
        return "Geometry contains a non-finite value."

    bore = parameters["Stator_Bore"]
    stator_diameter = parameters["Stator_Lam_Dia"]
    rotor_diameter = parameters["AFM_D_Rotor"]
    magnet_outer = rotor_diameter - 2 * parameters["Magnet_Embed_Depth"]
    magnet_inner = magnet_outer - 2 * parameters["Magnet_Thickness"]
    stator_length = parameters["Stator_Lam_Length"]
    magnet_length = parameters["Magnet_Length"]
    rotor_length = parameters["Rotor_Lam_Length"]
    slot_depth = parameters["Slot_Depth"]
    slot_width = parameters["Slot_Width"]
    slots = int(parameters["Slot_Number"])
    pole_pairs = int(parameters["Pole_Number"]) // 2
    min_motor_length = 2 * (stator_length + parameters["Airgap"] + magnet_length)
    min_motor_length += rotor_length

    checks = (
        (bore >= stator_diameter, "Stator bore reaches the stator outer diameter."),
        (parameters["Motor_Length"] < min_motor_length - 1e-6, "Motor is too short."),
        (slot_depth >= stator_length, "Slot depth reaches the stator length."),
        (min(rotor_length, magnet_length) < 0.25, "Rotor or magnet is too short."),
        (slot_width >= math.pi * bore / slots, "Slot width reaches the slot pitch."),
        (
            parameters["Tooth_Tip_Depth"] >= slot_depth,
            "Tooth tip reaches the slot depth.",
        ),
        (parameters["Slot_Opening"] > slot_width, "Slot opening exceeds slot width."),
        (
            min(stator_diameter, magnet_outer) <= max(bore, magnet_inner),
            "No active radial overlap.",
        ),
    )
    for failed, reason in checks:
        if failed:
            return reason

    shaft_diameter = parameters.get("Shaft_Dia")
    if shaft_diameter is not None and min(bore, magnet_inner) <= shaft_diameter:
        return "Shaft diameter reaches the bore or magnet inner diameter."

    shaft_hole = parameters.get("Shaft_Hole_Diameter")
    if shaft_hole is not None and shaft_hole >= stator_diameter:
        return "Shaft hole reaches the stator outer diameter."

    phases = parameters.get("MagPhases")
    if phases is not None:
        winding_divisor = int(phases) * math.gcd(slots, pole_pairs)
        if slots % winding_divisor:
            return "Winding is infeasible for the slot, pole and phase counts."

    return None
