"""Physical columns required for deriving and describing AFM geometries."""

_GEOMETRY_PARAMETERS: tuple[tuple[str, str], ...] = (
    ("Slot_Number", "Nutzahl"),
    ("Pole_Number", "Polzahl"),
    ("Airgap", "Luftspaltlänge / mm"),
    ("Stator_Bore", "Statorinnendurchmesser / mm"),
    ("Stator_Lam_Dia", "Statoraußendurchmesser / mm"),
    ("Magnet_Arc_[ED]", "Magnetbogen / ° elektrisch"),
    ("Magnet_Length", "Magnetlänge / mm"),
    ("Slot_Width", "Nutbreite / mm"),
    ("Slot_Depth", "Nuttiefe / mm"),
    ("Magnet_Thickness", "Magnetdicke / mm"),
    ("Magnet_Embed_Depth", "Magnet-Einbettungstiefe / mm"),
    ("Stator_Lam_Length", "Statorblechpaketlänge / mm"),
    ("Rotor_Lam_Length", "Rotorblechpaketlänge / mm"),
    ("Slot_Opening", "Nutöffnung / mm"),
    ("Tooth_Tip_Depth", "Zahnkopftiefe / mm"),
    ("Slot_Corner_Radius", "Nut-Eckenradius / mm"),
)

GEOMETRY_INPUT_COLUMNS: tuple[str, ...] = tuple(
    name for name, _ in _GEOMETRY_PARAMETERS
)
GEOMETRY_AXIS_LABELS: dict[str, str] = dict(_GEOMETRY_PARAMETERS)
