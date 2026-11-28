"""Required fonts for generated reports."""

from matplotlib import font_manager


def require_arial() -> None:
    try:
        font_manager.findfont("Arial", fallback_to_default=False)
    except ValueError as error:
        raise RuntimeError(
            "Report generation requires Arial. Install Arial and restart the application."
        ) from error
