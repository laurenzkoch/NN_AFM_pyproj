"""Convert network responses into the existing simulation result types."""

import math

from src.modules.domain.reference_run import ReferenceRunResult


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Worker result contains a non-numeric value.")

    number: float = float(value)

    if not math.isfinite(number):
        raise ValueError("Worker result contains a non-finite value.")

    return number


def _result(response: dict[str, object]) -> object:
    status = response.get("status")

    if status == "rejected":
        if response.get("result") is not None:
            raise ValueError("Rejected task unexpectedly contains a result.")
        return None

    if status != "completed":
        raise ValueError(
            f"Task has no usable result: status={status!r}; "
            f"error={response.get('error')!r}"
        )

    result = response.get("result")
    if result is None:
        raise ValueError("Completed task is missing its result.")

    return result


def decode_reference_result(
        response: dict[str, object],
) -> ReferenceRunResult | None:
    result = _result(response)
    if result is None:
        return None

    fields = (
        "reference_speed_rpm",
        "back_emf_constant_ll_peak_vs_per_rad",
        "peak_back_emf_phase_v",
    )

    if not isinstance(result, dict) or set(result) != set(fields):
        raise ValueError("Worker returned an invalid reference result.")

    return ReferenceRunResult(
        reference_speed_rpm=_number(result["reference_speed_rpm"]),
        back_emf_constant_ll_peak_vs_per_rad=_number(
            result["back_emf_constant_ll_peak_vs_per_rad"]
        ),
        peak_back_emf_phase_v=_number(result["peak_back_emf_phase_v"]),
    )


def decode_load_result(
        response: dict[str, object],
        *,
        expected_columns: int,
) -> tuple[list[float] | None, bool]:
    if type(expected_columns) is not int or expected_columns <= 0:
        raise ValueError("expected_columns must be a positive integer.")

    result = _result(response)
    if result is None:
        return None, False

    if not isinstance(result, list) or len(result) != expected_columns:
        raise ValueError(
            "Worker returned an invalid number of result columns."
        )

    return [_number(value) for value in result], True
