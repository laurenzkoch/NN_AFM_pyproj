"""Validated messages exchanged with distributed simulation workers."""

import math
from typing import Literal, NotRequired, TypedDict

TaskKind = Literal["reference", "load"]


class SimulationTask(TypedDict):
    protocol_version: int
    task_id: str
    run_id: NotRequired[str]
    kind: TaskKind
    setup_fingerprint: str
    parameters: dict[str, float]


def parse_run_id(value: object) -> str:
    if (
            not isinstance(value, str)
            or len(value) != 32
            or any(
        character not in "0123456789abcdef"
        for character in value
    )
    ):
        raise ValueError(
            "The run ID must contain "
            "32 lowercase hexadecimal characters."
        )

    return value


def parse_simulation_task(payload: object) -> SimulationTask:
    if not isinstance(payload, dict):
        raise ValueError("The task must be a JSON object.")

    version = payload.get("protocol_version")

    if (
            isinstance(version, bool)
            or not isinstance(version, int)
            or version not in (1, 2)
    ):
        raise ValueError("Unsupported task protocol version.")

    task_id = payload.get("task_id")
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError("The task ID must be a nonempty string.")

    raw_kind = payload.get("kind")
    if raw_kind not in ("reference", "load"):
        raise ValueError("The task kind must be 'reference' or 'load'.")

    kind: TaskKind = "reference" if raw_kind == "reference" else "load"

    fingerprint = payload.get("setup_fingerprint")
    if (
            not isinstance(fingerprint, str)
            or len(fingerprint) != 64
            or any(
        character not in "0123456789abcdef"
        for character in fingerprint
    )
    ):
        raise ValueError(
            "The setup fingerprint must be a lowercase SHA-256 hash."
        )

    raw_parameters = payload.get("parameters")
    if not isinstance(raw_parameters, dict) or not raw_parameters:
        raise ValueError("The task must contain simulation parameters.")

    parameters: dict[str, float] = {}

    for name, value in raw_parameters.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Parameter names must be nonempty strings.")

        if type(value) not in (int, float):
            raise ValueError(f"Parameter {name!r} must be numeric.")

        try:
            number = float(value)
        except OverflowError as error:
            raise ValueError(
                f"Parameter {name!r} is too large."
            ) from error

        if not math.isfinite(number):
            raise ValueError(f"Parameter {name!r} must be finite.")

        parameters[name] = number

    task = SimulationTask(
        protocol_version=version,
        task_id=task_id,
        kind=kind,
        setup_fingerprint=fingerprint,
        parameters=parameters,
    )

    if version == 2 or "run_id" in payload:
        task["run_id"] = parse_run_id(payload.get("run_id"))

    return task
