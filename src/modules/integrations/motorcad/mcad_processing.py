from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from time import perf_counter
from types import TracebackType
from typing import Self, TypeVar

import ansys.motorcad.core as pymotorcad

from src.config.config_mcad_parameters import (
    DEFAULT_VALUES,
    MCAD_RESULT_PARAMETERS,
    REFERENCE_SPEED_RPM,
)
from src.config.config_paths import PATH_MCAD_BASEFILE, PATH_MCAD_EXE
from src.modules.domain.reference_run import ReferenceRunResult
from src.modules.geometry.geometry_validation import geometry_rejection_reason
from src.modules.integrations.motorcad.mcad_errors import (
    MCADCalculationError,
    MCADCleanupError,
    MCADCommunicationError,
    MCADExecutionError,
    MCADInitializationError,
    MCADResultError,
)

T = TypeVar("T")
logger = logging.getLogger(__name__)


def _design_to_string(
    parameter_list: list[str],
    value_list: list[float | int],
) -> str:
    return "\n".join(
        f"\t\t{var}: {value}" for var, value in zip(parameter_list, value_list)
    )


def test_boundary_conditions(parameter_list: list[str], values: list[float]) -> bool:
    if len(parameter_list) != len(values):
        raise ValueError("The number of keys does not match the number of values.")

    parameters = dict(zip(parameter_list, values, strict=True))
    reason = geometry_rejection_reason(parameters)
    if reason is not None:
        logger.warning("Motor-CAD geometry rejected: %s", reason)
        return False

    phase_advance = parameters["PhaseAdvance"]
    if not 0 <= phase_advance < 90:
        logger.warning("Phase advance must be in [0, 90).")
        return False

    return True


def _is_communication_error(error: BaseException) -> bool:
    """Recognize transport errors and the observed SDK error message."""
    seen: set[int] = set()
    current: BaseException | None = error

    while current is not None and id(current) not in seen:
        seen.add(id(current))

        if isinstance(current, (ConnectionError, TimeoutError)):
            return True

        if "rpc communication failed" in str(current).casefold():
            return True

        current = current.__cause__ or current.__context__

    return False


class MCADProcessor:
    def __init__(self) -> None:
        self._close_attempted = False
        started = perf_counter()

        logger.info(
            "Creating Motor-CAD instance: executable=%s",
            PATH_MCAD_EXE,
        )

        try:
            pymotorcad.set_motorcad_exe(str(PATH_MCAD_EXE))

            self.mcad_process: pymotorcad.MotorCAD = pymotorcad.MotorCAD(
                open_new_instance=True,
                reuse_parallel_instances=False,
                keep_instance_open=False,
            )

        except (pymotorcad.MotorCADError, OSError) as exc:
            logger.error(
                "Motor-CAD instance creation failed: elapsed_s=%.3f detail=%s",
                perf_counter() - started,
                exc,
            )

            raise MCADInitializationError(
                f"Could not create Motor-CAD instance: {exc}"
            ) from exc

        logger.info(
            "Motor-CAD instance created: elapsed_s=%.3f",
            perf_counter() - started,
        )

    def __enter__(self) -> Self:
        try:
            self.start()
        except BaseException:
            try:
                self.close()
            except (
                MCADExecutionError,
                OSError,
            ):
                logger.exception("Motor-CAD cleanup failed after context startup error")
            raise

        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if exc_type is None:
            self.close()
            return

        try:
            self.close()
        except (
            MCADExecutionError,
            OSError,
        ):
            logger.exception(
                "Motor-CAD cleanup failed while handling another exception"
            )

    def start(self) -> None:
        logger.info("Configuring Motor-CAD instance.")

        self.set_value_in_mcad("MessageDisplayState", 2)

        self._call_mcad(
            operation="set_visible(False)",
            call=lambda: self.mcad_process.set_visible(False),
            error_type=MCADInitializationError,
        )

        logger.info("Motor-CAD instance configured.")

    def close(self) -> None:
        if self._close_attempted:
            logger.debug("Skipping repeated Motor-CAD close attempt.")
            return

        self._close_attempted = True
        started = perf_counter()

        logger.info("Closing Motor-CAD instance.")

        try:
            self._call_mcad(
                operation="quit",
                call=self.mcad_process.quit,
                error_type=MCADCleanupError,
            )
        except MCADExecutionError as exc:
            raise MCADCleanupError(
                f"Could not close Motor-CAD instance: {exc}"
            ) from exc

        # Preserve the existing pause before the worker exits.
        time.sleep(2)

        logger.info(
            "Motor-CAD quit completed: elapsed_s=%.3f",
            perf_counter() - started,
        )

    def open_motorcad_file(
        self,
        file_path: str | Path = PATH_MCAD_BASEFILE,
    ) -> None:
        path = Path(file_path).resolve()

        if not path.is_file():
            raise FileNotFoundError(f"Motor-CAD model file does not exist: {path}")

        started = perf_counter()

        logger.info(
            "Loading Motor-CAD model: path=%s",
            path,
        )

        self._call_mcad(
            operation=f"load_from_file(path={str(path)!r})",
            call=lambda: self.mcad_process.load_from_file(str(path)),
            error_type=MCADInitializationError,
        )

        logger.info(
            "Motor-CAD model loaded: path=%s elapsed_s=%.3f",
            path,
            perf_counter() - started,
        )

    def set_value_in_mcad(
        self,
        variable_name: str,
        value: float | bool,
    ) -> None:
        if not variable_name.strip():
            raise ValueError("variable_name must not be empty.")

        if not math.isfinite(value):
            raise ValueError(f"Value for {variable_name} must be finite.")

        logger.debug(
            "Setting MCAD variable: name=%s value=%r",
            variable_name,
            value,
        )

        self._call_mcad(
            operation=f"set_variable(name={variable_name!r}, value={value!r})",
            call=lambda: self.mcad_process.set_variable(
                variable_name,
                value,
            ),
        )

    def get_value_from_mcad(self, variable_name: str) -> float:
        if not variable_name.strip():
            raise ValueError("variable_name must not be empty.")

        raw_value = self._call_mcad(
            operation=f"get_variable(name={variable_name!r})",
            call=lambda: self.mcad_process.get_variable(variable_name),
        )

        if not isinstance(raw_value, (int, float, str)):
            raise MCADResultError(
                f"Expected a numeric value for {variable_name}; "
                f"received {type(raw_value).__name__}."
            )

        try:
            value = float(raw_value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise MCADResultError(
                f"Cannot convert {variable_name} to float: {raw_value!r}."
            ) from exc

        if not math.isfinite(value):
            raise MCADResultError(
                f"Motor-CAD returned a nonfinite value for {variable_name}: {value!r}."
            )

        logger.debug(
            "Read MCAD variable: name=%s value=%r",
            variable_name,
            value,
        )

        return value

    def do_calculation(self) -> bool:
        started = perf_counter()

        logger.info("Magnetic calculation started.")

        self._call_mcad(
            operation="do_magnetic_calculation",
            call=self.mcad_process.do_magnetic_calculation,
            error_type=MCADCalculationError,
        )

        logger.info(
            "Magnetic calculation completed: elapsed_s=%.3f",
            perf_counter() - started,
        )

        return True

    def execute_mcad_simulation(self) -> tuple[list[float] | None, bool]:
        def get_values(var_list: list[str]) -> list[float]:
            return [self.get_value_from_mcad(var) for var in var_list]

        all_parameters: list[str] = list(DEFAULT_VALUES.keys())
        all_values: list[float] = get_values(all_parameters)

        if test_boundary_conditions(all_parameters, all_values):
            if self.do_calculation():
                value_row = get_values(MCAD_RESULT_PARAMETERS)
                return value_row, True

            else:
                logger.error(
                    "Calculation failed\n%s",
                    _design_to_string(all_parameters, all_values),
                )
                return None, False
        else:
            logger.error(
                "Failed boundary check\n%s",
                _design_to_string(all_parameters, all_values),
            )
            return None, False

    def execute_reference_run(self) -> ReferenceRunResult | None:
        """Return None for boundary rejection or reference calculation failure."""
        temporary_values: dict[str, float | bool] = {
            "ShaftSpeed": REFERENCE_SPEED_RPM,
            "PeakCurrent": 0.0,
            "RMSCurrentDensity": 0.0,
            "PhaseAdvance": 0.0,
            "OpenCircuitCalculation": True,
            "BackEMFCalculation": True,
        }

        previous_values = {}

        for name in temporary_values:
            previous_values[name] = self._call_mcad(
                operation=f"read_reference_setting(name={name!r})",
                call=partial(
                    self.mcad_process.get_variable,
                    name,
                ),
            )

        try:
            for name, value in temporary_values.items():
                self.set_value_in_mcad(name, value)

            parameter_names = list(DEFAULT_VALUES)
            parameter_values = [
                self.get_value_from_mcad(name) for name in parameter_names
            ]
            design = _design_to_string(parameter_names, parameter_values)

            if not test_boundary_conditions(parameter_names, parameter_values):
                logger.warning(
                    "Reference rejected: reason=boundary_check\nDesign:\n%s",
                    design,
                )
                return None

            try:
                succeeded = self.do_calculation()
            except MCADCalculationError as exc:
                logger.warning(
                    "Reference rejected: reason=calculation_failure "
                    "error_type=%s detail=%s\nDesign:\n%s",
                    type(exc).__name__,
                    exc,
                    design,
                )
                return None

            if not succeeded:
                logger.warning(
                    "Reference rejected: reason=calculation_returned_false"
                    "\nDesign:\n%s",
                    design,
                )
                return None

            return ReferenceRunResult(
                reference_speed_rpm=self.get_value_from_mcad("ShaftSpeed"),
                back_emf_constant_ll_peak_vs_per_rad=(
                    self.get_value_from_mcad("Ke_Fundamental")
                ),
                peak_back_emf_phase_v=self.get_value_from_mcad("PeakBackEMFPhase"),
            )

        finally:
            for name, value in previous_values.items():
                self._call_mcad(
                    operation=f"restore_reference_setting(name={name!r})",
                    call=partial(
                        self.mcad_process.set_variable,
                        name,
                        value,
                    ),
                )

    @staticmethod
    def _call_mcad(
        operation: str,
        call: Callable[[], T],
        *,
        error_type: type[MCADExecutionError] = MCADExecutionError,
    ) -> T:
        started = perf_counter()

        logger.debug(
            "MCAD operation started: operation=%s",
            operation,
        )

        try:
            result = call()

        except (pymotorcad.MotorCADError, OSError) as exc:
            exception_type = (
                MCADCommunicationError if _is_communication_error(exc) else error_type
            )

            logger.error(
                "MCAD operation failed: "
                "operation=%s elapsed_s=%.3f "
                "error_type=%s detail=%s",
                operation,
                perf_counter() - started,
                type(exc).__name__,
                exc,
            )

            raise exception_type(f"{operation} failed: {exc}") from exc

        logger.debug(
            "MCAD operation completed: operation=%s elapsed_s=%.3f",
            operation,
            perf_counter() - started,
        )

        return result
