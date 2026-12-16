from __future__ import annotations

import logging
import math
from collections.abc import Callable, Generator, Iterable
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    wait,
)
from multiprocessing.queues import Queue as ProcessQueue
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray

from src.config.config_mcad_parameters import DEFAULT_VALUES
from src.config.config_paths import PATH_DATA_MCAD_RESULTS
from src.config.simulation_settings import (
    DEFAULT_SIMULATION_TIMEOUTS,
    SimulationTimeouts,
)
from src.modules.data_management.simulation_metadata import (
    SimulationMetadata,
    build_simulation_metadata,
    metadata_for_operating_points,
)
from src.modules.domain.reference_run import ReferenceRunResult
from src.modules.geometry.geometry_validation import geometry_rejection_reason
from src.modules.runtime.cancellation import CancellationToken
from src.modules.runtime.events import EventType, PipelineEvent
from src.modules.simulation.execution.contracts import (
    AcknowledgedResultFuture,
    SimulationExecutor,
)
from src.modules.simulation.execution.lifecycle import managed_executor
from src.modules.simulation.operating_points import (
    generate_operating_points,
)
from src.modules.simulation.results.result_cache import ResultCache
from src.modules.simulation.results.result_processing import store_load_result
from src.modules.simulation.results.result_reuse import reuse_known_result
from src.modules.simulation.results.resume_index import ResumeIndex
from src.modules.simulation.simulation_types import (
    OperatingPoint,
    PendingRequest,
)

logger = logging.getLogger(__name__)


class MCADSimulation:
    def __init__(
        self,
        geometry_generator: Generator[dict[str, float]],
        operating_map: NDArray[np.float64],
        progress_queue: ProcessQueue[PipelineEvent],
        log_queue: ProcessQueue[logging.LogRecord],
        csv_path: Path,
        num_workers: int,
        temp_root: Path | None = None,
        cancellation: CancellationToken | None = None,
        *,
        executor_factory: Callable[[], SimulationExecutor] | None = None,
        cache_directory: Path | None = None,
        timeouts: SimulationTimeouts = DEFAULT_SIMULATION_TIMEOUTS,
        setup_metadata: SimulationMetadata | None = None,
    ) -> None:

        if type(num_workers) is not int or num_workers < 1:
            raise ValueError("num_workers must be a positive integer.")

        validated_map = np.array(
            operating_map,
            dtype=np.float64,
            copy=True,
        )

        if (
            validated_map.ndim != 2
            or validated_map.shape[1] != 3
            or validated_map.shape[0] == 0
        ):
            raise ValueError(
                "operating_map must have shape (N, 3) with N greater than zero."
            )

        if not np.isfinite(validated_map).all():
            raise ValueError("operating_map must contain only finite values.")

        if (validated_map[:, 0] < 0).any():
            raise ValueError("Normalized speed must not be negative.")

        validated_map.setflags(write=False)

        self.geometry_generator = geometry_generator
        self.operating_map: NDArray[np.float64] = validated_map
        self.progress_queue: ProcessQueue[PipelineEvent] = progress_queue
        self.log_queue: ProcessQueue[logging.LogRecord] = log_queue
        self.csv_path = csv_path
        self.num_workers = num_workers
        self._executor_factory = executor_factory
        self.timeouts = timeouts
        self.temp_root: Path | None = temp_root
        self.cancellation: CancellationToken = (
            cancellation if cancellation is not None else CancellationToken()
        )

        self.expected_metadata = metadata_for_operating_points(
            build_simulation_metadata() if setup_metadata is None else setup_metadata,
            self.operating_map,
        )

        self.result_cache = ResultCache(
            csv_path=self.csv_path,
            expected_metadata=self.expected_metadata,
            cache_directory=(
                PATH_DATA_MCAD_RESULTS if cache_directory is None else cache_directory
            ),
            cancellation=self.cancellation,
        )
        self._resume_index = ResumeIndex()

    def prepare_output(self) -> None:
        self.result_cache.prepare_output()
        self._resume_index = ResumeIndex.from_csv(
            self.csv_path,
            self.cancellation,
        )

    def run(self) -> None:
        self.cancellation.raise_if_requested()

        dc_bus_voltage_v: float = float(DEFAULT_VALUES["DCBusVoltage"])

        if not math.isfinite(dc_bus_voltage_v) or dc_bus_voltage_v <= 0:
            raise ValueError("DCBusVoltage must be finite and positive.")

        self._run_geometries(
            self.geometry_generator,
            dc_bus_voltage_v,
        )

        self.cancellation.raise_if_requested()

    def _create_executor(self) -> SimulationExecutor:
        if self._executor_factory is not None:
            return self._executor_factory()

        from src.modules.simulation.execution.local_executor import (
            create_local_executor,
        )

        return create_local_executor(
            num_workers=self.num_workers,
            log_queue=self.log_queue,
            temp_root=self.temp_root,
        )

    def _run_geometries(
        self,
        geometries: Iterable[dict[str, float]],
        dc_bus_voltage_v: float,
    ) -> None:
        self.cancellation.raise_if_requested()

        run_context: str = f"simulation={uuid4().hex[:12]}"
        started: float = perf_counter()
        geometry_count: int = 0

        logger.info(
            "Simulation stream started: %s workers=%d csv=%s",
            run_context,
            self.num_workers,
            self.csv_path,
        )

        with managed_executor(
            self._create_executor,
            log_context=run_context,
        ) as executor:
            for geometry_count, geometry in enumerate(
                geometries,
                start=1,
            ):
                self.cancellation.raise_if_requested()

                self._run_geometry(
                    executor,
                    geometry,
                    dc_bus_voltage_v,
                    log_context=(f"{run_context} geometry={uuid4().hex[:12]}"),
                )

            self.cancellation.raise_if_requested()

        logger.info(
            "Simulation stream completed: %s geometries=%d elapsed_s=%.3f",
            run_context,
            geometry_count,
            perf_counter() - started,
        )

    def _run_geometry(
        self,
        executor: SimulationExecutor,
        geometry: dict[str, float],
        dc_bus_voltage_v: float,
        *,
        log_context: str,
    ) -> None:
        self.cancellation.raise_if_requested()

        reason = geometry_rejection_reason(geometry)
        if reason is not None:
            dropped_points = len(self.operating_map)
            logger.info(
                "Geometry rejected before Motor-CAD: %s dropped_points=%d reason=%s",
                log_context,
                dropped_points,
                reason,
            )
            self._report_progress("dropped", dropped_points)
            return

        saved = self._resume_index.find(geometry, dc_bus_voltage_v)

        if saved is not None:
            points = tuple(
                generate_operating_points(
                    geometry,
                    saved.reference,
                    dc_bus_voltage_v,
                    self.operating_map,
                    cancellation=self.cancellation,
                    log_context=log_context,
                )
            )
            existing = saved.existing_indices(points)

            if existing:
                self._report_progress("existing", len(existing))
                logger.info(
                    "Resume geometry: %s existing_points=%d missing_points=%d",
                    log_context,
                    len(existing),
                    len(points) - len(existing),
                )

                if len(existing) < len(points):
                    self._run_load_points(
                        executor,
                        (
                            point
                            for index, point in enumerate(points)
                            if index not in existing
                        ),
                        log_context=log_context,
                        already_present=len(existing),
                    )

                self.cancellation.raise_if_requested()
                return

        reference_context: str = f"{log_context} task={uuid4().hex[:12]}"

        logger.debug(
            "Geometry parameters: %s parameters=%r",
            log_context,
            geometry,
        )

        reference_parameters: dict[str, float] = {
            **geometry,
            "DCBusVoltage": dc_bus_voltage_v,
        }

        logger.info(
            "Submitting reference task: %s",
            reference_context,
        )

        reference_future = executor.submit_reference(
            reference_parameters,
            log_context=reference_context,
        )
        reference = self._wait_for_reference(reference_future, reference_context)

        if reference is None:
            dropped_points: int = len(self.operating_map)

            logger.warning(
                "Reference rejected; dropping operating map and "
                "continuing with next geometry: "
                "%s dropped_points=%d reference_parameters=%r",
                reference_context,
                dropped_points,
                reference_parameters,
            )

            self._report_progress("dropped", dropped_points)
            return

        base_speed_rpm: float = reference.calculate_base_speed_rpm(dc_bus_voltage_v)

        logger.info(
            "Reference completed: "
            "%s reference_speed_rpm=%.6f "
            "Ke=%.12g peak_phase_back_emf_v=%.6f "
            "dc_bus_voltage_v=%.6f base_speed_rpm=%.6f",
            reference_context,
            reference.reference_speed_rpm,
            reference.back_emf_constant_ll_peak_vs_per_rad,
            reference.peak_back_emf_phase_v,
            dc_bus_voltage_v,
            base_speed_rpm,
        )

        operating_points = generate_operating_points(
            geometry,
            reference,
            dc_bus_voltage_v,
            self.operating_map,
            cancellation=self.cancellation,
            log_context=log_context,
        )

        self._run_load_points(executor, operating_points, log_context=log_context)
        self.cancellation.raise_if_requested()

        if isinstance(reference_future, AcknowledgedResultFuture):
            reference_future.acknowledge_consumed_result()

    def _wait_for_reference(
        self,
        future: Future[ReferenceRunResult | None],
        log_context: str,
    ) -> ReferenceRunResult | None:
        timeout = self.timeouts.reference_seconds
        deadline = perf_counter() + timeout

        while True:
            self.cancellation.raise_if_requested()

            completed, _ = wait(
                [future],
                timeout=0.1,
                return_when=FIRST_COMPLETED,
            )

            self.cancellation.raise_if_requested()

            if completed or future.done():
                return future.result()

            if perf_counter() >= deadline:
                raise TimeoutError(
                    f"Reference task exceeded {timeout:g} s: {log_context}"
                )

    def _run_load_points(
        self,
        executor: SimulationExecutor,
        batch: Iterable[OperatingPoint],
        *,
        log_context: str,
        already_present: int = 0,
    ) -> None:
        self.cancellation.raise_if_requested()

        requests: list[PendingRequest] = []
        accepted = already_present
        rejected = False

        for operating_point in batch:
            self.cancellation.raise_if_requested()

            if len(requests) >= self.num_workers or any(
                request.future.done() for request in requests
            ):
                stored, rejected = self._collect_results(
                    requests,
                    wait_for_all=False,
                )
                accepted += stored
                if rejected:
                    break

            accepted += self._submit_operating_point(
                executor,
                operating_point,
                requests,
            )
        else:
            stored, rejected = self._collect_results(requests)
            accepted += stored

        self.cancellation.raise_if_requested()

        if rejected:
            skipped = len(self.operating_map) - accepted
            logger.warning(
                "Operating map incomplete; continuing with next geometry: "
                "%s accepted_points=%d dropped_points=%d",
                log_context,
                accepted,
                skipped,
            )
            self._report_progress("dropped", skipped)

    def _submit_operating_point(
        self,
        executor: SimulationExecutor,
        operating_point: OperatingPoint,
        requests: list[PendingRequest],
    ) -> int:
        self.cancellation.raise_if_requested()

        parameters = operating_point.parameters
        lookup_parameters: dict[str, float] = {
            **parameters,
            **operating_point.csv_reference_values(),
        }

        if reuse_known_result(
            lookup_parameters,
            result_cache=self.result_cache,
            cancellation=self.cancellation,
            report_progress=self._report_progress,
            log_context=operating_point.log_context,
        ):
            return 1

        schema: tuple[str, ...] = tuple(lookup_parameters)
        point: NDArray[np.float64] = np.asarray(
            tuple(lookup_parameters.values()),
            dtype=np.float64,
        )

        duplicate = next(
            (
                request
                for request in requests
                if request.schema == schema
                and np.allclose(
                    request.point,
                    point,
                    rtol=1e-10,
                    atol=1e-9,
                )
            ),
            None,
        )

        if duplicate is not None:
            duplicate.count += 1

            logger.debug(
                "Combining duplicate request: %s original_task=%s count=%d",
                operating_point.log_context,
                duplicate.log_context,
                duplicate.count,
            )

            return 0

        task_context: str = (
            f"{operating_point.log_context} task={uuid4().hex[:12]}"
        ).strip()

        logger.debug(
            "Submitting load task: %s",
            task_context,
        )

        future = executor.submit_load(
            parameters,
            log_context=task_context,
        )

        requests.append(
            PendingRequest(
                schema=schema,
                point=point,
                future=future,
                operating_point=operating_point,
                log_context=task_context,
            )
        )

        return 0

    def _collect_results(
        self,
        requests: list[PendingRequest],
        *,
        wait_for_all: bool = True,
    ) -> tuple[int, bool]:
        pending = {request.future: request for request in requests}
        requests.clear()
        stored = 0
        rejected = False

        while pending:
            self.cancellation.raise_if_requested()

            completed, _ = wait(
                pending,
                timeout=0.1,
                return_when=FIRST_COMPLETED,
            )
            self.cancellation.raise_if_requested()

            for future in completed:
                request = pending.pop(future)

                if rejected:
                    # Surface executor errors even when the result is discarded.
                    future.result()
                    if isinstance(future, AcknowledgedResultFuture):
                        future.acknowledge_consumed_result()
                    continue

                if store_load_result(
                    request,
                    result_cache=self.result_cache,
                    cancellation=self.cancellation,
                    report_progress=self._report_progress,
                ):
                    stored += request.count
                else:
                    rejected = True

            if rejected:
                for future in tuple(pending):
                    if (
                        not isinstance(future, AcknowledgedResultFuture)
                        and future.cancel()
                    ):
                        del pending[future]

            now = perf_counter()
            timeout = self.timeouts.load_seconds
            for request in pending.values():
                if now - request.submitted_at >= timeout and not request.future.done():
                    raise TimeoutError(
                        f"Load task exceeded {timeout:g} s: {request.log_context}"
                    )

            if completed and not wait_for_all and not rejected:
                requests.extend(pending.values())
                break

        return stored, rejected

    def _report_progress(
        self,
        outcome: str,
        increment: int = 1,
    ) -> None:
        self.progress_queue.put(
            PipelineEvent(
                event_type=EventType.PROGRESS,
                increment=increment,
                outcome=outcome,
            )
        )
