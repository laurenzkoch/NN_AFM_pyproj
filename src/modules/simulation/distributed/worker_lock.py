"""Allow one Windows worker server per local task database."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def worker_database_lock(database_path: Path) -> Iterator[None]:
    import msvcrt

    database_path = database_path.resolve()
    database_path.parent.mkdir(parents=True, exist_ok=True)

    lock_path = database_path.with_name(
        database_path.name + ".lock"
    )

    with lock_path.open("a+b") as lock_file:
        lock_file.seek(0, 2)

        if lock_file.tell() == 0:
            lock_file.write(b"0")
            lock_file.flush()

        lock_file.seek(0)

        try:
            msvcrt.locking(
                lock_file.fileno(),
                msvcrt.LK_NBLCK,
                1,
            )
        except OSError as error:
            raise RuntimeError(
                "Cannot lock worker database; "
                "another worker may be using it: "
                f"{database_path}"
            ) from error

        try:
            yield
        finally:
            lock_file.seek(0)
            msvcrt.locking(
                lock_file.fileno(),
                msvcrt.LK_UNLCK,
                1,
            )
