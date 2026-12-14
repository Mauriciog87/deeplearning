"""Protect input files before publishing local reports and database exports."""
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile


def validate_output(path, *, protected=(), suffix=None):
    target = Path(path)
    resolved = target.resolve()
    for item in protected:
        if item is None:
            continue
        source = Path(item)
        for ending in ('', '-wal', '-shm', '-journal'):
            candidate = Path(str(source) + ending)
            if (candidate.resolve() == resolved or
                    (target.exists() and candidate.exists() and target.samefile(candidate))):
                raise ValueError('La salida debe usar un archivo distinto de las entradas y del estado activo')
    if suffix and target.suffix.lower() != suffix:
        raise ValueError(f'La salida debe tener extensiÃ³n {suffix}')
    if target.is_symlink() or (target.exists() and not target.is_file()):
        raise ValueError('La salida debe ser un archivo regular')
    return target


@contextmanager
def _atomic_output(path, protected, suffix, **options):
    """Keep the previous file intact on failure, including during serialization."""
    protected = tuple(protected)
    target = validate_output(path, protected=protected, suffix=suffix)
    target.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(dir=target.parent, prefix=target.name + '.',
                                         suffix='.tmp', delete=False, **options)
    temporary = Path(stream.name)
    try:
        with stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        validate_output(target, protected=protected, suffix=suffix)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_text_output(path, *, protected=(), suffix=None):
    return _atomic_output(path, protected, suffix, mode='w', encoding='utf-8', newline='')


def atomic_bytes_output(path, *, protected=(), suffix=None):
    return _atomic_output(path, protected, suffix, mode='wb')
