from __future__ import annotations

import os
import subprocess
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from multiprocessing import get_context
from multiprocessing.connection import Connection, wait
from pathlib import Path
from time import perf_counter

from src.adapters.vlm import VlmConfig, create_vlm_runner
from src.pipeline import DocumentPipeline, ParseResult


@dataclass(frozen=True)
class GpuEndpoint:
    device: str
    config: VlmConfig


def gpu_devices(count: int) -> list[str]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return [str(i) for i in range(count)]
    devices = [d.strip() for d in visible.split(",")]
    if len(devices) < count or any(d in ("", "-1") for d in devices):
        raise ValueError("Expected one visible CUDA device per endpoint")
    return devices[:count]


def _worker(channel: Connection, endpoint: GpuEndpoint, profile, options, factory):
    os.environ["CUDA_VISIBLE_DEVICES"] = endpoint.device
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    folders = {}

    def jobs():
        while True:
            channel.send(None)
            item = channel.recv()
            if item is None:
                return
            source, folder = item
            folders[source] = folder
            yield source

    with channel:
        try:
            with factory(profile, endpoint.config) as runner:
                pipeline = DocumentPipeline(runner, **options)
                for result in pipeline.parse_many(jobs(), assets=folders.pop):
                    if result.error is not None:
                        result = replace(result, error=RuntimeError(str(result.error)))
                    channel.send(result)
            channel.send(pipeline.metrics)
        except (BrokenPipeError, EOFError):
            return
        except Exception as exc:  # noqa: BLE001
            channel.send(f"{type(exc).__name__}: {exc}")


class GpuPipeline:
    def __init__(
        self,
        endpoints: Sequence[GpuEndpoint],
        profile: str,
        *,
        runner_factory=create_vlm_runner,
        **options,
    ):
        devices = [e.device for e in endpoints]
        urls = [e.config.base_url.rstrip("/") for e in endpoints]
        if (
            not endpoints
            or len(set(devices)) != len(devices)
            or len(set(urls)) != len(urls)
        ):
            raise ValueError("Expected distinct GPUs and distinct endpoints")
        self.endpoints = tuple(endpoints)
        self.profile = profile
        self.factory = runner_factory
        self.options = options
        self.metrics = {}

    def parse_many(
        self,
        sources: Iterable[Path | str],
        *,
        assets: Callable[[Path], Path | None] | None = None,
    ) -> Iterator[ParseResult]:
        paths = iter(map(Path, sources))
        ctx = get_context("spawn")
        active = {}
        stats = {}
        started = perf_counter()
        self.metrics = {}
        with ExitStack() as stack:
            for endpoint in self.endpoints:
                first = next(paths, None)
                if first is None:
                    break
                parent, child = ctx.Pipe()
                process = ctx.Process(
                    target=_worker,
                    args=(child, endpoint, self.profile, self.options, self.factory),
                    name=f"documind-gpu-{endpoint.device}",
                )
                stack.callback(_shutdown, process, parent)
                with child:
                    process.start()
                active[parent] = (endpoint.device, first)
            while active:
                for channel in wait(active):
                    device, first = active[channel]
                    try:
                        message = channel.recv()
                    except (EOFError, OSError) as exc:
                        raise RuntimeError(f"GPU {device} disconnected") from exc
                    if message is None:
                        source = first if first is not None else next(paths, None)
                        active[channel] = (device, None)
                        if source is None:
                            channel.send(None)
                        else:
                            channel.send((source, assets(source) if assets else None))
                    elif isinstance(message, ParseResult):
                        yield message
                    elif isinstance(message, dict):
                        stats[device] = message
                        del active[channel]
                    else:
                        raise RuntimeError(f"GPU {device}: {message}")

        elapsed = perf_counter() - started
        self.metrics = {
            key: sum(m[key] for m in stats.values())
            for key in ("pages", "documents", "failed")
        }
        self.metrics.update(
            elapsed_s=elapsed,
            pages_per_second=self.metrics["pages"] / max(elapsed, 1e-9),
            gpus=stats,
        )


def _shutdown(process, channel):
    channel.close()
    if process.pid is None:
        process.close()
        return
    process.join(timeout=5)
    if process.is_alive():
        process.terminate()
        process.join()
    process.close()


@contextmanager
def monitor_gpus(path: Path, devices: Sequence[str]):
    fields = "timestamp,index,utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        process = subprocess.Popen(
            [
                "nvidia-smi",
                "-i",
                ",".join(devices),
                f"--query-gpu={fields}",
                "--format=csv,nounits",
                "-l",
                "1",
            ],
            stdout=output,
        )
        try:
            yield
            if process.poll() is not None:
                raise RuntimeError("GPU monitoring stopped unexpectedly")
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait()
