from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from contextlib import ExitStack
from dataclasses import dataclass
from math import ceil
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

from src.adapters.pdf import PdfAdapter, PdfWorkers
from src.adapters.vlm import DetectorVlmRunner, VlmPageRunner
from src.models import UnifiedDocumentIR


@dataclass(frozen=True)
class ParseResult:
    source: Path
    ir: UnifiedDocumentIR | None
    error: Exception | None
    timings: dict[str, float]


class DocumentPipeline:
    def __init__(
        self,
        runner: VlmPageRunner | None = None,
        *,
        workers: int = 1,
        render_workers: int = 0,
        max_inflight_pages: int = 16,
        batch_wait_ms: int = 15,
        extract_diagrams: bool = True,
        device: str = "cpu",
    ) -> None:
        if (
            min(workers, max_inflight_pages) < 1
            or min(render_workers, batch_wait_ms) < 0
        ):
            raise ValueError("Invalid pipeline limits")
        if (
            workers > 1
            and runner is not None
            and not isinstance(runner, DetectorVlmRunner)
        ):
            raise ValueError(
                "Concurrent documents require a detector VLM profile or native mode"
            )
        self.runner = runner
        self.workers = min(workers, max_inflight_pages)
        self.render_workers = render_workers
        self.max_inflight_pages = max_inflight_pages
        self.batch_wait_ms = batch_wait_ms
        self.extract_diagrams = extract_diagrams
        self.device = device
        self.metrics = {}

    def _parse(
        self, source: Path, resources: PdfWorkers, asset_dir: Path | None
    ) -> ParseResult:
        started = perf_counter()
        adapter = PdfAdapter(
            self.runner,
            asset_dir=asset_dir,
            extract_diagrams=self.extract_diagrams,
            device=self.device,
            workers=resources,
        )
        ir = None
        error = None
        try:
            ir = adapter.parse(source)
        except Exception as exc:  # noqa: BLE001
            error = exc.with_traceback(None)
        return ParseResult(
            source, ir, error, {**adapter.timings, "total_s": perf_counter() - started}
        )

    def parse_many(
        self,
        sources: Iterable[Path | str],
        *,
        assets: Callable[[Path], Path | None] | None = None,
    ) -> Iterator[ParseResult]:
        paths = iter(map(Path, sources))
        started = perf_counter()
        pages = 0
        durations = []
        failed = 0
        with ExitStack() as stack:
            renders = (
                stack.enter_context(
                    ProcessPoolExecutor(
                        max_workers=self.render_workers, mp_context=get_context("spawn")
                    )
                )
                if self.render_workers
                else None
            )
            stream = None
            if isinstance(self.runner, DetectorVlmRunner):
                stream = stack.enter_context(
                    self.runner.open_stream(
                        batch_wait_ms=self.batch_wait_ms if self.workers > 1 else None
                    )
                )
            documents = stack.enter_context(
                ThreadPoolExecutor(
                    max_workers=self.workers, thread_name_prefix="document"
                )
            )
            pending = set()
            resources = PdfWorkers(
                stream, renders, self.max_inflight_pages // self.workers
            )
            while True:
                while len(pending) < self.workers:
                    source = next(paths, None)
                    if source is None:
                        break
                    pending.add(
                        documents.submit(
                            self._parse,
                            source,
                            resources,
                            assets(source) if assets else None,
                        )
                    )
                if not pending:
                    break
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    result = future.result()
                    if result.ir is None:
                        failed += 1
                    else:
                        pages += result.ir.metadata.pages_or_slides or 0
                        durations.append(result.timings["total_s"])
                    yield result
        elapsed = perf_counter() - started
        self.metrics = {
            "elapsed_s": elapsed,
            "pages": pages,
            "documents": len(durations),
            "failed": failed,
            "pages_per_second": pages / max(elapsed, 1e-9),
        }
        if durations:
            durations.sort()
            for percentile in (50, 95):
                self.metrics[f"document_p{percentile}_s"] = durations[
                    ceil(len(durations) * percentile / 100) - 1
                ]
        if stream:
            self.metrics.update(stream.metrics())
