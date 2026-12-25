"""First-class asyncio wrappers around the framex Python SDK."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Callable, Sequence

from ._runtime import FramexSession, PreviewHandle
from .composition import (
    ColorInput,
    Composition,
    NumberOrAnim,
    SequenceBuilder,
    analyze_audio,
    compare_images,
    doctor,
    fit_text,
    highlight_code,
    inspect_media,
    measure_text,
    parse_captions,
    probe,
    scene_schema,
)
from .types import (
    AudioAnalysisReport,
    BackendPreference,
    DoctorReport,
    FitTextResult,
    GridResult,
    HighlightedCode,
    HostProbeReport,
    ImageDiffReport,
    LayoutInspectResult,
    MediaInfo,
    OutputInput,
    ParsedCaptions,
    ProgressEvent,
    RenderResult,
    SceneDocument,
    StillBytesResult,
    StillResult,
    TextMetrics,
    ValidateResult,
)


class AsyncFramexSession:
    """Async context-managed persistent rendering session backed by `FramexSession`."""

    def __init__(self) -> None:
        self._session = FramexSession()

    @property
    def raw_session(self) -> FramexSession:
        return self._session

    async def close(self) -> None:
        await asyncio.to_thread(self._session.close)

    async def __aenter__(self) -> AsyncFramexSession:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()


def _unwrap_session(session: AsyncFramexSession | FramexSession | None) -> FramexSession | None:
    if isinstance(session, AsyncFramexSession):
        return session.raw_session
    return session


class AsyncComposition:
    """Async facade over `Composition` with fluent builder methods and awaitable engine ops."""

    def __init__(
        self,
        id: str,
        width: int,
        height: int,
        fps: float,
        total_frames: int,
        *,
        background: ColorInput | None = None,
        session: AsyncFramexSession | FramexSession | None = None,
    ) -> None:
        self._comp = Composition(
            id,
            width,
            height,
            fps,
            total_frames,
            background=background,
            session=_unwrap_session(session),
        )

    @classmethod
    def from_composition(
        cls,
        comp: Composition,
        *,
        session: AsyncFramexSession | FramexSession | None = None,
    ) -> AsyncComposition:
        raw = _unwrap_session(session) or comp._session
        cloned = Composition.from_scene_document(comp.to_scene_document(), session=raw)
        inst = object.__new__(cls)
        inst._comp = cloned
        return inst

    @classmethod
    def from_scene_document(
        cls,
        doc: SceneDocument | dict[str, Any],
        *,
        session: AsyncFramexSession | FramexSession | None = None,
    ) -> AsyncComposition:
        inst = object.__new__(cls)
        inst._comp = Composition.from_scene_document(doc, session=_unwrap_session(session))
        return inst

    def as_sync(self) -> Composition:
        return self._comp

    def background(self, color: ColorInput | None) -> AsyncComposition:
        self._comp.background(color)
        return self

    def preserve_3d(self, enabled: bool = True) -> AsyncComposition:
        self._comp.preserve_3d(enabled)
        return self

    def light_25d(self, **kwargs: Any) -> AsyncComposition:
        self._comp.light_25d(**kwargs)
        return self

    def camera(self, **kwargs: Any) -> AsyncComposition:
        self._comp.camera(**kwargs)
        return self

    def motion_blur(self, **kwargs: Any) -> AsyncComposition:
        self._comp.motion_blur(**kwargs)
        return self

    def font(self, family: str, file_path: str | Path) -> AsyncComposition:
        self._comp.font(family, file_path)
        return self

    def image(self, asset_id: str, file_path: str | Path) -> AsyncComposition:
        self._comp.image(asset_id, file_path)
        return self

    def image_sequence(
        self,
        asset_id: str,
        paths: Sequence[str | Path] | None = None,
        *,
        path_template: str | Path | None = None,
        start_number: int = 0,
        count: int = 0,
    ) -> AsyncComposition:
        self._comp.image_sequence(
            asset_id,
            paths,
            path_template=path_template,
            start_number=start_number,
            count=count,
        )
        return self

    def video(self, asset_id: str, file_path: str | Path) -> AsyncComposition:
        self._comp.video(asset_id, file_path)
        return self

    def lottie(self, asset_id: str, file_path: str | Path) -> AsyncComposition:
        self._comp.lottie(asset_id, file_path)
        return self

    def audio(self, file_path: str | Path, **kwargs: Any) -> AsyncComposition:
        self._comp.audio(file_path, **kwargs)
        return self

    def frame_keys(self, fn_or_list: Callable[[int], str | None] | Sequence[str | None]) -> AsyncComposition:
        self._comp.frame_keys(fn_or_list)
        return self

    def sequence(self, from_frame: int, duration: int) -> SequenceBuilder:
        return self._comp.sequence(from_frame, duration)

    def series(self, items: Sequence[dict[str, Any]], *, start_frame: int = 0) -> AsyncComposition:
        self._comp.series(items, start_frame=start_frame)
        return self

    def transition_series(
        self,
        items: Sequence[dict[str, Any]],
        *,
        start_frame: int = 0,
        audio_crossfade: bool = True,
    ) -> AsyncComposition:
        self._comp.transition_series(items, start_frame=start_frame, audio_crossfade=audio_crossfade)
        return self

    def to_scene_document(self) -> SceneDocument:
        return self._comp.to_scene_document()

    async def validate(
        self,
        *,
        raise_on_error: bool = True,
        session: AsyncFramexSession | FramexSession | None = None,
        timeout: float | None = None,
        cancel_event: Any = None,
        on_stderr: Callable[[str], None] | None = None,
    ) -> ValidateResult:
        return await asyncio.to_thread(
            self._comp.validate,
            raise_on_error=raise_on_error,
            session=_unwrap_session(session),
            timeout=timeout,
            cancel_event=cancel_event,
            on_stderr=on_stderr,
        )

    async def measure_text(
        self,
        text: str = "",
        *,
        session: AsyncFramexSession | FramexSession | None = None,
        **kwargs: Any,
    ) -> TextMetrics:
        return await asyncio.to_thread(
            self._comp.measure_text,
            text,
            session=_unwrap_session(session),
            **kwargs,
        )

    async def fit_text(
        self,
        text: str,
        *,
        target_width: float,
        session: AsyncFramexSession | FramexSession | None = None,
        **kwargs: Any,
    ) -> FitTextResult:
        return await asyncio.to_thread(
            self._comp.fit_text,
            text,
            target_width=target_width,
            session=_unwrap_session(session),
            **kwargs,
        )

    async def inspect_layout(
        self,
        frames: Sequence[int] | None = None,
        *,
        session: AsyncFramexSession | FramexSession | None = None,
        timeout: float | None = None,
        cancel_event: Any = None,
        on_stderr: Callable[[str], None] | None = None,
    ) -> LayoutInspectResult:
        return await asyncio.to_thread(
            self._comp.inspect_layout,
            frames,
            session=_unwrap_session(session),
            timeout=timeout,
            cancel_event=cancel_event,
            on_stderr=on_stderr,
        )

    async def still(
        self,
        output_path: str | Path,
        *,
        frame: int = 0,
        scale: float = 1.0,
        backend: BackendPreference = "auto",
        session: AsyncFramexSession | FramexSession | None = None,
        timeout: float | None = None,
        cancel_event: Any = None,
        on_stderr: Callable[[str], None] | None = None,
    ) -> StillResult:
        return await asyncio.to_thread(
            self._comp.still,
            output_path,
            frame=frame,
            scale=scale,
            backend=backend,
            session=_unwrap_session(session),
            timeout=timeout,
            cancel_event=cancel_event,
            on_stderr=on_stderr,
        )

    async def still_bytes(
        self,
        *,
        frame: int = 0,
        scale: float = 1.0,
        backend: BackendPreference = "auto",
        session: AsyncFramexSession | FramexSession | None = None,
        timeout: float | None = None,
        cancel_event: Any = None,
        on_stderr: Callable[[str], None] | None = None,
    ) -> StillBytesResult:
        return await asyncio.to_thread(
            self._comp.still_bytes,
            frame=frame,
            scale=scale,
            backend=backend,
            session=_unwrap_session(session),
            timeout=timeout,
            cancel_event=cancel_event,
            on_stderr=on_stderr,
        )

    async def grid(
        self,
        output_path: str | Path,
        frames: Sequence[int],
        *,
        cols: int = 4,
        tile_width: int | None = None,
        tile_height: int | None = None,
        padding: int = 16,
        background: ColorInput = "#1A1A1A",
        backend: BackendPreference = "auto",
        session: AsyncFramexSession | FramexSession | None = None,
        timeout: float | None = None,
        cancel_event: Any = None,
        on_stderr: Callable[[str], None] | None = None,
    ) -> GridResult:
        return await asyncio.to_thread(
            self._comp.grid,
            output_path,
            frames,
            cols=cols,
            tile_width=tile_width,
            tile_height=tile_height,
            padding=padding,
            background=background,
            backend=backend,
            session=_unwrap_session(session),
            timeout=timeout,
            cancel_event=cancel_event,
            on_stderr=on_stderr,
        )

    async def render(
        self,
        outputs: Sequence[OutputInput | dict[str, Any]],
        *,
        scale: float = 1.0,
        start_frame: int | None = None,
        end_frame: int | None = None,
        backend: BackendPreference = "auto",
        workers: int | None = None,
        chunks: int | None = None,
        muted: bool = False,
        cache_budget_mb: int | None = None,
        on_progress: Callable[[ProgressEvent], None] | None = None,
        session: AsyncFramexSession | FramexSession | None = None,
        timeout: float | None = None,
        cancel_event: Any = None,
        on_stderr: Callable[[str], None] | None = None,
    ) -> RenderResult:
        return await asyncio.to_thread(
            self._comp.render,
            outputs,
            scale=scale,
            start_frame=start_frame,
            end_frame=end_frame,
            backend=backend,
            workers=workers,
            chunks=chunks,
            muted=muted,
            cache_budget_mb=cache_budget_mb,
            on_progress=on_progress,
            session=_unwrap_session(session),
            timeout=timeout,
            cancel_event=cancel_event,
            on_stderr=on_stderr,
        )

    async def preview(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        scale: float = 0.5,
        backend: BackendPreference = "auto",
        open: bool = False,
    ) -> PreviewHandle:
        return await asyncio.to_thread(
            self._comp.preview,
            host=host,
            port=port,
            scale=scale,
            backend=backend,
            open=open,
        )


async def async_probe(
    *,
    session: AsyncFramexSession | FramexSession | None = None,
    timeout: float | None = None,
    cancel_event: Any = None,
    on_stderr: Callable[[str], None] | None = None,
) -> HostProbeReport:
    return await asyncio.to_thread(
        probe,
        session=_unwrap_session(session),
        timeout=timeout,
        cancel_event=cancel_event,
        on_stderr=on_stderr,
    )


async def async_doctor(
    *,
    session: AsyncFramexSession | FramexSession | None = None,
    timeout: float | None = None,
    cancel_event: Any = None,
    on_stderr: Callable[[str], None] | None = None,
) -> DoctorReport:
    return await asyncio.to_thread(
        doctor,
        session=_unwrap_session(session),
        timeout=timeout,
        cancel_event=cancel_event,
        on_stderr=on_stderr,
    )


async def async_scene_schema(
    *,
    session: AsyncFramexSession | FramexSession | None = None,
    timeout: float | None = None,
    cancel_event: Any = None,
    on_stderr: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    return await asyncio.to_thread(
        scene_schema,
        session=_unwrap_session(session),
        timeout=timeout,
        cancel_event=cancel_event,
        on_stderr=on_stderr,
    )


async def async_inspect_media(
    path: str | Path,
    *,
    session: AsyncFramexSession | FramexSession | None = None,
    timeout: float | None = None,
    cancel_event: Any = None,
    on_stderr: Callable[[str], None] | None = None,
) -> MediaInfo:
    return await asyncio.to_thread(
        inspect_media,
        path,
        session=_unwrap_session(session),
        timeout=timeout,
        cancel_event=cancel_event,
        on_stderr=on_stderr,
    )


async def async_analyze_audio(
    path: str | Path,
    *,
    session: AsyncFramexSession | FramexSession | None = None,
    **kwargs: Any,
) -> AudioAnalysisReport:
    return await asyncio.to_thread(
        analyze_audio,
        path,
        session=_unwrap_session(session),
        **kwargs,
    )


async def async_parse_captions(
    *,
    session: AsyncFramexSession | FramexSession | None = None,
    **kwargs: Any,
) -> ParsedCaptions:
    return await asyncio.to_thread(
        parse_captions,
        session=_unwrap_session(session),
        **kwargs,
    )


async def async_highlight_code(
    code: str,
    *,
    language: str = "txt",
    theme: str = "OneHalfDark",
    session: AsyncFramexSession | FramexSession | None = None,
    timeout: float | None = None,
    cancel_event: Any = None,
    on_stderr: Callable[[str], None] | None = None,
) -> HighlightedCode:
    return await asyncio.to_thread(
        highlight_code,
        code,
        language=language,
        theme=theme,
        session=_unwrap_session(session),
        timeout=timeout,
        cancel_event=cancel_event,
        on_stderr=on_stderr,
    )


async def async_compare_images(
    path_a: str | Path,
    path_b: str | Path,
    *,
    diff_output_path: str | Path | None = None,
    channel_threshold: int = 1,
    session: AsyncFramexSession | FramexSession | None = None,
    timeout: float | None = None,
    cancel_event: Any = None,
    on_stderr: Callable[[str], None] | None = None,
) -> ImageDiffReport:
    return await asyncio.to_thread(
        compare_images,
        path_a,
        path_b,
        diff_output_path=diff_output_path,
        channel_threshold=channel_threshold,
        session=_unwrap_session(session),
        timeout=timeout,
        cancel_event=cancel_event,
        on_stderr=on_stderr,
    )


async def async_measure_text(
    text: str = "",
    *,
    session: AsyncFramexSession | FramexSession | None = None,
    **kwargs: Any,
) -> TextMetrics:
    return await asyncio.to_thread(
        measure_text,
        text,
        session=_unwrap_session(session),
        **kwargs,
    )


async def async_fit_text(
    text: str,
    *,
    target_width: float,
    session: AsyncFramexSession | FramexSession | None = None,
    **kwargs: Any,
) -> FitTextResult:
    return await asyncio.to_thread(
        fit_text,
        text,
        target_width=target_width,
        session=_unwrap_session(session),
        **kwargs,
    )
