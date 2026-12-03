"""The ``plan --serve`` co-process (plan §1.2, §3.5), seen from the plugin.

JSON lines with request ids on stdin/stdout; the first line of each
stream is ``hello``. The process runs in its own session (R2). Its stderr
lines are forwarded to the log; they are read whenever the plugin waits for
a reply and at every cycle, so no extra thread is needed.

A dead process, a broken pipe, an unreadable reply or a reply timeout is a
:class:`PlanCrash`. The plugin then restarts it and replays its mirror
(R14); after 3 crashes in 10 min it restarts it with ``--no-history``
(:class:`CrashCounter`).
"""

from __future__ import annotations

import contextlib
import fcntl
import os
import select
import signal
import subprocess
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from .formats import (
    AckReply,
    ErrorReply,
    FormatError,
    HelloReply,
    HelloRequest,
    PlanReply,
    PlanSettings,
    RunId,
    _Request,
    parse_document,
    parse_line,
    to_line,
)

#: Seconds to wait for one reply (a pack of 50k tasks takes ~0.2 s).
REPLY_TIMEOUT_S = 120.0
#: Less than this much of a reply within a reply timeout: the co-process
#: counts as hung (half a pipe buffer, so that a reader that was starved
#: while the co-process filled the pipe is never mistaken for that).
REPLY_MIN_BYTES = 32 << 10
#: fcntl's F_GETPIPE_SZ (Linux).
F_GETPIPE_SZ = 1032
CRASH_WINDOW_S = 600.0
CRASHES_BEFORE_NO_HISTORY = 3

R = TypeVar("R")


class PlanCrash(Exception):
    """The co-process died or misbehaved; restart and replay."""


class PlanError(Exception):
    """The co-process refused a request (an ``error`` reply)."""


#: After this long without a crash, plan --serve is started with history
#: again (R4-3).
HEALTHY_S = 1800.0


class CrashCounter:
    """Crash times; ``no_history`` once 3 crashes fell into 10 min, until a
    crash-free :data:`HEALTHY_S`."""

    def __init__(self, now: Callable[[], float] = time.monotonic) -> None:
        self.now = now
        self.times: deque[float] = deque()
        self.no_history = False

    def history_off(self) -> bool:
        """Whether the next start uses ``--no-history``."""
        if self.no_history and self.times and self.now() - self.times[-1] >= HEALTHY_S:
            self.no_history = False
            self.times.clear()
        return self.no_history

    def record(self) -> None:
        t = self.now()
        self.times.append(t)
        while self.times and t - self.times[0] > CRASH_WINDOW_S:
            self.times.popleft()
        if len(self.times) >= CRASHES_BEFORE_NO_HISTORY:
            self.no_history = True


class PlanProcess:
    """One running ``plan --serve``."""

    def __init__(
        self,
        binary: Path,
        *,
        no_history: bool,
        log: Callable[[str], None],
        timeout: float = REPLY_TIMEOUT_S,
        env: dict[str, str] | None = None,
    ) -> None:
        self.binary = binary
        self.no_history = no_history
        self.log = log
        self.timeout = timeout
        self._next_id = 1
        self._out_buf = bytearray()
        self._err_buf = b""
        #: stderr reached EOF: no longer selected (it would be readable,
        #: at EOF, for ever, review P10R3-4).
        self._err_closed = False
        #: Recent stderr lines (for refusal reasons).
        self.recent: deque[str] = deque(maxlen=1000)
        argv = [str(binary), "plan", "--serve"] + (
            ["--no-history"] if no_history else []
        )
        try:
            self.proc = subprocess.Popen(
                argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
                close_fds=True,
                env=env,
            )
        except OSError as e:
            raise PlanCrash(f"cannot start {binary} plan --serve: {e}") from e
        assert self.proc.stdout is not None
        assert self.proc.stderr is not None
        self._out = self.proc.stdout.fileno()
        self._err = self.proc.stderr.fileno()
        os.set_blocking(self._out, False)
        os.set_blocking(self._err, False)
        #: The hang threshold, at most half the stdout pipe's capacity (a
        #: starved reader finds a full pipe; review P10R5-5).
        self._min_bytes = REPLY_MIN_BYTES
        with contextlib.suppress(OSError, AttributeError):
            size = fcntl.fcntl(self._out, F_GETPIPE_SZ)
            self._min_bytes = max(1, min(REPLY_MIN_BYTES, size // 2))

    @property
    def pid(self) -> int:
        return self.proc.pid

    def hello(
        self,
        plugin_version: str,
        state_dir: Path,
        run_id: RunId,
        settings: PlanSettings,
    ) -> HelloReply:
        request = HelloRequest(
            id=self._take_id(),
            plugin_version=plugin_version,
            state_dir=str(state_dir),
            run_id=run_id,
            settings=settings,
        )
        self._write(to_line(request))
        text = self._read_line()
        try:
            reply = parse_document(HelloReply, text)
        except FormatError as e:
            raise PlanCrash(f"invalid hello reply: {e}") from e
        return reply

    def _take_id(self) -> int:
        i = self._next_id
        self._next_id += 1
        return i

    def request(self, make: Callable[[int], _Request], expect: type[R]) -> R:
        """Sends ``make(id)`` and returns its reply, which must be ``expect``."""
        return self.request_line(lambda i: to_line(make(i)), expect)

    def request_line(self, make: Callable[[int], bytes], expect: type[R]) -> R:
        """Sends the request line ``make(id)`` (already serialized, with its
        newline) and returns its reply, which must be ``expect``."""
        request_id = self._take_id()
        self._write(make(request_id))
        text = self._read_line()
        try:
            reply: Any = parse_line(PlanReply, text)
        except FormatError as e:
            raise PlanCrash(f"invalid reply: {e}: {text[:200]}") from e
        if isinstance(reply, ErrorReply):
            raise PlanError(reply.message)
        if reply.id != request_id:
            raise PlanCrash(f"reply id {reply.id} for request {request_id}")
        if not isinstance(reply, expect):
            raise PlanCrash(f"unexpected reply {type(reply).__name__}")
        return reply

    def ack(self, make: Callable[[int], _Request]) -> None:
        self.request(make, AckReply)

    def _write(self, data: bytes) -> None:
        assert self.proc.stdin is not None
        try:
            self.proc.stdin.write(data)
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as e:
            raise PlanCrash(f"cannot write to plan --serve: {e}") from e

    def _read_line(self) -> str:
        """One reply line. Linear in its size (a reply with 10^5-10^6
        predictions is 10^2 MB, P10): the buffer grows in place, and only
        new bytes are searched for the newline.

        The co-process counts as hung (review P10R3-4, P10R4-4) when, over
        a whole reply timeout, it sent less than :data:`REPLY_MIN_BYTES`.
        Each check first takes what is readable at that moment, so a reader
        that was starved (the GIL, a long scheduler pass) finds the bytes
        the co-process wrote meanwhile (at least a pipe's 64 KiB, if it
        kept writing) and is not mistaken for a hung co-process."""
        window = time.monotonic()
        window_bytes = 0
        searched = 0
        while True:
            nl = self._out_buf.find(b"\n", searched)
            if nl >= 0:
                line = bytes(self._out_buf[:nl])
                del self._out_buf[: nl + 1]
                return line.decode("utf-8", errors="replace")
            searched = len(self._out_buf)
            left = window + self.timeout - time.monotonic()
            fds = [self._out] if self._err_closed else [self._out, self._err]
            try:
                ready, _, _ = select.select(fds, [], [], max(0.0, left))
            except (OSError, ValueError) as e:
                raise PlanCrash(f"cannot read from plan --serve: {e}") from e
            if self._err in ready:
                self.drain_stderr()
            if self._out in ready:
                window_bytes += self._read_chunk()
                continue
            if time.monotonic() - window >= self.timeout:
                if window_bytes < self._min_bytes:
                    raise PlanCrash(
                        f"no reply from plan --serve within {self.timeout} s"
                        if not window_bytes and not self._out_buf
                        else "plan --serve sent less than "
                        f"{self._min_bytes} bytes of its reply in "
                        f"{self.timeout} s"
                    )
                window = time.monotonic()
                window_bytes = 0

    def _read_chunk(self) -> int:
        """Reads what is available on stdout; returns its size."""
        try:
            chunk = os.read(self._out, 1 << 20)
        except BlockingIOError:
            return 0
        except OSError as e:
            raise PlanCrash(f"cannot read from plan --serve: {e}") from e
        if not chunk:
            self.drain_stderr()
            code = self.proc.poll()
            raise PlanCrash(
                "plan --serve exited"
                + (f" with status {code}" if code is not None else "")
            )
        self._out_buf += chunk
        return len(chunk)

    def drain_stderr(self) -> None:
        """Forwards complete stderr lines to the log (non-blocking)."""
        while True:
            try:
                chunk = os.read(self._err, 1 << 16)
            except (BlockingIOError, OSError, ValueError):
                break
            if not chunk:
                self._err_closed = True
                break
            self._err_buf += chunk
        *lines, self._err_buf = self._err_buf.split(b"\n")
        for line in lines:
            text = line.decode("utf-8", errors="replace").strip()
            if text:
                self.recent.append(text)
                self.log(text)

    def refusal(self, task_id: str) -> str | None:
        """The reason of an ``add`` refusal, from the stderr line
        ``... task <id> refused: <reason>``."""
        needle = f"task {task_id} refused: "
        for text in reversed(self.recent):
            i = text.find(needle)
            if i >= 0:
                return text[i + len(needle) :]
        return None

    def alive(self) -> bool:
        return self.proc.poll() is None

    def kill(self) -> None:
        with contextlib.suppress(OSError):
            os.killpg(self.proc.pid, signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired, OSError):
            self.proc.wait(timeout=5)
        self._close_pipes()

    def close(self, timeout: float = 10.0) -> None:
        """Closes stdin (EOF ends the server), waits, kills if needed."""
        assert self.proc.stdin is not None
        with contextlib.suppress(OSError, ValueError):
            self.proc.stdin.close()
        try:
            self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.kill()
        with contextlib.suppress(OSError, ValueError):
            self.drain_stderr()
        self._close_pipes()

    def _close_pipes(self) -> None:
        for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            if stream is not None:
                with contextlib.suppress(OSError, ValueError):
                    stream.close()
