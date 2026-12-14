"""HTTP client and headless game launcher for KrumitBridge."""

from __future__ import annotations

import os
import signal
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import requests

DEFAULT_BASE_URL = "http://127.0.0.1:17420"
DEFAULT_GAME_DIR = Path(
    os.environ.get(
        "KRUMIT_GAME_DIR",
        str(Path.home() / "Library" / "Application Support" / "Steam" / "steamapps" / "common" / "Meteorfall Krumit's Tale"),
    )
)
TRANSIENT_PHASES: frozenset[str] = frozenset(
    {
        "IntroAnimation",
        "TutorialPrompt",
        "NotesPopup",
        "BossIntro",
        "PrestigeUnlocked",
        "VictoryCutsceneDialog",
    }
)
_TRANSIENT_DISMISS_TYPES = ("dismiss_modal", "confirm_dialog")


class KrumitBridgeError(RuntimeError):
    """Raised when an HTTP or protocol error occurs communicating with KrumitBridge."""


class KrumitClient:
    """Synchronous HTTP client for the KrumitBridge BepInEx plugin."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 10.0,
    ) -> None:
        """Initialize the client with bridge base URL and default request timeout."""
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.session = requests.Session()

    def close(self) -> None:
        """Close the underlying HTTP session."""
        self.session.close()

    def __enter__(self) -> KrumitClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _request(
        self,
        method: str,
        path: str,
        json_body: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
        allow_client_error: bool = False,
    ) -> dict[str, Any]:
        """Send an HTTP request to KrumitBridge and decode the JSON object response."""
        url = f"{self.base_url}{path}"
        req_timeout = self.timeout if timeout is None else float(timeout)
        try:
            resp = self.session.request(
                method=method,
                url=url,
                json=json_body,
                timeout=req_timeout,
            )
        except requests.RequestException as exc:
            raise KrumitBridgeError(f"{method} {path} failed: {exc}") from exc

        if resp.status_code >= 500 or (not allow_client_error and resp.status_code >= 400):
            raise KrumitBridgeError(
                f"{method} {path} returned HTTP {resp.status_code}: {resp.text[:300]}"
            )

        try:
            payload = resp.json()
        except ValueError as exc:
            raise KrumitBridgeError(
                f"{method} {path} returned invalid JSON (HTTP {resp.status_code}): {resp.text[:300]}"
            ) from exc

        if not isinstance(payload, dict):
            raise KrumitBridgeError(
                f"{method} {path} returned non-object JSON: {type(payload).__name__}"
            )
        return payload

    def health(self) -> dict[str, Any]:
        """Return bridge health and Unity frame/scene status."""
        return self._request("GET", "/health")

    def wait_for_server(
        self,
        timeout: float = 30.0,
        poll_interval: float = 0.25,
    ) -> dict[str, Any]:
        """Poll GET /health until the bridge is ok and GameScene/ready before returning."""
        deadline = time.monotonic() + float(timeout)
        last_error: str | None = None

        while time.monotonic() < deadline:
            try:
                data = self.health()
                if data.get("ok"):
                    scene = data.get("scene")
                    if "ready" in data:
                        is_ready = data.get("ready") is True or scene == "GameScene"
                    else:
                        is_ready = bool(scene) and scene != "LoadScene"
                    if is_ready:
                        return data
                    last_error = (
                        f"bridge not ready yet (scene={scene!r}, ready={data.get('ready')!r})"
                    )
                else:
                    last_error = f"health returned ok={data.get('ok')!r}"
            except KrumitBridgeError as exc:
                last_error = str(exc)
            time.sleep(poll_interval)

        raise TimeoutError(
            f"KrumitBridge at {self.base_url} did not become ready within {timeout:.1f}s"
            + (f" (last error: {last_error})" if last_error else "")
        )

    def set_speed(
        self,
        time_scale: float = 8.0,
        animation_speed: float = 10.0,
        skip_tutorials: bool = True,
    ) -> dict[str, Any]:
        """Configure Unity Time.timeScale, animation speed, and tutorial skipping."""
        body = {
            "timeScale": float(time_scale),
            "animationSpeed": float(animation_speed),
            "skipTutorials": bool(skip_tutorials),
        }
        return self._request("POST", "/speed", json_body=body)

    def new_run(
        self,
        hero: str = "warrior",
        seed: int | None = None,
        skip_map: bool = True,
        prestige: int | None = None,
        hero_level: int | None = None,
    ) -> dict[str, Any]:
        """Start a new run for the specified hero and optional deterministic seed."""
        body: dict[str, Any] = {
            "hero": hero,
            "skipMap": bool(skip_map),
        }
        if seed is not None:
            body["seed"] = int(seed)
        if prestige is not None:
            body["prestige"] = int(prestige)
        if hero_level is not None:
            body["heroLevel"] = int(hero_level)
        return self._request("POST", "/new_run", json_body=body)

    def get_state(self) -> dict[str, Any]:
        """Fetch the current serialized game state and legalActions."""
        return self._request("GET", "/state")

    def act(self, action_dict: dict[str, Any]) -> dict[str, Any]:
        """Dispatch a single legal or test action to POST /act."""
        return self._request(
            "POST",
            "/act",
            json_body=action_dict,
            allow_client_error=True,
        )

    def dump_catalog(self, timeout: float | None = None) -> dict[str, Any]:
        """Fetch the full static game catalog from GET /dump_catalog."""
        eff_timeout = max(self.timeout, 30.0) if timeout is None else float(timeout)
        return self._request("GET", "/dump_catalog", timeout=eff_timeout)

    def test_scenario(self, scenario: dict[str, Any]) -> dict[str, Any]:
        """Set up a deterministic test scenario via POST /test_scenario."""
        return self._request(
            "POST",
            "/test_scenario",
            json_body=scenario,
            allow_client_error=True,
        )

    def _pick_transient_dismiss_action(
        self, legal_actions: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        """Choose a modal-dismissal action if one is currently legal."""
        for action_type in _TRANSIENT_DISMISS_TYPES:
            for action in legal_actions:
                if isinstance(action, dict) and action.get("type") == action_type:
                    return action
        return None

    def wait_until_ready(
        self,
        timeout: float = 15.0,
        poll_interval: float = 0.05,
        auto_dismiss: bool = True,
        initial_phase: str | None = None,
    ) -> dict[str, Any]:
        """Poll GET /state until not busy and legalActions is non-empty (or phase changes).

        When auto_dismiss is True, transient modal/cutscene phases
        (IntroAnimation, TutorialPrompt, NotesPopup, BossIntro, PrestigeUnlocked,
        VictoryCutsceneDialog) are automatically dismissed when a dismiss action is legal.
        """
        deadline = time.monotonic() + float(timeout)
        last_state: dict[str, Any] | None = None
        last_dismiss_at = 0.0
        last_dismiss_phase: str | None = None

        while time.monotonic() < deadline:
            state = self.get_state()
            last_state = state

            if not state.get("ok"):
                time.sleep(poll_interval)
                continue

            is_busy = bool(state.get("isBusy", False))
            phase = state.get("phase")
            legal_actions = state.get("legalActions") or []

            if is_busy:
                time.sleep(poll_interval)
                continue

            if auto_dismiss and phase in TRANSIENT_PHASES:
                dismiss_action = self._pick_transient_dismiss_action(legal_actions)
                now = time.monotonic()
                if dismiss_action is not None and (
                    phase != last_dismiss_phase or (now - last_dismiss_at) >= 0.15
                ):
                    self.act(dismiss_action)
                    last_dismiss_at = now
                    last_dismiss_phase = phase
                time.sleep(poll_interval)
                continue

            if len(legal_actions) > 0:
                return state

            if initial_phase is not None and phase != initial_phase:
                return state

            time.sleep(poll_interval)

        phase_info = last_state.get("phase") if last_state else None
        busy_info = last_state.get("isBusy") if last_state else None
        actions_len = len(last_state.get("legalActions") or []) if last_state else 0
        raise TimeoutError(
            f"Timed out after {timeout:.1f}s waiting for ready state "
            f"(phase={phase_info!r}, isBusy={busy_info!r}, legalActions={actions_len})"
        )


@contextmanager
def launch_headless_game(
    log_path: str | os.PathLike[str] = "logs/krumit_headless.log",
    game_dir: str | os.PathLike[str] = DEFAULT_GAME_DIR,
    mute: bool = True,
) -> Iterator[subprocess.Popen[bytes]]:
    """Launch Krumit's Tale headless with BepInEx and clean up its process group on exit."""
    abs_log_path = Path(log_path).resolve()
    abs_log_path.parent.mkdir(parents=True, exist_ok=True)
    launcher_log_path = abs_log_path.with_name(f"{abs_log_path.name}.launcher.log")

    env = os.environ.copy()
    env["SteamAppId"] = "1073320"
    if mute:
        env["KRUMIT_MUTE"] = "1"

    cmd = [
        "./run_bepinex.sh",
        "-batchmode",
        "-nographics",
        "-logFile",
        str(abs_log_path),
    ]

    launcher_fp = open(launcher_log_path, "wb")
    proc: subprocess.Popen[bytes] | None = None
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=os.fspath(game_dir),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=launcher_fp,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        yield proc
    finally:
        if proc is not None and proc.poll() is None:
            try:
                pgid = os.getpgid(proc.pid)
                os.killpg(pgid, signal.SIGTERM)
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                try:
                    pgid = os.getpgid(proc.pid)
                    os.killpg(pgid, signal.SIGKILL)
                    proc.wait(timeout=5.0)
                except (ProcessLookupError, OSError, subprocess.TimeoutExpired):
                    pass
            except (ProcessLookupError, OSError):
                pass
        launcher_fp.close()
