from __future__ import annotations

import time
from pathlib import Path

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Page, sync_playwright

from .agents import create_agent
from .models import JsonDict, SessionResult
from .mutations import game_url_path
from .oracles import evaluate_oracles


CHROME_PATHS = (
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
)
CLICK_RETRIES = 3
CLICK_RETRY_DELAY_MS = 50


def find_browser_executable() -> str | None:
    for path in CHROME_PATHS:
        if path.exists():
            return str(path)
    return None


def capture_console_error(errors: list[str], message: object) -> None:
    msg_type = getattr(message, "type", "")
    text = getattr(message, "text", "")
    if msg_type != "error":
        return
    if "Failed to load resource" in text:
        return
    errors.append(text)


def run_session(
    base_url: str,
    game: str,
    mutant: str,
    agent_name: str,
    repetition: int,
    seed: int,
    max_actions: int,
    timeout_seconds: float,
) -> SessionResult:
    session_id = f"{game}:{mutant}:{agent_name}:r{repetition}:s{seed}"
    runtime_errors: list[str] = []
    states_seen: set[str] = set()
    transitions_seen: set[str] = set()
    interactions_seen: set[str] = set()
    js_coverage: set[str] = set()
    oracle_failures: list[str] = []
    invalid_actions = 0
    first_failure_action: int | None = None
    actions_executed = 0
    start = time.perf_counter()

    with sync_playwright() as p:
        executable_path = find_browser_executable()
        browser = p.chromium.launch(headless=True, executable_path=executable_path)
        page = browser.new_page(viewport={"width": 900, "height": 700})
        page.on("console", lambda msg: capture_console_error(runtime_errors, msg))
        page.on("pageerror", lambda exc: runtime_errors.append(str(exc)))
        page.goto(f"{base_url}{game_url_path(game, mutant)}?mutant={mutant}&seed={seed}", wait_until="domcontentloaded")
        agent = create_agent(agent_name, seed=seed)
        previous_state: JsonDict | None = None
        last_action: JsonDict | None = None

        while actions_executed < max_actions and time.perf_counter() - start < timeout_seconds:
            state = get_state(page)
            _record_state(state, states_seen, transitions_seen, interactions_seen, js_coverage)
            failures = evaluate_oracles(state, previous_state, runtime_errors, last_action)
            if failures:
                oracle_failures.extend(failures)
                if first_failure_action is None:
                    first_failure_action = actions_executed
            decision = agent.decide(state)
            previous_state = state
            last_action = decision.action
            before_errors = len(runtime_errors)
            try:
                execute_action(page, decision.action)
            except (PlaywrightError, RuntimeError) as exc:
                invalid_actions += 1
                print(f"Action failed in {session_id}: {short_error(exc)}")
                break
            actions_executed += 1
            try:
                state_after = get_state(page)
            except PlaywrightError as exc:
                invalid_actions += 1
                print(f"State read failed in {session_id}: {short_error(exc)}")
                if runtime_errors:
                    oracle_failures.append("runtime_error")
                    if first_failure_action is None:
                        first_failure_action = actions_executed
                break
            if not state_after.get("lastActionValid", True):
                invalid_actions += 1
            _record_state(state_after, states_seen, transitions_seen, interactions_seen, js_coverage)
            failures = evaluate_oracles(state_after, previous_state, runtime_errors[before_errors:], last_action)
            if failures:
                oracle_failures.extend(failures)
                if first_failure_action is None:
                    first_failure_action = actions_executed
            if state_after.get("status") in {"won", "lost"}:
                try:
                    execute_action(page, {"action": "click", "target": "restart"})
                except (PlaywrightError, RuntimeError) as exc:
                    invalid_actions += 1
                    print(f"Restart failed in {session_id}: {short_error(exc)}")
                    break
        browser.close()

    elapsed = time.perf_counter() - start
    return SessionResult(
        session_id=session_id,
        game=game,
        mutant=mutant,
        agent=agent_name,
        repetition=repetition,
        seed=seed,
        actions_executed=actions_executed,
        invalid_actions=invalid_actions,
        detected=bool(oracle_failures) if mutant != "none" else False,
        first_failure_action=first_failure_action,
        oracle_failures=oracle_failures,
        state_coverage=len(states_seen),
        transition_coverage=len(transitions_seen),
        interaction_coverage=len(interactions_seen),
        js_coverage=len(js_coverage),
        runtime_errors=len(runtime_errors),
        elapsed_seconds=elapsed,
    )


def get_state(page: Page) -> JsonDict:
    return page.evaluate("window.__gameTestApi.getState()")


def execute_action(page: Page, action: JsonDict) -> None:
    kind = action.get("action")
    if kind == "press_key":
        page.keyboard.press(action["parameter"])
    elif kind == "click" and action.get("target") == "restart":
        dom_click(page, "#restart")
    elif kind == "swap":
        click_cell(page, action["from"]["row"], action["from"]["col"])
        click_cell(page, action["to"]["row"], action["to"]["col"])
    elif kind == "noop":
        page.wait_for_timeout(5)
    else:
        page.wait_for_timeout(5)


def click_cell(page: Page, row: int, col: int) -> None:
    dom_click(page, f'[data-row="{row}"][data-col="{col}"]')


def dom_click(page: Page, selector: str) -> None:
    last_error: Exception | None = None
    for attempt in range(1, CLICK_RETRIES + 1):
        try:
            clicked = page.evaluate(
                """selector => {
                    const element = document.querySelector(selector);
                    if (!element) return false;
                    element.click();
                    return true;
                }""",
                selector,
            )
            if clicked:
                return
            last_error = RuntimeError(f"DOM click target not found: {selector}")
        except PlaywrightError as exc:
            last_error = exc
        if attempt < CLICK_RETRIES:
            page.wait_for_timeout(CLICK_RETRY_DELAY_MS)
    detail = short_error(last_error) if last_error else "unknown click failure"
    raise RuntimeError(f"DOM click failed after {CLICK_RETRIES} attempts for {selector}: {detail}")


def short_error(exc: Exception) -> str:
    return str(exc).splitlines()[0]


def _record_state(
    state: JsonDict,
    states_seen: set[str],
    transitions_seen: set[str],
    interactions_seen: set[str],
    js_coverage: set[str],
) -> None:
    states_seen.add(_abstract_state(state))
    if state.get("lastEvent"):
        transitions_seen.add(str(state["lastEvent"]))
    for obj in state.get("objects", []):
        if obj.get("clickable") or obj.get("type") in {"key", "door", "goal", "tile", "gem"}:
            interactions_seen.add(str(obj.get("id")))
    js_coverage.update(str(item) for item in state.get("coverage", []))


def _abstract_state(state: JsonDict) -> str:
    game = state.get("game")
    if game == "maze":
        player = state.get("player", {})
        return f"{game}:{player.get('row')},{player.get('col')}:key={state.get('hasKey')}:door={state.get('door', {}).get('open')}:status={state.get('status')}"
    if game == "tile2048":
        grid = state.get("grid", [])
        filled = sum(1 for row in grid for value in row if value)
        max_tile = max([value for row in grid for value in row] or [0])
        return f"{game}:filled={filled}:max={max_tile}:score={state.get('score')}:status={state.get('status')}"
    if game == "match3":
        return f"{game}:score={state.get('score')}:event={state.get('lastEvent')}:status={state.get('status')}"
    return repr(state)
