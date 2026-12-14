"""Resolve only verified, current-window demo observations."""
from api.demo.scenarios import DEMO_WINDOW_START, SCENARIOS
from api.models.request import AnalyseRequest


def build_diagnostic_context(request: AnalyseRequest) -> dict | None:
    key = request.diagnostic_scenario_id
    fixture = SCENARIOS.get(key) if key else None
    if (fixture is None or request.p_tpt_samples != fixture.p_tpt_samples
            or len(request.p_tpt_samples) != 600):
        return None

    import pandas as pd

    start = pd.Timestamp(DEMO_WINDOW_START)
    frame = pd.DataFrame(
        {"P-TPT": request.p_tpt_samples},
        index=pd.date_range(start, periods=600, freq="s"),
    )
    if request.well_id:
        frame["well_id"] = request.well_id
    return {"frame": frame, "window_start": start, "input_id": f"demo:{key}"}
