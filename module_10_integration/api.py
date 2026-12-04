
"""HTTP API for the dashboard (module 10).

    uvicorn module_10_integration.api:app --port 8001 --reload

Endpoints
    GET  /health
    GET  /world
    GET  /state
    POST /chat
    POST /drive
    POST /event
    POST /reset
    POST /start-location
    POST /vehicle-config
    GET  /configs, /presets, /scenarios
    POST /scenarios/{id}/run
"""
from __future__ import annotations

from typing import Any

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from module_1_simulator.environment import CarEnvironment
from module_1_simulator.initial_states import PRESETS, make_state
from module_1_simulator import world

from .agent import CopilotAgent
from .config import ABLATIONS
from .metrics import run_trial
from .scenarios import SCENARIOS, by_id, step_label


app = FastAPI(
    title="Ambiguity-Aware In-Car Copilot",
    version="1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

_rl_cache: dict[str, Any] = {}


def _rl_agent():
    if "agent" not in _rl_cache:
        from module_8_rl.evaluate import train_agent
        _rl_cache["agent"] = train_agent()

    return _rl_cache["agent"]


# --------------------------------------------------
# AGENT CREATION
# --------------------------------------------------

def _make_agent(
    preset: str = "default",
    config: str = "full_fixed"
) -> CopilotAgent:

    if preset not in PRESETS:
        raise HTTPException(
            400,
            f"unknown preset {preset!r}; choose from {sorted(PRESETS)}"
        )

    if config not in ABLATIONS:
        raise HTTPException(
            400,
            f"unknown config {config!r}; choose from {sorted(ABLATIONS)}"
        )

    cfg = ABLATIONS[config]
    rl = _rl_agent() if cfg.policy == "rl" else None

    agent = CopilotAgent(
        CarEnvironment(make_state(preset)),
        cfg,
        rl_agent=rl
    )

    agent.preset = preset
    agent.config_name = config

    return agent


_session: dict[str, CopilotAgent] = {}


def _agent() -> CopilotAgent:
    if "agent" not in _session:
        _session["agent"] = _make_agent()

    return _session["agent"]


# --------------------------------------------------
# REQUEST MODELS
# --------------------------------------------------

class ChatIn(BaseModel):
    message: str


class DriveIn(BaseModel):
    minutes: float = 5.0


class EventIn(BaseModel):
    kind: str
    a: str | None = None
    b: str | None = None
    station: str | None = None
    factor: float | None = None


class ResetIn(BaseModel):
    preset: str = "default"
    config: str = "full_fixed"


class StartLocationIn(BaseModel):
    location: str


# NEW: Vehicle onboarding request
class VehicleConfigIn(BaseModel):
    model: str = Field(min_length=2, max_length=80)

    ac_temperature_c: float = Field(
        default=24.0,
        ge=16.0,
        le=30.0
    )

    fan_speed: int = Field(
        default=2,
        ge=1,
        le=5
    )

    ac_on: bool = True

    cabin_temperature_c: float = Field(
        default=31.0,
        ge=10.0,
        le=60.0
    )


# --------------------------------------------------
# STATE
# --------------------------------------------------

def _state(agent: CopilotAgent) -> dict[str, Any]:

    st = agent.state()

    st["preset"] = getattr(agent, "preset", "default")

    st["config_name"] = getattr(
        agent,
        "config_name",
        "full_fixed"
    )

    st["beliefs"] = agent.world.summary()
    st["difficulty"] = agent.driving_difficulty()

    # Include the user-provided vehicle profile
    st["vehicle_profile"] = getattr(
        agent,
        "vehicle_profile",
        None
    )

    return st


# --------------------------------------------------
# HEALTH
# --------------------------------------------------

@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


# --------------------------------------------------
# WORLD
# --------------------------------------------------

@app.get("/world")
def get_world() -> dict[str, Any]:

    roads = [
        {
            "a": a,
            "b": b,
            "road_type": rt,
            "speed_kmh": sp,
            "toll": toll
        }
        for a, b, rt, sp, toll in world._ROADS
    ]

    return {
        "locations": world.LOCATIONS,
        "roads": roads,
        "stations": world.CHARGING_STATIONS,
        "pois": world.POIS
    }


# --------------------------------------------------
# STATE
# --------------------------------------------------

@app.get("/state")
def get_state() -> dict[str, Any]:
    return _state(_agent())


# --------------------------------------------------
# VEHICLE CONFIGURATION
# --------------------------------------------------

@app.post("/vehicle-config")
def configure_vehicle(
    body: VehicleConfigIn
) -> dict[str, Any]:

    # Start with a fresh simulator using the default
    # configuration and the existing full_fixed policy.
    agent = _make_agent()

    # Access the actual simulator vehicle dictionary.
    vehicle = agent.env.vehicle

    # Save the user-provided vehicle information.
    vehicle["model"] = body.model.strip()

    # Initialize AC settings.
    vehicle["ac"]["temperature_c"] = body.ac_temperature_c
    vehicle["ac"]["fan"] = body.fan_speed
    vehicle["ac"]["on"] = body.ac_on

    # Initialize cabin temperature.
    vehicle["cabin_temperature_c"] = body.cabin_temperature_c

    # Store the vehicle profile on the agent.
    agent.vehicle_profile = body.model.strip()

    # Replace the current session with the configured agent.
    _session["agent"] = agent

    return {
        "message": "Vehicle configuration saved successfully.",
        "vehicle": {
            "model": vehicle["model"],
            "ac": vehicle["ac"],
            "cabin_temperature_c": vehicle["cabin_temperature_c"]
        },
        "state": _state(agent)
    }


# --------------------------------------------------
# CHAT
# --------------------------------------------------

@app.post("/chat")
def chat(body: ChatIn) -> dict[str, Any]:

    msg = body.message.strip()

    if not msg:
        raise HTTPException(400, "message is empty")

    agent = _agent()
    turn = agent.handle(msg)

    return {
        "turn": turn.to_dict(),
        "state": _state(agent)
    }


# --------------------------------------------------
# DRIVE
# --------------------------------------------------

@app.post("/drive")
def drive(body: DriveIn) -> dict[str, Any]:

    if not 0 < body.minutes <= 240:
        raise HTTPException(
            400,
            "minutes must be between 0 and 240"
        )

    agent = _agent()

    return {
        "turn": agent.drive(body.minutes).to_dict(),
        "state": _state(agent)
    }


# --------------------------------------------------
# EVENT
# --------------------------------------------------

@app.post("/event")
def event(body: EventIn) -> dict[str, Any]:

    agent = _agent()

    kw = {
        k: v
        for k, v in body.model_dump().items()
        if k != "kind" and v is not None
    }

    try:
        turn = agent.event(body.kind, **kw)

    except (KeyError, ValueError, TypeError) as e:
        raise HTTPException(
            400,
            f"bad event: {e}"
        ) from None

    return {
        "turn": turn.to_dict(),
        "state": _state(agent)
    }


# --------------------------------------------------
# RESET
# --------------------------------------------------

@app.post("/reset")
def reset(body: ResetIn) -> dict[str, Any]:

    _session["agent"] = _make_agent(
        body.preset,
        body.config
    )

    return _state(_session["agent"])


# --------------------------------------------------
# CHANGE START LOCATION
# --------------------------------------------------

@app.post("/start-location")
def set_start_location(
    body: StartLocationIn
) -> dict[str, Any]:

    agent = _agent()
    env = agent.env

    node = env.resolve_node(body.location)

    if node is None:
        raise HTTPException(
            400,
            f"unknown starting location {body.location!r}"
        )

    old_destination = env.navigation.get("destination")
    old_waypoints = list(
        env.navigation.get("waypoints") or []
    )
    old_active = env.navigation.get("active", False)

    old_location = env.vehicle["location"]
    env.vehicle["location"] = node

    if old_active and old_destination:
        try:
            new_route = env._t_calculate_route(
                destination=old_destination,
                origin=node,
                waypoints=[
                    env.resolve_node(w) or w
                    for w in old_waypoints
                ]
            )

            env.navigation.update({
                "active": True,
                "destination": old_destination,
                "waypoints": old_waypoints,
                "route": new_route
            })

        except Exception as e:
            env.vehicle["location"] = old_location

            raise HTTPException(
                400,
                f"Could not recalculate route: {e}"
            ) from None

    return {
        "message": (
            f"Starting location updated to "
            f"{env.location_name(node)}."
        ),
        "location": node,
        "destination": old_destination,
        "state": _state(agent)
    }


# --------------------------------------------------
# CONFIGS
# --------------------------------------------------

@app.get("/configs")
def configs() -> dict[str, Any]:
    return {
        k: v.__dict__
        for k, v in ABLATIONS.items()
    }


# --------------------------------------------------
# PRESETS
# --------------------------------------------------

@app.get("/presets")
def presets() -> list[str]:
    return sorted(PRESETS)


# --------------------------------------------------
# SCENARIOS
# --------------------------------------------------

@app.get("/scenarios")
def scenarios() -> list[dict[str, Any]]:

    return [
        {
            "id": s.id,
            "category": s.category,
            "description": s.description,
            "utterances": [
                step_label(u)
                for u in s.utterances
            ],
            "preset": s.preset
        }
        for s in SCENARIOS
    ]


# --------------------------------------------------
# RUN SCENARIO
# --------------------------------------------------

@app.post("/scenarios/{sid}/run")
def run_scenario(
    sid: str,
    config: str = "full_fixed",
    seed: int = 0
) -> dict[str, Any]:

    try:
        sc = by_id(sid)

    except KeyError:
        raise HTTPException(
            404,
            f"unknown scenario {sid!r}"
        ) from None

    if config not in ABLATIONS:
        raise HTTPException(
            400,
            f"unknown config {config!r}"
        )

    cfg = ABLATIONS[config]

    r = run_trial(
        sc,
        cfg,
        seed=seed,
        perturb=seed > 0,
        rl_agent=(
            _rl_agent()
            if cfg.policy == "rl"
            else None
        )
    )

    return {
        "scenario": sid,
        "config": config,
        "success": r.success,
        "questions": r.questions,
        "safety_violation": r.safety_violation,
        "transcript": [
            {
                "user": u,
                "copilot": c
            }
            for u, c in r.transcript
        ]
    }
