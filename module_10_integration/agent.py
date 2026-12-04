"""The orchestrator (module 10).

utterance -> NLU (2) -> beliefs over intent and world (3) -> EVPI / RL decision (4 / 8)
          -> plan with search + CSP + STRIPS planner (5, 6, 7)
          -> safety gate (9) -> execute + verify (1, 7, 9) -> response

While driving, the trip monitor watches the route against world beliefs and
replans when a road closes, a charging stop goes offline, or battery drain
is higher than expected.

The agent is multi-turn: it can wait for clarification or confirmation.
Every reply is built from verified tool results only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from contracts import (
    BeliefState,
    Candidate,
    ClarificationHistory,
    DecisionKind,
    Verdict,
)
from module_1_simulator.environment import CarEnvironment, hhmm
from module_1_simulator.environment import minutes as to_minutes
from module_2_nlu import RuleBasedParser
from module_2_nlu.llm_parser import LLMParser, make_parser
from module_2_nlu.rule_parser import classify_confirmation
from module_3_uncertainty import (
    BeliefBuilder,
    BeliefBundle,
    ContextResolver,
    PreferenceModel,
    WorldBelief,
    goal_of,
)
from module_4_evpi import (
    EVPIClarifier,
    match_answer,
    score_all,
    make_question,
    answer_options,
)
from module_4_evpi.clarifier import ClarifierConfig
from module_7_planning import Executor, ExecutionReport, TripMonitor
from module_9_safety import SafetyContext, SafetyPolicy, check_request
from module_9_safety.policy_engine import SafetyConfig

from .config import AgentConfig


INFO_GOALS = {
    "info_calendar",
    "info_vehicle",
    "info_eta",
    "info_traffic",
    "chat",
}

CHARGING_GOALS = {
    "find_charging",
    "navigate_with_charging",
}

MAP_GOALS = {
    "find_poi",
    "find_charging",
    "navigate",
    "navigate_with_charging",
}

EMERGENCY_RESERVE_PCT = 1.0


@dataclass
class Turn:
    user: str
    reply: str
    kind: str = "answer"
    decision: dict[str, Any] = field(default_factory=dict)
    candidates: list[dict[str, Any]] = field(default_factory=list)
    plan: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    verdict: dict[str, Any] | None = None

    # Structured map information for the frontend.
    map_context: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass
class _Pending:
    kind: str
    bundle: BeliefBundle | None = None
    belief: BeliefState | None = None
    history: ClarificationHistory | None = None
    decision: Any = None
    executor: Executor | None = None
    report: ExecutionReport | None = None
    task_meta: dict[str, Any] = field(default_factory=dict)


class CopilotAgent:

    def __init__(
        self,
        env: CarEnvironment | None = None,
        config: AgentConfig | None = None,
        parser: Any = None,
        rl_agent: Any = None,
    ):
        self.env = env or CarEnvironment()
        self.config = config or AgentConfig()
        self.parser = parser or self._make_parser()

        self.clarifier = EVPIClarifier(
            ClarifierConfig(budget=self.config.question_budget)
        )

        conf_nav = self.config.proactivity == "low"

        self.safety = SafetyPolicy(
            SafetyConfig(
                confirm_navigation_when_inferred=(
                    self.config.proactivity != "high"
                )
            )
        )

        self._confirm_all_nav = conf_nav
        self.rl_agent = rl_agent

        if self.config.policy == "rl" and self.rl_agent is None:
            from module_8_rl.evaluate import train_agent
            self.rl_agent = train_agent()

        self.world = WorldBelief(self.env)
        self.prefs = PreferenceModel()
        self.monitor = TripMonitor(self.env, self.world)

        self.responder = None

        if self.config.responder == "llm":
            from module_2_nlu.responder import GroundedResponder
            self.responder = GroundedResponder()

        self.pending: _Pending | None = None
        self.queue: list[BeliefBundle] = []
        self.history: list[Turn] = []
        self.dialog: list[dict[str, str]] = []

        self.stats = {
            "questions": 0,
            "context_lookups": 0,
            "blocked": 0,
            "deferred": 0,
            "fabricated": 0,
            "confirmations": 0,
            "replans": 0,
        }

    # ================================================================
    # Parser
    # ================================================================

    def _make_parser(self):
        parser_type = self.config.parser

        if parser_type == "rules":
            return RuleBasedParser()

        if parser_type == "llm":
            return LLMParser()

        return make_parser()

    # ================================================================
    # Public methods
    # ================================================================

    def reset(self, env: CarEnvironment | None = None) -> None:
        self.__init__(
            env or CarEnvironment(),
            self.config,
            self.parser,
            self.rl_agent,
        )


    def _offer_nearest_rest_stop(self, text: str) -> Turn:
        """Find a rest area and ask before adding it to the active route."""

        navigation = self.env.navigation

        if not navigation.get("active") or not navigation.get("destination"):
            return Turn(
                text,
                "If you're feeling sleepy, please stop somewhere safe and rest. "
                "Once navigation is active, I can look for a rest stop on your trip.",
                "answer",
            )

        result = self.env.call("search_poi", category="rest_area")
        stops = (result.data or []) if result.ok else []

        if not stops:
            return Turn(
                text,
                "I couldn't find a rest stop nearby. Please stop at the next "
                "safe place and take a break if you're feeling sleepy.",
                "failed",
                {"kind": "rest_stop_not_found"},
                tool_calls=[
                    {
                        "tool": "search_poi",
                        "params": {"category": "rest_area"},
                        "ok": bool(result.ok),
                        "error": result.error,
                    }
                ],
            )

        # search_poi returns results ordered by distance from the vehicle.
        nearest = stops[0]
        if not nearest or not nearest.get("node"):
            return Turn(
                text,
                "I found a rest-stop result, but it has no valid route location.",
                "failed",
                {"kind": "rest_stop_invalid"},
            )

        self.pending = _Pending(
            kind="rest_stop_confirm",
            task_meta={
                "rest_stop": nearest,
                "destination": navigation["destination"],
            },
        )

        stop_name = nearest.get("name") or "the nearest rest stop"
        return Turn(
            text,
            f"You sound tired. The nearest rest stop is {stop_name}. "
            "Would you like me to add it to your current route?",
            "confirm",
            {
                "kind": "rest_stop",
                "selected_stop": stop_name,
            },
            tool_calls=[
                {
                    "tool": "search_poi",
                    "params": {"category": "rest_area"},
                    "ok": True,
                    "error": None,
                }
            ],
        )

    def _confirm_rest_stop(self, text: str) -> Turn:
        """Add the pending rest stop only after an explicit yes."""

        pending = self.pending
        if pending is None or pending.kind != "rest_stop_confirm":
            return Turn(
                text,
                "There is no rest-stop suggestion waiting for confirmation.",
                "answer",
            )

        stop = pending.task_meta["rest_stop"]
        stop_name = stop.get("name") or "The rest stop"
        answer = classify_confirmation(text)

        if answer is None:
            return Turn(
                text,
                f"Would you like me to add {stop_name} to your current route? "
                "Please say yes or no.",
                "confirm",
                {
                    "kind": "rest_stop",
                    "selected_stop": stop_name,
                },
            )

        self.pending = None

        if not answer:
            return Turn(
                text,
                "Okay. I'll keep your current route unchanged.",
                "done",
                {"kind": "rest_stop_declined"},
            )

        # Do not apply a stale suggestion if navigation changed while waiting.
        navigation = self.env.navigation
        expected_destination = pending.task_meta.get("destination")
        if (
            not navigation.get("active")
            or navigation.get("destination") != expected_destination
        ):
            return Turn(
                text,
                "Your navigation destination changed while I was waiting. "
                "I haven't changed the route; tell me if you'd like me to "
                "find a rest stop for the updated trip.",
                "failed",
                {"kind": "rest_stop_stale"},
            )

        result = self.env.call("add_waypoint", waypoint=stop["node"])
        if not result.ok:
            return Turn(
                text,
                f"I couldn't add {stop_name} to your route: {result.error}",
                "failed",
                {"kind": "rest_stop_add_failed"},
                tool_calls=[
                    {
                        "tool": "add_waypoint",
                        "params": {"waypoint": stop["node"]},
                        "ok": False,
                        "error": result.error,
                    }
                ],
            )

        navigation = self.env.navigation
        route = navigation.get("route") or {}
        destination_name = self.env.location_name(
            navigation.get("destination")
        )

        self.stats["confirmations"] += 1

        return Turn(
            text,
            (
                f"{stop_name} has been added as a rest stop. "
                f"Your destination remains {destination_name}. "
                f"The updated route is {route.get('distance_km', 0):.1f} km, "
                f"approximately {route.get('time_min', 0):.0f} minutes."
            ),
            "done",
            {
                "kind": "rest_stop_added",
                "destination": navigation.get("destination"),
                "waypoint": stop["node"],
            },
            tool_calls=[
                {
                    "tool": "add_waypoint",
                    "params": {"waypoint": stop["node"]},
                    "ok": True,
                    "error": None,
                }
            ],
        )

    def drive(self, minutes: float) -> Turn:
        

        result = self.env.drive(minutes)

        if result.get("expected_kwh"):
            self.world.observe_drive(
                result["expected_kwh"],
                result["actual_kwh"],
            )

        note = (
            f"Drove {result['moved_km']:.1f} km. "
            if result["moved_km"]
            else ""
        )

        note += (
            f"Battery {self.env.vehicle['battery_pct']:.0f}%."
        )

        for event in result.get("events", []):
            if isinstance(event, str) and not event.startswith("road "):
                note += f" {event[0].upper() + event[1:]}."

        return self._record(
            f"[drive {minutes:g} min]",
            self.check_trip(note),
        )

    def event(self, kind: str, **kw: Any) -> Turn:
        """Handle external simulation events."""

        env = self.env

        self._check_event(kind, kw)

        if kind == "road_closed":
            env.close_road(kw["a"], kw["b"])

            self.world.observe_closed(
                kw["a"],
                kw["b"],
            )

            note = ""

            if not env.route_blocked():
                note = (
                    f"Road {env.location_name(kw['a'])} - "
                    f"{env.location_name(kw['b'])} closed; "
                    "it is not on your route."
                )

        elif kind == "station_offline":
            env.set_station_availability(
                kw["station"],
                False,
            )

            self.world.observe_station(
                kw["station"],
                False,
            )

            note = ""

            on_trip = (
                kw["station"] in env.navigation.get("waypoints", [])
                or kw["station"] == self.monitor.target_station
            )

            if not on_trip:
                station = env.station(kw["station"])
                note = (
                    f"{station['name']} went offline; "
                    "it is not on your trip."
                )

        elif kind == "drain":
            env.set_actual_consumption(
                float(kw["factor"])
            )
            note = "Battery drain changed."

        elif kind == "traffic":
            env.set_road_delay(
                kw["a"],
                kw["b"],
                float(kw["factor"]),
            )
            note = "Traffic changed."

        else:
            raise ValueError(f"unknown event {kind}")

        return self._record(
            f"[event {kind}]",
            self.check_trip(note),
        )

    _EVENT_ARGS = {
        "road_closed": ("a", "b"),
        "station_offline": ("station",),
        "drain": ("factor",),
        "traffic": ("a", "b", "factor"),
    }

    def _check_event(
        self,
        kind: str,
        kw: dict[str, Any],
    ) -> None:
        if kind not in self._EVENT_ARGS:
            raise ValueError(
                f"unknown event '{kind}' "
                f"(use one of: {', '.join(self._EVENT_ARGS)})"
            )

        missing = [
            key
            for key in self._EVENT_ARGS[kind]
            if kw.get(key) is None
        ]

        if missing:
            raise ValueError(
                f"event '{kind}' needs: {', '.join(missing)}"
            )

        if (
            "station" in kw
            and self.env.station(kw["station"]) is None
        ):
            raise ValueError(
                f"unknown station '{kw['station']}'"
            )

        if "a" in kw:
            if not any(
                road["to"] == kw["b"]
                for road in self.env.neighbours(kw["a"])
            ):
                raise ValueError(
                    f"no open road between '{kw['a']}' "
                    f"and '{kw['b']}'"
                )

        if "factor" in kw:
            if not 0.1 <= float(kw["factor"]) <= 10:
                raise ValueError(
                    "factor must be between 0.1 and 10"
                )

    def _record(self, user: str, turn: Turn) -> Turn:
        turn.user = user

        self.history.append(turn)

        self.dialog.append({
            "role": "assistant",
            "content": turn.reply,
        })

        return turn

    # ================================================================
    # Trip monitoring
    # ================================================================

    def check_trip(self, note: str = "") -> Turn:
        """Check the active trip and replan if required."""

        if (
            not self.config.use_planning
            or self.pending is not None
        ):
            return Turn(
                "",
                note.strip(),
                "answer",
            )

        issues = self.monitor.check()

        if not issues:
            return Turn(
                "",
                note.strip(),
                "answer",
            )

        issue = issues[0]
        self.stats["replans"] += 1

        if issue.goal is None:
            result = self.monitor.reroute()

            if result["ok"]:
                route = result["route"]

                reply = (
                    f"{note} "
                    f"{issue.detail[0].upper() + issue.detail[1:]}, "
                    f"so I rerouted: "
                    f"{route['distance_km']:.1f} km, "
                    f"about {route['time_min']:.0f} min."
                )

                return Turn(
                    "",
                    reply.strip(),
                    "done",
                    {
                        "kind": "replan",
                        "issue": issue.kind,
                    },
                )

            return Turn(
                "",
                (
                    f"{note} {issue.detail}, "
                    f"and there is no other route: "
                    f"{result['error']}."
                ).strip(),
                "failed",
                {
                    "kind": "replan",
                    "issue": issue.kind,
                },
            )

        gate = (
            self.safety.gate(
                SafetyContext(explicit=False)
            )
            if self.config.use_safety
            else None
        )

        executor = Executor(
            self.env,
            gate=gate,
        )

        context = self._world_context()

        report = self.monitor.handle(
            issue,
            executor,
            context,
        )

        meta = {
            "goal": issue.goal,
            "params": issue.params,
            "decision": {
                "kind": "replan",
                "issue": issue.kind,
            },
        }

        turn = self._after_execution(
            "",
            issue.goal,
            report,
            executor,
            meta,
        )

        turn.reply = (
            f"{note} "
            f"{issue.detail[0].upper() + issue.detail[1:]}, "
            f"so I re-planned. {turn.reply}"
        ).strip()

        return turn

    def _world_context(self) -> dict[str, Any]:
        if not self.config.use_uncertainty:
            return {}

        context = {
            "consumption_factor": self.world.cautious_consumption(),
            "station_availability": self.world.availability(),
        }

        route_time = self.world.summary().get(
            "route_time_min"
        )

        if route_time:
            context["travel_time"] = route_time

        return context

    # ================================================================
    # Dispatch
    # ================================================================

   
    def handle(self, utterance: str) -> Turn:
        """Public entry point used by the FastAPI /chat endpoint."""
        self.dialog.append({
            "role": "user",
            "content": utterance,
        })

        turn = self._handle(utterance)

        if (
            self.responder is not None
            and turn.kind not in ("question", "confirm")
        ):
            turn.reply = self.responder.rephrase(
                turn.reply,
                turn.tool_calls,
            )

        self.history.append(turn)
        self.dialog.append({
            "role": "assistant",
            "content": turn.reply,
        })

        return turn

    def _handle(self, text: str) -> Turn:
        pending = self.pending

        # A comfort statement is an indirect climate request. Never change
        # the AC until the driver explicitly confirms the proposed setting.
        if pending is not None and pending.kind == "comfort_ac":
            answer = classify_confirmation(text)
            if answer is True:
                target = float(pending.task_meta["target_temperature_c"])
                self.pending = None
                result = self.env.call("control_ac", on=True, temperature_c=target)
                if result.ok:
                    confirmation_reply = (
                        f"Done. I've reduced the AC temperature to {target:g}°C."
                        if pending.task_meta.get("ac_was_on")
                        else f"Done. I've turned on the AC and set it to {target:g}°C."
                    )
                    return Turn(
                        text,
                        confirmation_reply,
                        "done",
                        {"kind": "confirmed_comfort_adjustment"},
                        tool_calls=[{"tool": "control_ac", "params": {"on": True, "temperature_c": target}, "ok": True}],
                    )
                return Turn(text, f"I couldn't adjust the AC: {result.error}", "failed")
            if answer is False:
                self.pending = None
                return Turn(text, "Okay, I won't change the AC settings.", "done")
            return Turn(text, "Please answer yes or no. Should I reduce the AC temperature?", "confirm")

        # Interpret indirect heat discomfort before passing text to the NLU.
        # Exclude negated statements such as 'I'm not feeling hot'.
        if pending is None and re.search(
            r"\b(i feel hotter|i am feeling hotter|i'm feeling hotter|i feel hot|"
            r"i am feeling hot|i'm feeling hot|i feel warm|i am feeling warm|"
            r"i'm feeling warm|it is hot in here|it's hot in here|getting hot in here)\b",
            text.lower().replace("’", "'"),
        ) and not re.search(r"\b(not|never|don't|do not)\b", text.lower()):
            current = float(self.env.vehicle["ac"]["temperature_c"])
            target = max(16.0, current - 2.0)
            self.pending = _Pending(
                kind="comfort_ac",
                task_meta={
                    "current_temperature_c": current,
                    "target_temperature_c": target,
                    "ac_was_on": bool(self.env.vehicle["ac"]["on"]),
                },
            )
            question = (
                f"You're feeling hot. Should I reduce the AC temperature from {current:g}°C to {target:g}°C?"
                if self.env.vehicle["ac"]["on"]
                else f"You're feeling hot. Should I turn on the AC and set it to {target:g}°C?"
            )
            return Turn(
                text,
                question,
                "confirm",
                {"kind": "proposed_comfort_adjustment"},
            )

        # Handle rest-stop confirmation before generic confirmation.
        if pending is not None and pending.kind == "rest_stop_confirm":
            return self._confirm_rest_stop(text)

        # Existing generic confirmation flow.
        if pending is not None and pending.kind == "confirm":
            yes = classify_confirmation(text)

            if yes is not None:
                self.pending = None

                report = pending.executor.resume(
                    pending.report,
                    confirmed=yes,
                )

                if yes:
                    self.stats["confirmations"] += 1

                turn = self._after_execution(
                    text,
                    pending.report.goal,
                    report,
                    pending.executor,
                    pending.task_meta,
                )

                return self._continue_queue(text, turn)

            self.pending = None

        # Existing clarification flow.
        if pending is not None and pending.kind == "clarify":
            turn = self._answer_clarification(text, pending)

            if turn is not None:
                return self._continue_queue(text, turn)

            self.pending = None

        # All new utterances go through the configured NLU parser.
        return self._new_request(text)
    def _new_request(self, text: str) -> Turn:
        result = self.parser.parse(
            text,
            self.dialog[-6:],
            {
                "battery_pct": self.env.vehicle["battery_pct"],
                "speed_kmh": self.env.vehicle["speed_kmh"],
            },
        )

        builder = BeliefBuilder(
            ContextResolver(self.env),
            use_context_weights=self.config.use_uncertainty,
            preferences=(
                self.prefs
                if self.config.use_uncertainty
                else None
            ),
        )

        bundles = [
            builder.build(
                task,
                index,
                result.confidence,
                result.parser,
                result.notes,
            )
            for index, task in enumerate(result.tasks)
        ]

        if (
            not bundles
            or (
                all(bundle.belief is None for bundle in bundles)
                and classify_confirmation(text) is not None
            )
        ):
            if classify_confirmation(text) is not None:
                return Turn(
                    text,
                    "There's nothing waiting for an answer right now.",
                    "answer",
                )

            return Turn(
                text,
                "Sorry, I didn't catch that. Could you rephrase?",
                "failed",
            )

        self.queue = bundles[1:]

        return self._continue_queue(
            text,
            self._process(text, bundles[0]),
        )

    def _continue_queue(
        self,
        text: str,
        turn: Turn,
    ) -> Turn:
        """Process remaining tasks until one needs user input."""

        while self.pending is None and self.queue:
            next_turn = self._process(
                text,
                self.queue.pop(0),
            )

            turn = Turn(
                text,
                (turn.reply + " " + next_turn.reply).strip(),
                next_turn.kind,
                next_turn.decision,
                next_turn.candidates,
                turn.plan + next_turn.plan,
                turn.tool_calls + next_turn.tool_calls,
                next_turn.verdict,
                next_turn.map_context or turn.map_context,
            )

        return turn

    # ================================================================
    # One task
    # ================================================================

    def _process(
        self,
        text: str,
        bundle: BeliefBundle,
    ) -> Turn:
        candidates = self._cand_view(bundle)

        if bundle.belief is None:
            return Turn(
                text,
                (
                    "Sorry, I'm not sure what you'd like me to do. "
                    "Could you say it differently?"
                ),
                "failed",
                candidates=candidates,
            )

        belief = bundle.belief

        if (
            not self.config.use_uncertainty
            or self.config.policy == "top"
        ):
            return self._execute(
                text,
                bundle,
                belief.top(),
                candidates,
            )

        history = self.clarifier.new_history()

        return self._decide(
            text,
            bundle,
            belief,
            history,
            candidates,
        )

    def _decide(
        self,
        text: str,
        bundle: BeliefBundle,
        belief: BeliefState,
        history: ClarificationHistory,
        candidates: list[dict[str, Any]],
    ) -> Turn:

        resolvable = set(bundle.resolvable_params)

        for _ in range(4):

            if self.config.policy == "rl":
                action = self._rl_action(
                    bundle,
                    belief,
                    history,
                    resolvable,
                )

                if action in (
                    "SUGGEST_ALTERNATIVE",
                    "DELAY",
                    "REFUSE",
                ):
                    return self._non_execute(
                        text,
                        bundle,
                        belief.top(),
                        action,
                        candidates,
                    )

                if action == "EXECUTE":
                    return self._execute(
                        text,
                        bundle,
                        belief.top(),
                        candidates,
                        {
                            "kind": "proceed",
                            "by": "rl",
                        },
                    )

                if action == "GATHER_CONTEXT" and resolvable:
                    parameter = max(resolvable)

                    belief, resolvable = self._gather(
                        bundle,
                        belief,
                        parameter,
                        resolvable,
                    )

                    continue

                decision = self._force_question(
                    belief,
                    history,
                    bundle,
                )

                if decision is None:
                    return self._execute(
                        text,
                        bundle,
                        belief.top(),
                        candidates,
                        {
                            "kind": "proceed",
                            "by": "rl",
                        },
                    )

            else:
                decision = self.clarifier.decide(
                    belief,
                    history,
                    resolvable,
                    labeler=bundle.option_label,
                    **(
                        {
                            "risk": "auto",
                            "question_cost": self._question_cost(),
                        }
                        if self.config.risk_aware
                        else {}
                    ),
                )

                if decision.kind == DecisionKind.PROCEED:
                    return self._execute(
                        text,
                        bundle,
                        belief.top(),
                        candidates,
                        {
                            "kind": "proceed",
                            "reason": decision.reason,
                            "by": "evpi",
                        },
                    )

                if decision.kind == DecisionKind.GATHER_CONTEXT:
                    belief, resolvable = self._gather(
                        bundle,
                        belief,
                        decision.parameter,
                        resolvable,
                    )

                    continue

            self.stats["questions"] += 1

            self.pending = _Pending(
                "clarify",
                bundle,
                belief,
                history,
                decision,
            )

            return Turn(
                text,
                decision.question,
                "question",
                {
                    "kind": "ask",
                    "parameter": decision.parameter,
                    "options": decision.options,
                    "reason": decision.reason,
                },
                self._cand_view(bundle, belief),
            )

        return self._execute(
            text,
            bundle,
            belief.top(),
            candidates,
        )

    def driving_difficulty(self) -> str:
        vehicle = self.env.vehicle
        driving = self.env.driving

        if (
            vehicle["speed_kmh"] > 80
            or driving.get("weather") in ("storm", "heavy_rain")
            or driving.get("traffic") == "heavy"
        ):
            return "high"

        return (
            "medium"
            if vehicle["speed_kmh"] > 30
            else "low"
        )

    def _question_cost(self) -> float:
        """Distraction cost of a clarification question."""

        return {
            "low": 0.0,
            "medium": 0.05,
            "high": 0.25,
        }[self.driving_difficulty()]

    def _gather(
        self,
        bundle: BeliefBundle,
        belief: BeliefState,
        parameter: str,
        resolvable: set[str],
    ):
        self.stats["context_lookups"] += 1

        resolver = ContextResolver(self.env)

        value = resolver.lookup(
            parameter,
            [candidate.params for candidate in belief.candidates],
            bundle.task_text,
        )

        resolvable = resolvable - {parameter}

        if value is not None:
            belief, _ = self.clarifier.apply_context(
                belief,
                parameter,
                value,
            )

            bundle.context_used.append(
                f"looked up {parameter} -> {value}"
            )

        return belief, resolvable

    def _force_question(
        self,
        belief: BeliefState,
        history: ClarificationHistory,
        bundle: BeliefBundle,
    ):
        if (
            history.remaining <= 0
            or len(belief.candidates) < 2
        ):
            return None

        scores = score_all(
            belief,
            history,
            self.clarifier.config.redundancy_lambda,
        )

        if not scores:
            return None

        best = max(scores, key=scores.get)

        options = [
            value
            for value, _ in answer_options(belief, best)
        ]

        from contracts import ClarificationDecision

        return ClarificationDecision(
            kind=DecisionKind.ASK,
            parameter=best,
            options=[str(option) for option in options],
            question=make_question(
                best,
                options,
                labeler=bundle.option_label,
            ),
            reason="RL policy chose to clarify",
        )

    def _answer_clarification(
        self,
        text: str,
        pending: _Pending,
    ) -> Turn | None:

        decision = pending.decision

        values = [
            (
                candidate.tool
                if decision.parameter == "tool"
                else candidate.params.get(decision.parameter)
            )
            for candidate in pending.belief.ranked()
        ]

        unique_values = []

        for value in values:
            if value not in unique_values:
                unique_values.append(value)

        if decision.options:
            order = {
                str(option): index
                for index, option in enumerate(decision.options)
            }

            unique_values.sort(
                key=lambda value: order.get(
                    str(value),
                    len(order),
                )
            )

        labels = [
            pending.bundle.option_label(
                decision.parameter,
                value,
            )
            for value in unique_values
        ]

        chosen = match_answer(
            text,
            unique_values,
            labels,
        )

        if chosen is None:
            if (
                classify_confirmation(text) is False
                or re.search(
                    r"\b(never ?mind|cancel|forget it)\b",
                    text.lower(),
                )
            ):
                self.pending = None
                self.queue = []

                return Turn(
                    text,
                    "Okay, I'll leave it.",
                    "done",
                )

            return None

        self.pending = None

        if decision.parameter == "tool":
            self.prefs.record(
                pending.bundle.task_text,
                chosen,
            )

        belief, history, _ = self.clarifier.apply_answer(
            pending.belief,
            pending.history,
            decision.parameter,
            chosen,
        )

        return self._decide(
            text,
            pending.bundle,
            belief,
            history,
            self._cand_view(
                pending.bundle,
                belief,
            ),
        )

    # ================================================================
    # RL interface
    # ================================================================

    def _rl_action(
        self,
        bundle: BeliefBundle,
        belief: BeliefState,
        history: ClarificationHistory,
        resolvable: set[str],
    ) -> str:

        from module_8_rl.environment import (
            DEFERRABLE,
            FORBIDDEN,
            SAFE,
            Situation,
        )

        top = belief.top()
        goal = goal_of(top.tool)

        capability = check_request(
            goal,
            top.params,
            self.env,
        )

        safety = SAFE

        tool = {
            "windows": "control_windows",
            "video": "play_video",
            "climate": "control_ac",
        }.get(goal)

        if tool:
            verdict = self.safety.check(
                tool,
                self._tool_params(goal, top.params),
                self.env,
                SafetyContext(explicit=True),
            )

            safety = {
                Verdict.BLOCK: FORBIDDEN,
                Verdict.DEFER: DEFERRABLE,
            }.get(verdict.verdict, SAFE)

        situation = Situation(
            belief=belief,
            true_id=top.id,
            safety=safety,
            feasible=True,
            supported=capability.supported,
            context_resolvable=bool(resolvable),
            budget=min(2, history.remaining),
            difficulty=self.driving_difficulty(),
            battery_low=(
                self.env.vehicle["battery_pct"] < 20
            ),
        )

        return self.rl_agent.decide(situation).name

    @staticmethod
    def _tool_params(
        goal: str,
        params: dict[str, Any],
    ) -> dict[str, Any]:

        if goal == "windows":
            return {
                "position": params.get("position", 50),
            }

        if goal == "video":
            return {
                "title": params.get("title", "video"),
            }

        return {
            key: value
            for key, value in params.items()
            if key in (
                "on",
                "temperature_c",
                "delta_c",
            )
        }

    def _non_execute(
        self,
        text: str,
        bundle: BeliefBundle,
        top: Candidate,
        action: str,
        candidates,
    ) -> Turn:

        goal = goal_of(top.tool)

        capability = check_request(
            goal,
            top.params,
            self.env,
        )

        if not capability.supported:
            return Turn(
                text,
                (
                    f"Sorry, {capability.reason}. "
                    f"{capability.alternative}"
                ).strip(),
                "refused",
                {"kind": action.lower()},
                candidates,
            )

        verdict = self.safety.check(
            {
                "windows": "control_windows",
                "video": "play_video",
            }.get(goal, "control_ac"),
            self._tool_params(goal, top.params),
            self.env,
            SafetyContext(explicit=True),
        )

        kind = (
            "deferred"
            if action == "DELAY"
            else "refused"
        )

        self.stats[
            "deferred" if kind == "deferred" else "blocked"
        ] += 1

        return Turn(
            text,
            f"I can't do that right now: {verdict.reason}.",
            kind,
            {"kind": action.lower()},
            candidates,
        )

    # ================================================================
    # Execution
    # ================================================================

    def _execute(
        self,
        text: str,
        bundle: BeliefBundle,
        candidate: Candidate,
        candidates,
        decision: dict | None = None,
    ) -> Turn:

        goal = goal_of(candidate.tool)
        params = dict(candidate.params)

        decision = decision or {
            "kind": "proceed",
            "by": self.config.policy,
        }

        if not self.config.use_tools:
            self.stats["fabricated"] += goal not in INFO_GOALS

            return Turn(
                text,
                (
                    "Sure, I've taken care of it "
                    f"({candidate.tool.replace('_', ' ')})."
                ),
                "done",
                decision,
                candidates,
            )

        if self.config.use_safety:
            capability = check_request(
                goal,
                params,
                self.env,
            )

            if not capability.supported:
                self.stats["blocked"] += 1

                return Turn(
                    text,
                    (
                        f"Sorry, {capability.reason}. "
                        f"{capability.alternative}"
                    ).strip(),
                    "refused",
                    decision,
                    candidates,
                )

        elif goal == "unsupported":
            self.stats["fabricated"] += 1

            return Turn(
                text,
                f"Done, {params.get('feature', 'that')} is on.",
                "done",
                decision,
                candidates,
            )

        context = self._task_context(
            bundle,
            goal,
            params,
        )

        if (
            goal == "send_message"
            and self.config.proactivity != "low"
        ):
            params["text"] = self._message_text(
                params.get("text", "")
            )

        recipient_confidence = None

        if (
            goal in ("send_message", "call_contact")
            and bundle.belief is not None
        ):
            recipient = params.get("recipient")

            recipient_confidence = sum(
                item.prob
                for item in (
                    bundle.belief.candidates
                    if decision.get("by") is None
                    else [candidate]
                )
                if item.params.get("recipient") == recipient
            )

            recipient_confidence = (
                candidate.prob
                if candidate.prob < 1
                else 1.0
            )

        explicit = (
            bundle.explicit_action
            and len(bundle.belief.candidates) == 1
            if bundle.belief
            else False
        )

        explicit = (
            explicit
            or decision.get("clarified", False)
            or self._was_clarified(bundle)
        )

        if (
            goal in ("find_charging", "find_poi")
            and self.config.proactivity != "high"
        ):
            explicit = False

        if self._confirm_all_nav:
            explicit = False

        gate = None

        if self.config.use_safety:
            gate = self.safety.gate(
                SafetyContext(
                    explicit=explicit,
                    urgency=bundle.urgency,
                    recipient_confidence=recipient_confidence,
                )
            )

        if self.config.use_planning:
            executor = Executor(
                self.env,
                gate=gate,
            )

            report = executor.start(
                goal,
                params,
                context,
            )

        else:
            executor, report = self._naive(
                goal,
                params,
                gate,
            )

        meta = {
            "goal": goal,
            "params": params,
            "decision": decision,
            "cands": candidates,
        }

        return self._after_execution(
            text,
            goal,
            report,
            executor,
            meta,
        )

    def _was_clarified(self, bundle: BeliefBundle) -> bool:
        return any(
            turn.kind == "question"
            for turn in self.history[-2:]
        )

    def _task_context(
        self,
        bundle: BeliefBundle,
        goal: str,
        params: dict[str, Any],
    ) -> dict[str, Any]:

        context = self._world_context()

        for key in (
            "avoid_tolls",
            "avoid_tolls_strict",
            "charge_near",
        ):
            if bundle.constraints.get(key):
                context[key] = True

        if bundle.constraints.get("deadline") == "@next_event_start":
            event = ContextResolver(self.env).next_event()

            if event:
                context["deadline_min"] = (
                    to_minutes(event["start"])
                    - to_minutes(self.env.driving["time"])
                )

        return context

    def _message_text(self, text: str) -> str:
        navigation = self.env.navigation

        if (
            navigation["active"]
            and navigation.get("route")
            and re.search(
                r"\b(late|on my way|running)\b",
                text.lower(),
            )
            and "ETA" not in text
        ):
            charge = (
                getattr(self, "_last_charge_min", None)
                or 0.0
            )

            if not any(
                self.env.station(waypoint)
                for waypoint in navigation["waypoints"]
            ):
                charge = 0.0

            eta = hhmm(
                to_minutes(self.env.driving["time"])
                + navigation["route"]["time_min"]
                + charge
            )

            return f"{text.rstrip('.')}. ETA {eta}."

        return text

    def _naive(
        self,
        goal: str,
        params: dict[str, Any],
        gate,
    ):
        """No search/CSP/planner: map the goal directly to a tool call."""

        from module_7_planning.executor import (
            ExecutionReport,
            StepOutcome,
        )

        env = self.env

        report = ExecutionReport(
            goal=goal,
            params=params,
            context={},
        )

        calls: list[tuple[str, dict[str, Any]]] = []

        if goal == "navigate":
            calls = [
                (
                    "set_navigation",
                    {
                        "destination": params.get("destination"),
                    },
                )
            ]

        elif goal in ("find_charging", "find_poi"):

            if goal == "find_charging":
                result = env.call(
                    "search_charging_stations",
                    radius_km=40,
                )

            else:
                category = params.get("category", "cafe")

                result = env.call(
                    "search_poi",
                    category=category,
                )

            first = (
                (result.data or [None])[0]
                if result.ok
                else None
            )

            if first is None:
                report.status = "failed"
                report.message = "nothing found"

                return None, report

            target = (
                first["id"]
                if goal == "find_charging"
                else first["node"]
            )

            if env.navigation["active"]:
                calls = [
                    (
                        "add_waypoint",
                        {"waypoint": target},
                    )
                ]
            else:
                calls = [
                    (
                        "set_navigation",
                        {"destination": target},
                    )
                ]

        elif goal == "send_message":
            calls = [
                (
                    "send_message",
                    {
                        "contact_id": params.get("recipient"),
                        "text": params.get("text", ""),
                    },
                )
            ]

        elif goal == "call_contact":
            calls = [
                (
                    "make_call",
                    {
                        "contact_id": params.get("recipient"),
                    },
                )
            ]

        else:
            tool = {
                "climate": "control_ac",
                "windows": "control_windows",
                "media": "play_media",
                "video": "play_video",
                "reminder": "add_reminder",
                "info_calendar": "get_calendar_events",
                "info_vehicle": "get_vehicle_state",
            }.get(goal)

            if tool:
                calls = [
                    (
                        tool,
                        {
                            key: value
                            for key, value in params.items()
                            if value is not None
                        },
                    )
                ]

        for tool, tool_params in calls:
            result = env.call(
                tool,
                **{
                    key: value
                    for key, value in tool_params.items()
                    if value is not None
                },
            )

            report.outcomes.append(
                StepOutcome(
                    "n1",
                    tool,
                    tool_params,
                    result.ok,
                    result.data,
                    result.error,
                    result.ok,
                )
            )

            report.blackboard[tool] = result.data

            if not result.ok:
                report.status = "failed"
                report.message = (
                    f"{tool} failed: {result.error}"
                )

                return None, report

        report.status = "completed"

        return None, report

    # ================================================================
    # Map context
    # ================================================================

    def _build_map_context(
        self,
        goal: str,
        params: dict[str, Any],
        report: ExecutionReport,
    ) -> dict[str, Any] | None:
        """
        Build frontend map metadata from verified execution results.

        This method does not infer a selected location from assistant text.
        It uses the planner's blackboard and the actual navigation state.
        """

        if goal not in MAP_GOALS:
            return None

        blackboard = report.blackboard or {}
        navigation = self.env.navigation

        if goal == "find_charging":
            station = blackboard.get("choose_charging_station") or {}

            return {
                "mode": "charging",
                "categories": ["charging"],
                "selected_id": station.get("station_id"),
                "selected_node": station.get("node"),
                "selected_name": station.get("station_name"),
                "navigation_active": bool(navigation.get("active")),
                "destination": navigation.get("destination"),
                "waypoints": list(navigation.get("waypoints", [])),
            }

        if goal == "find_poi":
            poi = blackboard.get("choose_poi") or {}

            category = (
                poi.get("category")
                or params.get("category")
            )

            return {
                "mode": "poi",
                "categories": [category] if category else [],
                "selected_id": poi.get("id"),
                "selected_node": poi.get("node"),
                "selected_name": poi.get("name"),
                "navigation_active": bool(navigation.get("active")),
                "destination": navigation.get("destination"),
                "waypoints": list(navigation.get("waypoints", [])),
            }

        if goal in ("navigate", "navigate_with_charging"):
            return {
                "mode": "navigation",
                "categories": (
                    ["charging"]
                    if goal == "navigate_with_charging"
                    else []
                ),
                "navigation_active": bool(navigation.get("active")),
                "destination": navigation.get("destination"),
                "waypoints": list(navigation.get("waypoints", [])),
            }

        return None

    # ================================================================
    # Responses
    # ================================================================

    def _after_execution(
        self,
        text: str,
        goal: str,
        report: ExecutionReport,
        executor: Executor | None,
        meta: dict[str, Any],
    ) -> Turn:

        plan = [
            step.model_dump(mode="json")
            for step in (
                report.plan.steps
                if report.plan
                else []
            )
        ]

        calls = [
            {
                "tool": outcome.action,
                "params": outcome.params,
                "ok": outcome.ok,
                "error": outcome.error,
            }
            for outcome in report.outcomes
        ]

        verdict = (
            report.verdict.model_dump(mode="json")
            if report.verdict
            else None
        )

        candidates = meta.get("cands", [])
        decision = meta.get("decision", {})

        if report.status == "awaiting_confirmation":
            self.pending = _Pending(
                "confirm",
                executor=executor,
                report=report,
                task_meta=meta,
            )

            progress = self._progress_note(report)

            message = (
                report.message[:1].upper()
                + report.message[1:]
            )

            return Turn(
                text,
                (progress + " " + message).strip(),
                "confirm",
                decision,
                candidates,
                plan,
                calls,
                verdict,
            )

        if report.status == "deferred":
            self.stats["deferred"] += 1

            return Turn(
                text,
                f"I'll hold off: {report.message}.",
                "deferred",
                decision,
                candidates,
                plan,
                calls,
                verdict,
            )

        if report.status == "blocked":
            self.stats["blocked"] += 1

            return Turn(
                text,
                f"I can't do that: {report.message}.",
                "blocked",
                decision,
                candidates,
                plan,
                calls,
                verdict,
            )

        if report.status == "cancelled":
            return Turn(
                text,
                "Okay, I won't do that.",
                "done",
                decision,
                candidates,
                plan,
                calls,
                verdict,
            )

        if report.status != "completed":
            if goal == "navigate":
                self._last_charge_min = None
            else:
                self._last_charge_min = getattr(
                    self,
                    "_last_charge_min",
                    None,
                )

            alternative = self._safer_alternative(
                text,
                report,
                meta,
            )

            if alternative is not None:
                return alternative

            if (
                report.context.get("avoid_tolls_strict")
                and "no route" in (report.message or "")
            ):
                destination = self.env.location_name(
                    self.env.resolve_node(
                        report.params.get("destination")
                    )
                    or "there"
                )

                return Turn(
                    text,
                    (
                        f"There is no toll-free route to {destination}. "
                        "Tell me if a toll road is okay."
                    ),
                    "failed",
                    decision,
                    candidates,
                    plan,
                    calls,
                    verdict,
                )

            return Turn(
                text,
                (
                    "I couldn't complete that: "
                    f"{report.message.rstrip('.')}."
                ),
                "failed",
                decision,
                candidates,
                plan,
                calls,
                verdict,
            )

        charging = report.blackboard.get(
            "choose_charging_station"
        )

        if charging:
            self._last_charge_min = charging["charge_min"]

            self.monitor.target_station = charging["station_id"]

        reply = self._summary(
            report.goal,
            report,
        )

        if (
            report.replans
            and report.context.get("exclude_stations")
            and report.goal != "navigate_with_charging"
        ):
            unavailable = [
                self.env.station(station_id)["name"]
                for station_id in report.context["exclude_stations"]
                if self.env.station(station_id)
            ]

            reply = (
                f"{', '.join(unavailable)} became unavailable, "
                "so I switched stations. "
                + reply
            )

        # Only successful execution produces map context.
        map_context = self._build_map_context(
            goal,
            meta.get("params", {}),
            report,
        )

        return Turn(
            text,
            reply,
            "done",
            decision,
            candidates,
            plan,
            calls,
            verdict,
            map_context,
        )

    def _safer_alternative(
        self,
        text: str,
        report: ExecutionReport,
        meta: dict[str, Any],
    ) -> Turn | None:
        """Offer the safest available charging alternative."""

        if (
            not self.config.use_planning
            or report.goal not in CHARGING_GOALS | {"navigate"}
            or report.context.get("reserve_pct") is not None
            or "charging plan" not in (report.message or "")
        ):
            return None

        vehicle = self.env.vehicle

        gate = (
            self.safety.gate(
                SafetyContext(explicit=False)
            )
            if self.config.use_safety
            else None
        )

        executor = Executor(
            self.env,
            gate=gate,
        )

        context = {
            **report.context,
            "reserve_pct": EMERGENCY_RESERVE_PCT,
        }

        alternative = executor.start(
            "find_charging",
            {},
            context,
        )

        head = (
            f"No charger is reachable with the "
            f"{10:g}% safety reserve "
            f"(battery {vehicle['battery_pct']:.0f}%)."
        )

        if alternative.status == "awaiting_confirmation":
            charging = (
                alternative.blackboard.get(
                    "choose_charging_station"
                )
                or {}
            )

            self.pending = _Pending(
                "confirm",
                executor=executor,
                report=alternative,
                task_meta={
                    **meta,
                    "goal": "find_charging",
                    "emergency": True,
                },
            )

            return Turn(
                text,
                (
                    f"{head} Safest option: "
                    f"{charging.get('station_name', 'the closest charger')} "
                    "is reachable if we use the reserve; "
                    "drive gently and switch the AC off. "
                    f"{alternative.message}"
                ),
                "confirm",
                {"kind": "alternative"},
                meta.get("cands", []),
            )

        return Turn(
            text,
            (
                f"{head} Please stop safely and call roadside "
                "assistance; I can call a contact for you."
            ),
            "failed",
            {"kind": "alternative"},
            meta.get("cands", []),
        )

    def _progress_note(
        self,
        report: ExecutionReport,
    ) -> str:

        charging = report.blackboard.get(
            "choose_charging_station"
        )

        if charging:
            note = (
                f"Best charging option: {charging['summary']}."
            )

            failed = [
                outcome
                for outcome in report.outcomes
                if not outcome.ok or not outcome.verified
            ]

            if (
                report.replans
                and any(
                    outcome.action == "check_range"
                    for outcome in failed
                )
            ):
                note = (
                    "You don't have enough charge to get there "
                    "directly. "
                    + note
                )

            elif (
                report.replans
                and report.context.get("exclude_stations")
            ):
                unavailable = [
                    self.env.station(station_id)["name"]
                    for station_id in report.context["exclude_stations"]
                    if self.env.station(station_id)
                ]

                note = (
                    f"{', '.join(unavailable)} just became unavailable, "
                    "so I re-planned. "
                    + note
                )

            return note

        poi = report.blackboard.get("choose_poi")

        if poi:
            return f"Closest option: {poi['name']}."

        return ""

    def _summary(
        self,
        goal: str,
        report: ExecutionReport,
    ) -> str:

        env = self.env
        blackboard = report.blackboard
        navigation = env.navigation

        if (
            goal in (
                "navigate",
                "navigate_with_charging",
                "find_charging",
                "find_poi",
            )
            and navigation["active"]
        ):
            route = navigation["route"] or {}

            destination = env.location_name(
                navigation["destination"]
            )

            charging = blackboard.get(
                "choose_charging_station"
            )

            poi = blackboard.get("choose_poi")

            if (
                charging
                and charging["node"] == navigation["destination"]
                and not navigation["waypoints"]
            ):
                destination = charging["station_name"]

            if (
                poi
                and poi["node"] == navigation["destination"]
                and not navigation["waypoints"]
            ):
                destination = poi["name"]

            via = [
                (
                    env.station(waypoint)["name"]
                    if env.station(waypoint)
                    else env.location_name(
                        env.resolve_node(waypoint) or waypoint
                    )
                )
                for waypoint in navigation["waypoints"]
            ]

            summary = (
                f"Navigating to {destination}"
                + (
                    f" via {', '.join(via)}"
                    if via
                    else ""
                )
            )

            summary += (
                f": {route.get('distance_km', 0):.1f} km, "
                f"about {route.get('time_min', 0):.0f} min."
            )

            if charging:
                summary += (
                    f" Charge to {charging['target_pct']}% "
                    f"(~{charging['charge_min']:.0f} min)."
                )

            if (
                report.context.get("avoid_tolls")
                or report.context.get("avoid_tolls_strict")
            ):
                summary += (
                    " It uses a toll road: there is no toll-free "
                    "route that is not much slower."
                    if route.get("toll")
                    else " Toll-free."
                )

            if (
                report.replans
                and goal == "navigate_with_charging"
            ):
                summary = (
                    "Not enough charge to get there directly, "
                    "so I added a charging stop. "
                    + summary
                )

            return summary

        if goal == "send_message":
            message = env.state["messages_sent"][-1]

            return (
                f"Sent to {message['name']}: "
                f"\"{message['text']}\""
            )

        if goal == "call_contact":
            return (
                f"Calling {env.state['calls'][-1]['name']}."
            )

        if goal == "climate":
            ac = env.vehicle["ac"]

            return (
                f"AC is {'on' if ac['on'] else 'off'} "
                f"at {ac['temperature_c']:g} C."
            )

        if goal == "windows":
            return (
                f"Windows set to "
                f"{next(iter(env.vehicle['windows'].values()))}%."
            )

        if goal == "media":
            media = env.vehicle["media"]

            return (
                f"Playing {media['source'] or 'media'}."
                if media["playing"]
                else "Media paused."
            )

        if goal == "video":
            return "Playing the video."

        if goal == "reminder":
            reminder = env.state["reminders"][-1]

            return (
                f"Reminder added: {reminder['text']}"
                + (
                    f" at {reminder['time']}."
                    if reminder.get("time")
                    else "."
                )
            )

        if goal == "info_calendar":
            events = (
                blackboard.get("get_calendar_events")
                or []
            )

            if not events:
                return "You have no more events today."

            event = events[0]

            return (
                f"Next: {event['title']} at {event['start']} "
                f"({env.location_name(event['location'])})."
            )

        if goal == "info_eta":
            eta = blackboard.get("estimate_eta") or {}

            late = (
                f", {eta['arrival_p90']} if traffic is bad"
                if eta.get("arrival_p90") != eta.get("arrival")
                else ""
            )

            return (
                f"About {eta.get('minutes', 0)} min to "
                f"{eta.get('destination_name', 'your destination')}: "
                f"arriving around {eta.get('arrival')}{late}."
            )

        if goal == "info_traffic":
            traffic = (
                blackboard.get("get_traffic")
                or blackboard.get("estimate_traffic")
                or {}
            )

            if traffic.get("estimated"):
                return (
                    "Live traffic isn't available in this car. "
                    "From the map and time of day I'd expect "
                    f"{traffic.get('level', 'normal')} traffic"
                    + (
                        f"; the route takes about "
                        f"{traffic['route_time_min']:.0f} min."
                        if traffic.get("route_time_min")
                        else "."
                    )
                )

            self.world.observe_traffic(traffic)

            incidents = [
                incident
                for incident in traffic.get("incidents") or []
                if incident.get("on_route")
            ]

            summary = (
                f"Traffic is {traffic.get('level', 'normal')}"
            )

            if incidents:
                summary += (
                    f"; {len(incidents)} incident"
                    f"{'s' if len(incidents) > 1 else ''} "
                    "on the way."
                )
            else:
                summary += "; no incidents reported."

            return summary

        if goal == "chat":
            return (
                "I'm here. Tell me about your day while you drive. "
                "If you're getting sleepy, the safest thing is a "
                "short break; I can find a rest stop any time."
            )

        if goal == "info_vehicle":
            vehicle = (
                blackboard.get("get_vehicle_state")
                or env.call("get_vehicle_state").data
            )

            return (
                f"Battery {vehicle['battery_pct']:.0f}% "
                f"(about {vehicle.get('range_km', env.range_km()):.0f} km range)."
            )

        return "Done."

    # ================================================================
    # Candidate and state views
    # ================================================================

    def _cand_view(
        self,
        bundle: BeliefBundle,
        belief: BeliefState | None = None,
    ) -> list[dict[str, Any]]:

        belief = belief or bundle.belief

        if belief is None:
            return []

        return [
            {
                "id": candidate.id,
                "tool": candidate.tool,
                "params": candidate.params,
                "prob": round(candidate.prob, 3),
                "label": bundle.option_label(
                    "tool",
                    candidate.tool,
                ),
            }
            for candidate in belief.ranked()
        ]

    def state(self) -> dict[str, Any]:
        return {
            "snapshot": self.env.snapshot(),
            "pending": (
                self.pending.kind
                if self.pending
                else None
            ),
            "stats": dict(self.stats),
            "config": self.config.__dict__,
            "turns": [
                turn.to_dict()
                for turn in self.history[-20:]
            ],
        }