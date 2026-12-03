"""Explicit state transitions and machine-readable state/event stream."""
from time import perf_counter_ns
from .schema import Event

TERMINALS = {"completed","already_satisfied","failed","safely_stopped","cancelled",
             "requires_clarification","unsupported_task","insufficient_scene_information",
             "verification_unknown","retry_budget_exhausted","plan_only"}
GRAPH = {
    "idle":{"interpreting_instruction"},
    "interpreting_instruction":{"observing_scene"},
    "observing_scene":{"grounding_instruction"},
    "grounding_instruction":{"reasoning_about_goal"},
    "reasoning_about_goal":{"planning_grasp"},
    "planning_grasp":{"planning_motion"},
    "planning_motion":{"validating_plan"},
    "validating_plan":{"executing_approach"},
    "executing_approach":{"closing_gripper"},
    "closing_gripper":{"verifying_grasp"},
    "verifying_grasp":{"executing_lift","verifying_final_goal"},
    "executing_lift":{"verifying_retention"},
    "verifying_retention":{"executing_transport","verifying_final_goal"},
    "executing_transport":{"executing_release"},
    "executing_release":{"verifying_release"},
    "verifying_release":{"executing_retreat"},
    "executing_retreat":{"verifying_final_goal"},
    "verifying_final_goal":{"completed"},
    "recovering":{"replanning"},
    "replanning":{"observing_scene"},
}
RECOVERY_FROM={"observing_scene","grounding_instruction","reasoning_about_goal","planning_grasp","planning_motion",
               "validating_plan","executing_approach","verifying_grasp","verifying_final_goal"}


class StateMachine:
    def __init__(self,clock,events,callback=None):
        self.clock=clock
        self.events=events
        self.callback=callback
        self.state="idle"
        self.begin=perf_counter_ns()
        self.observation_id=None
        self.plan_id=None

    def emit(self,name,reason="",severity="info",**data):
        event=Event(self.clock(),(perf_counter_ns()-self.begin)/1e6,name,self.state,severity,reason,
                    self.observation_id,self.plan_id,data)
        self.events.append(event)
        if self.callback:
            self.callback(event)

    def transition(self,state,reason=""):
        old=self.state
        terminal=state in TERMINALS and state!="completed" and old not in TERMINALS
        allowed=state in GRAPH.get(old,set()) or terminal or state=="recovering" and old in RECOVERY_FROM
        if not allowed:
            raise ValueError(f"Illegal execution transition {old} -> {state}")
        self.state=state
        self.emit("state_changed",reason,previous=old)
