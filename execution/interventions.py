"""Explicit simulation fault interventions for the Phase 8 experiments."""
import pybullet as p

from simulation.objects import create_box

INJECTIONS={
    "target_shift":("before_preflight","scene_changed"),
    "obstacle_added":("before_preflight","scene_changed"),
    "destination_occupied":("before_preflight","scene_changed"),
    "empty_grasp":("before_close_gripper","empty_grasp"),
    "low_friction":("before_close_contact_to_lift","grasp_lost"),
    "controller_delay":("before_current_to_pre_grasp","tracking_error"),
    "stale_observation":("before_preflight","stale_observation"),
    "temporary_dropout":("before_preflight","target_temporarily_lost"),
    "persistent_unknown":("before_observation","unknown_depth"),
    "ambiguity":("before_observation","ambiguous_target"),
    "protected_disturbance":("before_preflight","protected_object_changed"),
}


class Injection:
    def __init__(self,kind,scene,target="blue",protected="red"):
        self.kind=kind
        self.scene=scene
        self.target=target
        self.protected=protected
        self.applied=False
        self.detected=False

    def _push(self,key,force,ticks):
        ids=self.scene.block_ids|self.scene.asset_ids
        body=ids[key]
        for _ in range(ticks):
            p.applyExternalForce(body,-1,force,(0.,0.,0.),p.LINK_FRAME,physicsClientId=self.scene.client_id)
            self.scene.step()
        self.scene.step(45)

    def __call__(self,stage,executor):
        hook,expected=INJECTIONS[self.kind]
        if self.applied or stage!=hook:
            return
        self.applied=True
        scene=self.scene
        kind=self.kind
        executor.sm.emit("controlled_fault_injected",kind,"warning",expected=expected)
        if kind in {"target_shift","empty_grasp","protected_disturbance"}:
            target=self.protected if kind=="protected_disturbance" else self.target
            self._push(target,(-1.5,0.,0.) if target=="blue" else (1.8,0.,0.),14)
        elif kind in {"obstacle_added","destination_occupied"}:
            goal=executor.result.motion.candidate.desired_object_pose
            center=(.12,-.29,scene.table_height+.035)
            if kind=="destination_occupied" and goal:
                center=(*goal.position_m[:2],scene.table_height+.035)
            create_box(scene.client_id,(.065,.065,.070),center,(.25,.22,.27,1.),0.)
            scene.step(8)
        elif kind=="low_friction":
            key=(scene.block_ids|scene.asset_ids)[self.target]
            p.changeDynamics(key,-1,lateralFriction=0.,spinningFriction=0.,rollingFriction=0.,
                             physicsClientId=scene.client_id)
        elif kind=="controller_delay":
            # Explicit controlled fault to the arm velocity cap.
            scene.robot._arm_speed=.018
        elif kind=="stale_observation":
            scene.step(round(3.25/scene.time_step))
        elif kind=="temporary_dropout":
            from dataclasses import replace
            original=executor.observer.capture
            def once(alternate=False):
                executor.observer.capture=original
                state=original(alternate)
                return replace(state,objects=())
            executor.observer.capture=once
        elif kind=="persistent_unknown":
            # The package carries through a genuinely occluded region in this
            # fixture. This marker labels the controlled challenge, not a result.
            pass
