"""Registry, calibrated shape fitting, and observation-only integration regressions."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import pybullet as bullet
import pytest

from examples.environment_demo import observed_objects, scene_observation
from grounding.grounder import Grounder
from language.baseline_decomposer import BaselineDecomposer
from language.validation import descriptor
from perception.shape_localizer import estimate_shape
from simulation import SimulationEnvironment
from simulation.environments import assets, create_environment, environment_metadata, list_environments
from simulation.robot import PandaRobot
from spatial.geometry import Tabletop
from spatial.reasoner import solve


def test_environment_registry_metadata_without_client(monkeypatch):
    monkeypatch.setattr(bullet,"connect",lambda *a,**k:pytest.fail("metadata opened a physics client"))
    ids = list_environments()
    assert ids == ("benchmark","household","warehouse","office")
    records = [json.loads(json.dumps(environment_metadata(key))) for key in ids]
    assert [r["identifier"] for r in records]==list(ids)
    assert all(len(r["inventory"])==4 and r["examples"] and not r["capabilities"]["stacking"] for r in records)
    assert {row["identifier"] for r in records[1:] for row in r["inventory"]}==set(assets())
    assert len({o.category for o in assets().values()})==6
    assert not any("position" in obj or "body_id" in obj for r in records for obj in r["inventory"])
    with pytest.raises(ValueError,match="Unknown environment"):
        environment_metadata("unknown")


def test_mesh_manifest_and_missing_asset(tmp_path):
    meshes = [a for a in assets().values() if a.provenance=="ycb_google_16k_scan"]
    assert len(meshes)==2
    for mesh in meshes:
        assert mesh.license=="CC BY 4.0" and mesh.attribution and mesh.mesh_path().is_file()
        path = mesh.mesh_path()
        vertices = np.array([list(map(float,line.split()[1:4])) for line in path.read_text().splitlines()
                             if line.startswith("v ")])
        np.testing.assert_allclose(np.ptp(vertices,axis=0),mesh.dimensions_m,atol=1e-6)
        np.testing.assert_allclose(vertices.min(0)+vertices.max(0),0,atol=1e-6)
    with pytest.raises(FileNotFoundError,match="Missing visual mesh"):
        replace(meshes[0],visual_mesh="absent.obj").mesh_path(tmp_path)
    assert not assets()["mug_ycb"].grasp_metadata(.08)["aperture_compatible"]


@pytest.mark.parametrize("name",list_environments())
def test_seeded_reset_has_stable_dynamic_collision_geometry(name):
    with create_environment(name,seed=912) as scene:
        def read_state():
            scene.step(180)
            output = []
            for key,body in (scene.asset_ids|scene.block_ids).items():
                client = scene.client_id
                mass=bullet.getDynamicsInfo(body,-1,physicsClientId=client)[0]
                assert mass>0
                lo,hi=bullet.getAABB(body,physicsClientId=client)
                assert lo[2]>=scene.table_height-.009
                if key in assets():
                    np.testing.assert_allclose(np.subtract(hi,lo),assets()[key].dimensions_m,atol=.013)
                contacts=bullet.getContactPoints(bodyA=body,physicsClientId=client)
                assert contacts and all(c[2]==scene.table_id and c[8]>-.004 for c in contacts)
                linear,angular=bullet.getBaseVelocity(body,physicsClientId=client)
                assert np.linalg.norm(linear)<.01 and np.linalg.norm(angular)<.10
                output.append(bullet.getBasePositionAndOrientation(body,physicsClientId=client))
            return output
        state=read_state()
        scene.reset(seed=912)
        assert read_state()==state


def test_default_constructor_matches_benchmark_factory():
    with SimulationEnvironment(seed=42) as old, create_environment("benchmark",seed=42) as new:
        assert old.config==new.config
        assert old.block_ids==new.block_ids
        np.testing.assert_array_equal(scene_observation(old).rgbd.rgb,scene_observation(new).rgbd.rgb)
        new.step(180)
        frame = scene_observation(new)
        table = Tabletop.from_config(new.config)
        assert len(observed_objects(frame,table,"benchmark","classical",predictions=()))==4


@pytest.fixture(scope="module")
def warehouse():
    with create_environment("warehouse",seed=42) as scene:
        scene.step(180)
        return scene_observation(scene),Tabletop.from_config(scene.config)


def test_non_cube_geometry_from_camera_without_semantic_labels(warehouse):
    obs,table=warehouse
    obs_objects=observed_objects(obs,table,"warehouse","classical")
    assert all(o.category is None for o in obs_objects)
    red=next(o for o in obs_objects if o.color=="red")
    assert red.geometry=="upright_cylinder_fit"
    assert red.world and red.surface_world and red.world!=red.surface_world
    assert .040<red.dimensions[0]<.070 and .063<red.dimensions[2]<.086
    assert red.upright_axis_world==(0.,0.,1.)
    blue=next(o for o in obs_objects if o.color=="blue")
    assert blue.geometry=="upright_cuboid_fit"
    assert blue.dimensions[0]!=blue.dimensions[1]


def test_missing_and_clipped_depth_do_not_invent_geometry(warehouse):
    obs,table=warehouse
    item=next(o for o in observed_objects(obs,table,"warehouse","classical") if o.color=="red").detection
    depth=np.full_like(obs.rgbd.depth_m,np.nan)
    missing=estimate_shape(replace(obs.rgbd,depth_m=depth),item,table.height_m)
    assert missing.center_world_m is None and missing.dimensions_m is None
    # A cropped edge touching the image boundary provides a surface, with unknown center.
    x,y,w,h=item.bbox
    clipped=replace(item,bbox=(0,y,w,h),mask=None)
    partial=estimate_shape(obs.rgbd,clipped,table.height_m)
    assert partial.center_world_m is None
    unknown=estimate_shape(obs.rgbd,replace(item,object_class="mug"),table.height_m)
    assert unknown.surface_world_m and unknown.visible_bounds_m and unknown.dimensions_m is None


def test_category_aliases_relative_sizes_and_ambiguity(warehouse):
    obs,table=warehouse
    blue,red=[next(o for o in observed_objects(obs,table,"warehouse","classical") if o.color==color)
              for color in ("blue","red")]
    # Explicit observed semantic evidence is required by deterministic grounding.
    assert Grounder().match(descriptor("red bottle")[0],(red,)).status=="unsupported_attribute"
    first=replace(blue,category="bottle",dimensions=(.040,.040,.090))
    second=replace(red,category="bottle",dimensions=(.055,.055,.120))
    both=(first,second)
    assert Grounder().match(descriptor("bottle")[0],both).status=="multiple_matching_objects"
    assert Grounder().match(descriptor("larger bottle")[0],both).ids==(second.observation_id,)
    assert Grounder().match(descriptor("small bottle")[0],both).ids==(first.observation_id,)
    assert Grounder().match(descriptor("cup")[0],(replace(red,category="mug"),)).ids==(red.observation_id,)


def test_calibrated_sorting_region_accepts_supported_footprint(warehouse):
    obs,table=warehouse
    objects=observed_objects(obs,table,"warehouse","classical")
    task=BaselineDecomposer().decompose("Place the red object in the sorting region").task
    grounded=Grounder().ground(task,objects,obs.rgbd.frame_id)
    _,_,report=solve(obs,objects,table,grounded)
    goal=report.steps[0]
    assert goal.goal.destination_region=="sorting region"
    assert goal.selected and dict(table.regions)["sorting region"].contains(goal.selected.footprint)
    _,_,report=solve(obs,objects,replace(table,regions=()),grounded)
    assert report.status=="unsupported_destination"


def test_no_motion_or_simulator_object_pose_in_new_demo(monkeypatch,tmp_path):
    from examples.environment_demo import main
    def forbidden(*args,**kwargs):
        pytest.fail("production demo queried an object pose or tried robot motion")
    monkeypatch.setattr(bullet,"getBasePositionAndOrientation",forbidden)
    for method in ("move_joint","move_joints","move_home","open_gripper","close_gripper","set_gripper_width"):
        monkeypatch.setattr(PandaRobot,method,forbidden)
    monkeypatch.setattr(sys,"argv",["environment","--environment","office","--direct","--output-dir",str(tmp_path)])
    main()
    for name in ("depth.png","rgb.png","semantic_bounds.png","scene_graph.json","spatial_reasoning.json","top_down.png"):
        assert (tmp_path/name).is_file()
    assert json.loads((tmp_path/"environment.json").read_text())["identifier"]=="office"
