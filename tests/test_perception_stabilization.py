"""Stabilization keeps sensor evidence and identity explicit."""
from types import SimpleNamespace

import numpy as np

from execution.runtime import held_observation
from perception.neural_detector import measured_boundary, separate_depth_edges
from perception.supervised_detector import stabilization_options


def test_depth_discontinuity_keeps_nearer_layer_and_raw_samples():
    depth=np.array([[1.,1.,1.1,1.1],[1.,1.,1.1,1.1]],dtype=np.float32)
    before=depth.copy()
    foreground=np.ones_like(depth,dtype=np.uint8)
    result=separate_depth_edges(foreground,depth)
    assert result.tolist()==[[1,1,0,1],[1,1,0,1]]
    assert np.array_equal(depth,before)
    assert foreground.all()


def test_depth_continuity_does_not_cut_sloped_surfaces_or_grow_pixels():
    depth=np.array([[1.,1.01,1.02],[1.002,1.011,1.021]],dtype=np.float32)
    foreground=np.array([[1,1,1],[0,1,1]],dtype=np.uint8)
    assert np.array_equal(separate_depth_edges(foreground,depth),foreground)


def test_lift_verification_requires_an_observed_mask_and_expected_category(monkeypatch):
    calibration=SimpleNamespace(valid_depth=np.isfinite)
    frame=SimpleNamespace(depth_m=np.ones((5,5)),calibration=calibration)
    target=SimpleNamespace(color="blue",category="cube",dimensions=(.05,)*3)
    detection=SimpleNamespace(bbox=(0,0,5,5),mask=None)
    candidate=SimpleNamespace(color="blue",category="cube",detection=detection,observation_id="first")
    snapshot=SimpleNamespace(obs=SimpleNamespace(rgbd=frame),objects=(candidate,))
    monkeypatch.setattr("execution.runtime.reconstruct_world",
                        lambda _,pixels,depth:np.repeat([[0,0,1.0]],len(depth),axis=0))
    def verify():
        return held_observation(snapshot,target,(0,0,.98),.7,require_mask=True)[0]
    assert verify().value=="unknown"
    detection.mask=np.ones((5,5),bool)
    candidate.category=None
    assert verify().value=="unknown"
    candidate.category="bottle"
    assert verify().value=="unknown"
    candidate.category="cube"
    assert verify().value=="true"
    snapshot.objects=(candidate,SimpleNamespace(**(vars(candidate)|{"observation_id":"second"})))
    assert verify().reason=="ambiguous_payload"
    snapshot.objects=(candidate,)
    frame.depth_m[:]=np.nan
    assert verify().value=="unknown"


def test_profiles_do_not_silently_change_other_backends():
    assert not any(stabilization_options("original").values())
    assert {name for name, enabled in stabilization_options("stabilized").items() if enabled} == {
        "depth_edges","merge_identical_depth","extra_lift_view"}
    assert {name for name, enabled in stabilization_options("duplicate").items() if enabled} == {"merge_identical_depth"}


def test_measured_support_boundary_rejects_invalid_depth_and_distinct_color():
    mask=np.array([[False,True,False],[False,False,False]])
    depth=np.ones((2,3),np.float32)
    height=np.array([[.0075,.014,.0075],[.0075,.0075,.0075]])
    rgb=np.zeros((2,3,3),np.uint8)
    rgb[:]=[0,0,220]
    rgb[0,2]=[220,0,0]
    depth[1,1]=np.nan
    result=measured_boundary(mask,depth,height,rgb)
    assert result.tolist()==[[True,True,False],[False,False,False]]
