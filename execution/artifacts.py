"""Export observed scenes, planned/measured trajectories and machine-readable logs."""
from dataclasses import asdict
import json

import cv2
import numpy as np

from examples.environment_demo import write_depth,write_detections
from examples.motion_planning_demo import visualize
from perception.visualization import save_png


def export(directory,result,snapshots):
    directory.mkdir(parents=True,exist_ok=True)
    records=asdict(result)
    (directory/"execution.json").write_text(json.dumps(records,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (directory/"events.jsonl").write_text(
        "".join(json.dumps(event,allow_nan=False)+"\n" for event in records["events"]),encoding="utf-8")
    if snapshots:
        for name,shot in (("initial",snapshots[0]),("final",snapshots[-1])):
            folder=directory/name
            folder.mkdir(exist_ok=True)
            write_depth(folder,shot.camera)
            write_detections(folder,shot.camera,shot.objects)
        if result.motion:
            visualize(directory,snapshots[0].camera.rgbd,result.motion)
        frame=snapshots[-1].camera.rgbd
        canvas=frame.rgb.copy()
        actual=[]
        for s in result.trace:
            try:
                actual.append(tuple(round(v) for v in frame.calibration.project_world(s.tcp_m)))
            except ValueError:
                if len(actual)>1:
                    cv2.polylines(canvas,[np.asarray(actual,np.int32)],False,(85,232,124),2,cv2.LINE_AA)
                actual=[]
        if len(actual)>1:
            cv2.polylines(canvas,[np.asarray(actual,np.int32)],False,(85,232,124),2,cv2.LINE_AA)
        cv2.rectangle(canvas,(0,0),(canvas.shape[1],25),(25,29,40),-1)
        cv2.putText(canvas,f"{result.status} | measured TCP trace",(8,17),cv2.FONT_HERSHEY_SIMPLEX,.47,(235,241,250),1)
        save_png(directory/"measured_trajectory.png",canvas)
    if result.trace:
        tracking_chart(directory,result)


def tracking_chart(directory,result):
    samples=result.trace
    width,height=920,690
    canvas=np.full((height,width,3),(23,27,34),np.uint8)
    lines=(("Joint max error per sample, rad",[s.joint_error_rad for s in samples],(90,211,255)),
           ("TCP error, m",[s.tcp_error_m or 0. for s in samples],(120,243,160)),
           ("Measured aperture, m",[s.jaw_m for s in samples],(250,184,95)),
           ("Measured finger force, N",[min(s.finger_force_n) for s in samples],(232,144,245)))
    times=[s.time_s for s in samples]
    duration=max(times[-1]-times[0],.001)
    for i,(label,series,color) in enumerate(lines):
        y=24+i*148
        cap=max(max(series)*1.12,.001)
        x0,x1=85,885
        cv2.putText(canvas,label,(28,y+20),cv2.FONT_HERSHEY_SIMPLEX,.53,(245,245,245),1,cv2.LINE_AA)
        cv2.rectangle(canvas,(x0,y+35),(x1,y+130),(76,84,98),1)
        cv2.putText(canvas,f"{cap:.3f}",(28,y+44),cv2.FONT_HERSHEY_SIMPLEX,.38,(193,197,205),1)
        xy=np.array([(round(x0+(x1-x0)*(t-times[0])/duration),round(y+130-95*v/cap))
                     for t,v in zip(times,series)],np.int32)
        if len(xy)>1:
            cv2.polylines(canvas,[xy],False,color,1,cv2.LINE_AA)
    y=648
    cv2.putText(canvas,f"Simulation time elapsed  0 to {duration:.2f} s     Recoveries  {len(result.recovery)}",
                (28,y),cv2.FONT_HERSHEY_SIMPLEX,.52,(237,240,245),1)
    for event in result.events:
        if event.name=="recovery_started" and times[0]<=event.time_s<=times[-1]:
            x=round(85+(885-85)*(event.time_s-times[0])/duration)
            cv2.line(canvas,(x,45),(x,610),(244,126,90),1)
    save_png(directory/"tracking.png",canvas)
