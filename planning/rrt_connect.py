"""Bounded joint-space interpolation and bidirectional RRT-Connect."""
from dataclasses import dataclass
from pathlib import Path
from time import monotonic, perf_counter_ns
import math
import random
import tomllib

from .motion_schema import EdgeCheck, JointVector, Search, StateCheck


def settings():
    return tomllib.loads((Path(__file__).resolve().parents[1]/"configs/motion_planning.toml").read_text())


def interpolate(a, b, t) -> JointVector:
    if t==0.:
        return tuple(a)
    if t==1.:
        return tuple(b)
    return tuple(x+(y-x)*t for x,y in zip(a,b))


def minimum(values):
    return min((v for v in values if v is not None),default=None)


@dataclass(frozen=True)
class Space:
    lower: JointVector
    upper: JointVector
    weights: JointVector
    speed: JointVector
    acceleration: JointVector
    margin: float = 0.

    def valid(self, q):
        return len(q)==7 and all(math.isfinite(x) and a+self.margin<=x<=b-self.margin
                                 for x,a,b in zip(q,self.lower,self.upper))

    def distance(self, a, b):
        return math.hypot(*(w*(x-y) for x,y,w in zip(a,b,self.weights)))

    def sample(self, rng):
        return tuple(rng.uniform(a+self.margin,b-self.margin) for a,b in zip(self.lower,self.upper))


LEVERS = (1.00,.93,.80,.67,.51,.36,.24)


def edge(a,b,check,options,*,jaw_a=0.,jaw_b=0.,scale=1.,adaptive=True,payload_m=0.) -> EdgeCheck:
    """Validate a discretized edge, subdividing near modeled geometry."""
    delta=tuple(abs(x-y) for x,y in zip(a,b))
    count=max(1,math.ceil(max(delta,default=0.)/(options["max_joint_step_rad"]*scale)),
              math.ceil(sum((arm+payload_m)*d for arm,d in zip(LEVERS,delta))/(options["max_link_bound_m"]*scale)),
              math.ceil(abs(jaw_b-jaw_a)/(options["jaw_step_m"]*scale)))
    sampled=0
    distances=[]
    def at(t):
        nonlocal sampled
        q=interpolate(a,b,t)
        s=check(q,jaw_a+(jaw_b-jaw_a)*t)
        sampled+=1
        distances.append(s.clearance_m)
        if not s.valid:
            return s,q
        return None
    previous=None
    for i in range(count+1):
        t=i/count
        q=interpolate(a,b,t)
        current=check(q,jaw_a+(jaw_b-jaw_a)*t)
        sampled+=1
        distances.append(current.clearance_m)
        if not current.valid:
            return EdgeCheck(False,current.reasons,minimum(distances),current.contacts,sampled,q)
        if adaptive and i and minimum((previous.clearance_m,current.clearance_m,1.))<options["near_clearance_m"]:
            failure=at((i-.5)/count)
            if failure:
                state,point=failure
                return EdgeCheck(False,state.reasons,minimum(distances),state.contacts,sampled,point)
        previous=current
    return EdgeCheck(True,clearance_m=minimum(distances),sampled=sampled)


@dataclass
class Node:
    point: JointVector
    parent: int | None


def root_path(nodes, index):
    path=[]
    while index is not None:
        path.append(nodes[index].point)
        index=nodes[index].parent
    return path[::-1]


def shortcut(path, connect, rng, attempts):
    """Remove interior waypoints only after validating the shortcut."""
    result=list(path)
    for _ in range(attempts):
        n=len(result)
        if n<3:
            break
        i,j=sorted(rng.sample(range(n),2))
        if j>i+1 and connect(result[i],result[j]).valid:
            result[i+1:j]=[]
    return tuple(result)


def solve_path(start,goal,space,state,connect,options,seed,*,allow_search=True,smooth=True):
    """Connect two bounded configurations using alternating start and goal trees."""
    begin=perf_counter_ns()
    def done(status,algorithm,direct,raw=(),short=(),iterations=0,nodes=0,before=None,after=None):
        return Search(status,algorithm,direct,tuple(raw),tuple(short),iterations,nodes,
                      (perf_counter_ns()-begin)/1e6,before,after)
    for name,q in (("start",start),("goal",goal)):
        result=state(q) if space.valid(q) else StateCheck(False,("joint_limit_or_nonfinite",))
        if not result.valid:
            return done("invalid_"+name,"none",EdgeCheck(False,result.reasons,contacts=result.contacts,first_rejected=q))
    direct=connect(start,goal)
    if direct.valid:
        return done("found","direct",direct,(start,goal),(start,goal),before=direct.clearance_m,after=direct.clearance_m)
    if not allow_search:
        return done("direct_path_blocked","direct",direct)
    rng=random.Random(seed)
    left,right=[Node(start,None)],[Node(goal,None)]
    forward=True
    end=monotonic()+options["seconds"]
    extensions=0

    def extend(tree, point):
        nonlocal extensions
        if monotonic()>=end or extensions>=options["iterations"]:
            return None,False
        parent=min(range(len(tree)),key=lambda i:space.distance(tree[i].point,point))
        near=tree[parent].point
        distance=space.distance(near,point)
        if distance<1e-10:
            return parent,True
        fraction=min(1.,options["extension"]/distance)
        candidate=point if fraction==1. else interpolate(near,point,fraction)
        extensions+=1
        if not connect(near,candidate).valid:
            return None,False
        tree.append(Node(candidate,parent))
        return len(tree)-1,fraction==1.

    while extensions<options["iterations"] and monotonic()<end:
        point=right[0].point if rng.random()<options["goal_bias"] else space.sample(rng)
        ia,_=extend(left,point)
        if ia is not None:
            while True:
                ib,joined=extend(right,left[ia].point)
                if ib is None:
                    break
                if joined:
                    a,b=root_path(left,ia),root_path(right,ib)
                    if not forward:
                        a,b=b,a
                    raw=tuple(a+b[-2::-1])
                    short=shortcut(raw,connect,rng,options["shortcut_attempts"]) if smooth else raw
                    measure=lambda path:minimum(connect(x,y).clearance_m for x,y in zip(path,path[1:]))
                    before=measure(raw)
                    after=measure(short) if short!=raw else before
                    return done("found","rrt_connect",direct,raw,short,extensions,len(left)+len(right),before,after)
        left,right,forward=right,left,not forward
    status="planning_timeout" if monotonic()>=end else "iteration_budget_exceeded"
    return done(status,"rrt_connect",direct,iterations=extensions,nodes=len(left)+len(right))
