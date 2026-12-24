import json
import os

import numpy as np
from mathutils import Quaternion, Vector

from gear import glove_frame
from lib import ring, smoothstep, superellipse, unit

HERE = os.path.dirname(os.path.abspath(__file__))
TO_BLENDER = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])


class Arm:
    def __init__(self, joints):
        pose = json.load(open(f'{HERE}/pose.json'))
        self.j = joints
        self.wrist, (self.d, self.thumb, self.palm) = glove_frame(joints, 'L', -1.0)
        self.elbow = joints['elbow_L']
        self.shoulder = joints['shoulder_L']
        self.fore = unit(self.wrist - self.elbow)
        self.length = np.linalg.norm(self.wrist - self.elbow)

        def quat(v):
            return Quaternion((v[3], v[0], v[1], v[2]))

        def move(name):
            b = pose[name]
            rot = np.array((quat(b['q']) @ quat(b['rq']).inverted()).to_matrix())
            rot = TO_BLENDER @ rot @ TO_BLENDER.T
            m = np.eye(4)
            m[:3, :3] = rot
            m[:3, 3] = TO_BLENDER @ b['p'] - rot @ (TO_BLENDER @ b['rp'])
            return m

        self.moves = {'upperarm': move('upperarm_L'), 'forearm': move('forearm_L')}
        hand, tog = pose['hand_L'], pose['toggle0']
        local = quat(hand['q']).inverted() @ quat(tog['q'])
        rest = quat(hand['rq'])
        grip = Vector(pose['grip'])
        z = local @ Vector((0, 0, 1))
        self.handle = TO_BLENDER @ (Vector(hand['rp']) + rest @ grip)
        self.axis = unit(TO_BLENDER @ (rest @ z))
        if self.axis @ self.thumb < 0:
            self.axis = -self.axis
        self.along = unit(self.d - self.axis * (self.d @ self.axis))
        self.under = unit(np.cross(self.along, self.axis))
        if self.under @ self.palm < 0:
            self.under = -self.under
        cam = np.array(pose['cam'][12:15])
        eye = np.linalg.inv(self.moves['forearm']) @ np.r_[TO_BLENDER @ cam, 1]
        rel = eye[:3] - (self.elbow + self.fore * self.length * 0.6)
        side = unit(self.thumb - self.fore * (self.thumb @ self.fore))
        self.side, self.back = side, unit(np.cross(self.fore, side))
        if self.back @ self.palm > 0:
            self.back = -self.back
        self.eye_angle = np.arctan2(rel @ self.back, rel @ self.side)

    def at(self, along, across, palm):
        return self.wrist + self.d * along + self.thumb * across + self.palm * palm

    def wrap(self, theta, r, off):
        t = np.radians(theta)
        return self.handle + self.axis * off + r * (np.sin(t) * self.along - np.cos(t) * self.under)

    def radial(self, angle):
        return np.cos(angle) * self.side + np.sin(angle) * self.back

    def angle(self, p, origin):
        rel = p - origin
        return np.arctan2(rel @ self.back, rel @ self.side)

    def blend(self, p):
        return smoothstep(-0.055, 0.065, (p - self.elbow) @ self.fore)

    def matrices(self, p):
        w = self.blend(p)[:, None, None]
        return self.moves['upperarm'] * (1 - w) + self.moves['forearm'] * w

    def posed(self, p):
        m = self.matrices(p)
        return np.einsum('nij,nj->ni', m[:, :3, :3], p) + m[:, :3, 3]


def sleeve_path(arm, s):
    up = unit(arm.elbow - arm.shoulder)
    bend = smoothstep(-0.04, 0.04, s)[:, None]
    direction = unit(up * (1 - bend) + arm.fore * bend)
    start = arm.elbow - up * 0.15
    steps = np.r_[0, np.diff(s)]
    first = s[0] + 0.15
    return start + up * first + np.cumsum(direction * steps[:, None], axis=0), direction


def sleeve_rings(arm, s, radius, n):
    path, direction = sleeve_path(arm, s)
    out = []
    for p, d, r in zip(path, direction, radius):
        e1 = unit(arm.side - d * (arm.side @ d))
        out.append(ring(p, e1, np.cross(d, e1), superellipse(n, r, r * 0.93)))
    return out
