"""Small CPU-only perspective scene for testing room-scale movement without a renderer."""

import math

import cv2
import numpy as np

from robot.mujoco_sim import MujocoController
from .quality import SIZE


class PracticeRoom:
    _path_to = MujocoController._path_to
    place = MujocoController.place
    _axes = MujocoController._axes
    x = z = yaw = horizon = 0.
    objects = [dict(type="Toaster", pos=np.array([0, 2.2, 1.05]))]

    def __init__(self):
        self.floor = {(x, z) for x in range(-21, 22) for z in range(-21, 16)}
        self.camera = self
        self.geometry = self._room()

    def _free_cells(self):
        return self.floor

    def _clear(self, x, z):
        return True

    def _in_line(self, obj, eye):
        return True

    def _show(self):
        pass

    @staticmethod
    def _box(x, z, bottom, w, d, h, colour, angle=0):
        c, s = math.cos(angle), math.sin(angle)
        basis = np.array([[c,-s,0], [s,c,0], [0,0,1]])
        centre = np.array([x, z, bottom + h/2])
        half = np.array([w,d,h]) / 2
        for k, shade in enumerate((.72, .87, 1.)):
            for sign in (-1,1):
                corners = np.roll([[sign, a, b] for a,b in [(-1,-1),(-1,1),(1,1),(1,-1)]], k, axis=1)
                yield centre + (corners * half) @ basis, sign*basis[k], tuple(int(v*shade) for v in colour)

    @staticmethod
    def _pack(faces):
        points, normals, colours = zip(*faces)
        return np.array(points), np.array(normals), colours

    def _room(self):
        faces = []
        for i in range(-5,5):
            for j in range(-5,5):
                x,z = i/2,j/2
                faces.append(([(x,z,0),(x+.5,z,0),(x+.5,z+.5,0),(x,z+.5,0)], (0,0,1),
                              (175,155,136) if (i+j)%2 else (195,176,158)))
        for x in np.arange(-2.25, 2.5, .5):
            faces.extend(self._box(x, 2.2, 0, .49, .59, .9, (78,125,131)))
            faces.extend(self._box(x, 1.89, .74, .17, .04, .03, (232,201,132)))
            faces.extend(self._box(x, 2.32, 1.55, .49, .36, .79, (239,241,227)))
        faces.extend(self._box(0,2.18,.9,5,.68,.05,(245,238,219)))
        faces.extend(self._box(0,2.2,.95,.32,.21,.23,(93,97,111)))
        return self._pack(faces)

    def _body(self):
        at = self.x, self.z, self.yaw
        if getattr(self,"_at",None) != at:
            x,z,a = self.x,self.z,math.radians(self.yaw)
            dark,light,accent = (39,53,69),(241,245,249),(42,228,185)
            faces = list(self._box(x,z,0,.36,.36,.18,dark,a))
            faces.extend(self._box(x,z,.18,.34,.34,.04,accent,a))
            faces.extend(self._box(x,z,.22,.12,.1,1.22,light,a))
            faces.extend(self._box(x,z,1.44,.36,.21,.18,dark,a))
            for dx in (-.095,.095):
                faces.extend(self._box(x+dx*math.cos(a)+.11*math.sin(a), z-dx*math.sin(a)+.11*math.cos(a),
                                       1.5,.065,.025,.065,accent,a))
            self._at, self._mesh = at, self._pack(faces)
        return self._mesh

    def rgb(self, pos, forward, up, scale=1., size=SIZE):
        pic = np.empty((size,size,3), np.uint8)
        cv2.rectangle(pic,(0,0),(size-1,size-1),(202,218,226),-1)
        rotation = np.array([np.cross(forward, up), -np.asarray(up), forward])
        half = size/2
        for points,normals,colours in (self.geometry, self._body()):
            # Project and cull a whole mesh at once. Only near-plane crossings need clipping.
            visible = np.flatnonzero(np.einsum('ij,ij->i',pos-points[:,0],normals) > 0)
            camera = (points[visible] - pos) @ rotation.T
            z = camera[:,:,2]
            mask = (z.max(axis=1) >= .03)
            for axis in (0,1):
                mask &= (camera[:,:,axis] >= -z*scale).any(axis=1) & (camera[:,:,axis] <= z*scale).any(axis=1)
            coords = (half + half/scale*camera[:,:,:2]/np.maximum(.03,z[:,:,None])).astype(np.int32)
            order = np.flatnonzero(mask)
            if hasattr(self,"mesh"):
                order = order[np.argsort(z[order].mean(axis=1))[::-1]]
            for k in order:
                pixels = coords[k]
                if z[k].min() < .03:
                    clipped = []
                    for i,end in enumerate(camera[k]):
                        start = camera[k,i-1]
                        if (start[2]<.03) != (end[2]<.03):
                            clipped.append(start + (end-start)*(.03-start[2])/(end[2]-start[2]))
                        if end[2]>=.03:
                            clipped.append(end)
                    poly = np.array(clipped)
                    pixels = (half + half/scale*poly[:,:2]/poly[:,2:]).astype(np.int32)
                cv2.fillConvexPoly(pic,pixels,colours[visible[k]],lineType=cv2.LINE_AA)
        return pic
