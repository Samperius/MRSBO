#Adapted from the code of Zi Wang: https://github.com/zi-w/Max-value-Entropy-Search
import torch
from src.test_functions.push_world import *

import torch
import numpy as np

class RobotPushing:
    def __init__(self, dims=3):
        self.dims = dims
        self.gpos = (10 * torch.rand(2) - 5)

    def evaluate(self, x):
        """
        x = [rx, ry, simu_steps]
        """
        x = x.flatten().detach()

        rx = x[0].item()
        ry = x[1].item()
        simu_steps = x[2].item()

        gx = self.gpos[0].item()
        gy = self.gpos[1].item()

        if self.dims == 3:
            ret = self.robot_pushing_3D(rx, ry, simu_steps, gx, gy)
        elif self.dims == 4:
            angle = x[3].item()
            ret = self.robot_pushing_4D(rx, ry, simu_steps, gx, gy, angle)

        return 5-torch.tensor(ret)

    def robot_pushing_3D(self, rx, ry, simu_steps, gx, gy):
        rx = float(rx)+1e-6
        ry = float(ry)+1e-6
        gx = float(gx)
        gy = float(gy)

        simu_steps = int(simu_steps * 10)

        # physics world
        world = b2WorldInterface(False)

        oshape = 'circle'
        osize = 1
        ofriction = 0.01
        odensity = 0.05
        bfriction = 0.01
        hand_shape = 'rectangle'
        hand_size = (0.3, 1)

        thing, base = make_thing(
            500, 500, world,
            oshape, osize, ofriction, odensity,
            bfriction, (0, 0)
        )

        init_angle = np.arctan2(ry, rx)

        robot = end_effector(
            world,
            (rx, ry),
            base,
            init_angle,
            hand_shape,
            hand_size
        )

        final_pos = simu_push(world, thing, robot, base, simu_steps)
        return np.linalg.norm(np.array([gx, gy]) - final_pos)

    def robot_pushing_4D(self, rx, ry, simu_steps, gx, gy, angle):
        rx = float(rx)
        ry = float(ry)
        gx = float(gx)
        gy = float(gy)
        init_angle = float(angle)
        simu_steps = int(float(simu_steps) * 10)
        # Set the parameter to True if need gui
        world = b2WorldInterface(False)
        oshape, osize, ofriction, odensity, bfriction, hand_shape, hand_size  = 'circle', 1, 0.01, 0.05, 0.01, 'rectangle', (0.3,1) 
        thing,base = make_thing(500, 500, world, oshape, osize, ofriction, odensity, bfriction, (0,0))
        xvel = -rx
        yvel = -ry
        regu = np.linalg.norm([xvel,yvel])
        xvel = xvel / regu * 10
        yvel = yvel / regu * 10
        robot = end_effector(world, (rx,ry), base, init_angle, hand_shape, hand_size)
        final_pos = simu_push2(world, thing, robot, base, xvel, yvel, simu_steps)
        return np.linalg.norm(np.array([gx, gy]) - final_pos)
