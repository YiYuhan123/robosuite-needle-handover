"""
dVRK-style ForceP2 surgical forceps gripper.

The MJCF is generated from the TacEx USD by
``scripts/build_forcep2_gripper.py``.  The tool replaces the Panda hand as a
rigid 0.59 m shaft with two actuated jaws; ``rod_joint`` and ``wrist_joint``
are welded in the generated XML.  The single gripper command follows the
Panda convention: -1 = fully open, +1 = fully closed.
"""

import numpy as np

from robosuite.models.grippers.gripper_model import GripperModel
from robosuite.utils.mjcf_utils import xml_path_completion


class Forcep2GripperBase(GripperModel):
    """
    ForceP2 surgical forceps (two actuated jaws).

    Args:
        idn (int or str): Number or some other unique identification string for this gripper instance
    """

    def __init__(self, idn=0):
        super().__init__(xml_path_completion("grippers/forcep2_gripper.xml"), idn=idn)

    def format_action(self, action):
        return action

    @property
    def init_qpos(self):
        # jaw1 opens negative, jaw2 positive (see forcep2_gripper.xml)
        return np.array([-0.45, 0.45])

    @property
    def _important_geoms(self):
        return {
            "left_finger": ["jaw1_pad"],
            "right_finger": ["jaw2_pad"],
            "left_fingerpad": ["jaw1_pad"],
            "right_fingerpad": ["jaw2_pad"],
        }


class Forcep2Gripper(Forcep2GripperBase):
    """
    Modifies Forcep2GripperBase to only take one action.

    The two jaw actuators have mirrored ctrl ranges, so the incremental command
    is mirrored as well.  -1 opens both jaws, +1 closes them, matching
    ``PandaGripper`` and the existing needle-handover demos.
    """

    def format_action(self, action):
        """
        Maps continuous action into binary output
        -1 => open, 1 => closed

        Args:
            action (np.array): gripper-specific action

        Raises:
            AssertionError: [Invalid action dimension size]
        """
        assert len(action) == self.dof
        self.current_action = np.clip(
            self.current_action + np.array([1.0, -1.0]) * self.speed * np.sign(action), -1.0, 1.0
        )
        return self.current_action

    @property
    def speed(self):
        return 0.08

    @property
    def dof(self):
        return 1
