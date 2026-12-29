"""离线点动、接触记录、视觉基准和目标高度检查。"""

import threading
import unittest
from dataclasses import replace
from unittest.mock import Mock
import numpy as np

from calibration.contact import jog, contact_record, empty_table, visual_tip
from robot.robot_controller import Robot
from planner import route, validate, Step
from tests.test_system import frame, setup, ORIGINAL, scene
from tests.test_guidance import idle
from vision.coordinate import pose


def arm():
    r = Mock(active=False, abort=threading.Event())
    r.m = pose([10, 15, 130, 180, 0, 8])
    r.output.return_value = False
    r.current.side_effect = lambda: r.m
    r.fb.state.side_effect = lambda: replace(idle(), flange=r.m)
    r.guard.side_effect = lambda *_: r.fb.state()
    r.check.side_effect = lambda path: [(path[0], np.zeros(6), np.ones(6) * 0.01)]
    r.move.side_effect = lambda item, **k: setattr(r, "m", item[0].m)
    return r


class Contact(unittest.TestCase):
    def test_single_axis(self):
        c = setup()
        for i, a in enumerate("XYZ"):
            for mm in (-0.1, 0.1, 1, 5):
                r = arm()
                expected = r.m.copy()
                expected[i, 3] += mm
                result = jog(r, c, a, mm)
                np.testing.assert_allclose(result, expected)
                r.move.assert_called_once()
                self.assertEqual(
                    r.move.call_args.kwargs["speed_limit"], 1 if a == "Z" and mm < 0 else 3
                )
                self.assertTrue(r.move.call_args.args[0][0].slow)

    def test_commands(self):
        r = arm()
        r.cfg = setup()
        step = Step("点动", r.m, slow=True)
        Robot.move(r, (step, np.zeros(6), np.zeros(6)), speed_limit=1)
        (cmd,) = r.queued.call_args.args
        self.assertIn("MovL(", cmd)
        self.assertIn("speed=1,cp=0", cmd)

    def test_jog_rejections(self):
        c = setup()
        for reason in ("axis", "step", "angle", "vacuum", "unreachable", "abort", "jump", "drift"):
            r = arm()
            if reason == "angle":
                r.m = pose([0, 0, 130, 179, 0, 0])
            if reason == "vacuum":
                r.output.return_value = True
            if reason == "unreachable":
                r.check.side_effect = RuntimeError("不可达")
            if reason == "abort":
                r.guard.side_effect = RuntimeError("已停止")
            if reason == "jump":
                r.check.side_effect = lambda path: [(path[0], np.ones(6) * 5, np.zeros(6))]
            if reason == "drift":
                r.current.side_effect = [r.m, pose([10, 15, 129, 180, 0, 8])]
            with self.subTest(reason=reason), self.assertRaises(RuntimeError):
                jog(r, c, "W" if reason == "axis" else "Z", -5 if reason == "step" else -0.1)
            r.start.assert_not_called()
            r.move.assert_not_called()

    def test_contact_floor(self):
        r = arm()
        c = setup()
        c.update(contact_record(r.m, np.zeros(6)))
        for a in ("X", "Y", "Z"):
            with self.assertRaises(RuntimeError):
                jog(r, c, a, -0.1)
        r.move.assert_not_called()
        jog(r, c, "Z", 5)
        jog(r, c, "X", 0.5)

    def test_visual_plane_and_motion(self):
        c = setup()
        obs = np.asarray(c["observe"])
        c.update(contact_record(arm().m, np.zeros(6)))
        c.update(observe=obs.tolist(), observe_q=[0] * 6, compression=0.5)
        with self.assertRaises(RuntimeError):
            validate(c)
        f = frame([])
        f.z -= 3
        c.update(empty_table(f, obs, c))
        self.assertAlmostEqual(c["table_z"], 3)
        validate(c)
        base, src, _ = scene(ORIGINAL).blocks
        src = replace(src, top=43)
        for layer in (1, 2):
            path = route(replace(base, layer=layer, top=3 + layer * 40), src, c)
            self.assertAlmostEqual(path[2].m[2, 3], 169.5)
            self.assertAlmostEqual(path[8].m[2, 3], 169.5 + 40 * layer)
            np.testing.assert_allclose(path[8].m[:2, 3], base.xy)
            self.assertAlmostEqual(visual_tip(path[3].m, c)[2], 62.5)
        f.z[:] = 0
        with self.assertRaises(RuntimeError):
            empty_table(f, obs, c)
        c["contact_flange_z"] -= 1
        with self.assertRaises(RuntimeError):
            validate(c)
