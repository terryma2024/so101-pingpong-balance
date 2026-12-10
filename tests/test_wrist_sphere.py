import unittest

import cv2
import numpy as np

from perception.wrist_sphere import sphere_pixels, project_features


class WristSphereTests(unittest.TestCase):
    def test_ball_arc_visible_where_a_darker_hand_joins_the_orange_mask(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        for i in range(5):
            cv2.line(frame, (377 + 8*i, 198 - 4*i), (374 + 25*i, 345 - 3*i),
                     (19, 76, 128), 9)
        cv2.circle(frame, (360, 190), 59, (19, 134, 242), -1)
        frame[:, :319] = 145
        detection = np.array([371/320 - 1, 188/240 - 1, 1.2, 1.])
        np.testing.assert_allclose(sphere_pixels(frame, detection), [360, 190, 59], atol=1.5)

    def test_recovers_ball_center_from_arc_with_gripper_covering_left_edge(self):
        frame = np.zeros((480,640,3),np.uint8)
        cv2.circle(frame,(358,213),55,(20,130,242),-1)
        frame[:,:328]=145
        circle=sphere_pixels(frame,np.array([.14,-.11,1.03,1.]))
        np.testing.assert_allclose(circle,[358,213,55],atol=1.5)
        self.assertEqual(project_features(circle).shape,(3,))
        self.assertTrue(np.isnan(sphere_pixels(frame,np.zeros(4))).all())

    def test_brief_visible_centroid_tracks_from_last_circle_and_expires(self):
        from perception.wrist_sphere import SpherePosition
        tracker=SpherePosition()
        point=np.array([12.,-4.])
        xy=np.array([6.,4.])
        det=np.array([.1,-.3,1.08,1.])
        np.testing.assert_equal(tracker.update(point,xy,det,1.),point)
        np.testing.assert_allclose(tracker.update(None,xy+[1.,2.],det,1.3),point+[1.,2.])
        self.assertTrue(np.isnan(tracker.update(None,xy+[18.,0.],det,1.33)).all())
        self.assertTrue(np.isnan(tracker.update(None,xy,np.zeros(4),1.35)).all())
        self.assertTrue(np.isnan(tracker.update(None,xy,det,1.6)).all())
