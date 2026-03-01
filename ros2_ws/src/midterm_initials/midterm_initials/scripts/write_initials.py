#!/usr/bin/env python3
"""
Midterm Project: Write initials "AT" using Kinova Gen3 Lite arm.
Uses Cartesian path planning with a visible marker trail.
"""
import time
import threading
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from geometry_msgs.msg import Pose, Point
from visualization_msgs.msg import Marker
from std_msgs.msg import ColorRGBA

from pymoveit2 import MoveIt2


def make_pose(x, y, z, qx, qy, qz, qw) -> Pose:
    p = Pose()
    p.position.x, p.position.y, p.position.z = x, y, z
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = qx, qy, qz, qw
    return p


class WriteInitialsNode(Node):
    def __init__(self):
        super().__init__("write_initials_node")

        self.moveit2 = MoveIt2(
            node=self,
            joint_names=[
                "joint_1", "joint_2", "joint_3",
                "joint_4", "joint_5", "joint_6",
            ],
            base_link_name="base_link",
            end_effector_name="end_effector_link",
            group_name="arm",
        )

        self.moveit2.max_velocity = 0.3
        self.moveit2.max_acceleration = 0.3

        self.marker_pub = self.create_publisher(Marker, "/initials_trail", 10)
        self.marker_id = 0

        self.orientation = (-0.7071, 0.7071, 0.0, 0.0)

        self.write_z = 0.12
        self.transit_z = 0.30

        self.j_retract = [0.0, -1.0, 1.2, 0.0, 1.0, 0.0]

        # Letter "A" centered around y = 0.07 (robot's left = viewer's left)
        self.letter_A = [
            [(0.36, 0.03), (0.44, 0.07)],     # left leg
            [(0.44, 0.07), (0.36, 0.11)],      # right leg
            [(0.40, 0.045), (0.40, 0.095)],    # crossbar
        ]

        # Letter "T" centered around y = -0.07 (robot's right = viewer's right)
        self.letter_T = [
            [(0.44, -0.11), (0.44, -0.03)],   # horizontal bar
            [(0.44, -0.07), (0.36, -0.07)],    # vertical bar
        ]

    def publish_line(self, x1, y1, x2, y2, r=1.0, g=0.0, b=0.0):
        marker = Marker()
        marker.header.frame_id = "base_link"
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "initials"
        marker.id = self.marker_id
        self.marker_id += 1
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.scale.x = 0.008
        marker.color = ColorRGBA(r=r, g=g, b=b, a=1.0)
        marker.lifetime.sec = 0
        marker.pose.orientation.w = 1.0
        marker.points.append(Point(x=x1, y=y1, z=self.write_z))
        marker.points.append(Point(x=x2, y=y2, z=self.write_z))
        self.marker_pub.publish(marker)

    def move_to_pose(self, pose: Pose, cartesian: bool = False) -> bool:
        traj = self.moveit2.plan(
            pose=pose,
            cartesian=cartesian,
            max_step=0.005,
            cartesian_fraction_threshold=0.85 if cartesian else None,
        )
        if traj is None:
            self.get_logger().error("Planning failed.")
            return False
        self.moveit2.execute(traj)
        self.moveit2.wait_until_executed()
        return True

    def move_to_joints(self, joint_positions):
        self.moveit2.move_to_configuration(joint_positions=joint_positions)
        self.moveit2.wait_until_executed()

    def draw_stroke(self, start, end, color=(1.0, 0.0, 0.0), num_waypoints=8):
        sx, sy = start
        ex, ey = end

        self.get_logger().info(f"  Stroke: ({sx:.3f},{sy:.3f}) -> ({ex:.3f},{ey:.3f})")

        self.move_to_pose(
            make_pose(sx, sy, self.transit_z, *self.orientation),
            cartesian=False,
        )
        time.sleep(0.3)

        self.move_to_pose(
            make_pose(sx, sy, self.write_z, *self.orientation),
            cartesian=True,
        )
        time.sleep(0.3)

        prev_x, prev_y = sx, sy
        for i in range(1, num_waypoints + 1):
            t = i / num_waypoints
            ix = sx + t * (ex - sx)
            iy = sy + t * (ey - sy)
            pose = make_pose(ix, iy, self.write_z, *self.orientation)
            self.move_to_pose(pose, cartesian=True)
            self.publish_line(prev_x, prev_y, ix, iy, *color)
            prev_x, prev_y = ix, iy

        time.sleep(0.3)

        self.move_to_pose(
            make_pose(ex, ey, self.transit_z, *self.orientation),
            cartesian=True,
        )
        time.sleep(0.3)

    def draw_letter(self, name, strokes, color=(1.0, 0.0, 0.0)):
        self.get_logger().info(f"Drawing letter: {name}")
        for i, stroke in enumerate(strokes):
            self.get_logger().info(f"  Stroke {i+1}/{len(strokes)}")
            self.draw_stroke(stroke[0], stroke[1], color=color)

    def run(self):
        self.get_logger().info("Writing initials: A T")

        for _ in range(50):
            ps = self.moveit2.compute_fk()
            if ps is not None:
                break
            time.sleep(0.1)
        time.sleep(2.0)

        self.get_logger().info("Moving to retract position...")
        self.move_to_joints(self.j_retract)
        time.sleep(1.0)

        self.draw_letter("A", self.letter_A, color=(1.0, 0.0, 0.0))
        self.draw_letter("T", self.letter_T, color=(0.0, 0.0, 1.0))

        self.get_logger().info("Returning to retract...")
        self.move_to_joints(self.j_retract)

        self.get_logger().info("Done writing initials!")
        time.sleep(5.0)


def main(args=None):
    rclpy.init(args=args)
    node = WriteInitialsNode()

    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    node.run()

    time.sleep(1.0)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
