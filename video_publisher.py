import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import sys
import os

class VideoPublisher(Node):
    def __init__(self, video_path):
        super().__init__('video_publisher')
        self.publisher_ = self.create_publisher(Image, '/camera/image_raw', 10)
        self.bridge = CvBridge()

        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            self.get_logger().error(f"❌ Failed to open video file: {video_path}")
            rclpy.shutdown()
            return

        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.frame_delay = 1.0 / self.fps if self.fps > 0 else 1.0 / 30  # fallback
        self.get_logger().info(f'🎥 Video opened: {video_path} ({self.fps:.2f} FPS)')

        self.timer = self.create_timer(self.frame_delay, self.timer_callback)

    def timer_callback(self):
        ret, frame = self.cap.read()
        if not ret:
            self.get_logger().info("✅ End of video file.")
            rclpy.shutdown()
            return

        msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'camera'
        self.publisher_.publish(msg)

def main(args=None):
    rclpy.init(args=args)

    # ⛔ 경로 인자가 없으면 종료
    if len(sys.argv) < 2:
        print("Usage: python3 video_publisher.py /path/to/video.mp4")
        return

    video_path = sys.argv[1]

    if not os.path.exists(video_path):
        print(f"Error: file '{video_path}' does not exist.")
        return

    video_publisher = VideoPublisher(video_path)
    rclpy.spin(video_publisher)
    video_publisher.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
