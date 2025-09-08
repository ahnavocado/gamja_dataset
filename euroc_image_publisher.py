#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from builtin_interfaces.msg import Time as RosTime
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import Header
import numpy as np
import cv2
import yaml


# ---------------------- QoS ----------------------
def make_qos(reliability: str = "reliable", depth: int = 10) -> QoSProfile:
    rel = QoSReliabilityPolicy.RELIABLE if reliability.lower() == "reliable" \
          else QoSReliabilityPolicy.BEST_EFFORT
    return QoSProfile(
        reliability=rel,
        history=QoSHistoryPolicy.KEEP_LAST,
        depth=depth,
    )


# ----------------- sensor.yaml 파서 -----------------
def to_float_list(arr, expected_len=None, default=None):
    """
    Kalibr: {"data":[...]} 형태 또는 일반 리스트 모두 수용
    """
    if arr is None:
        return [] if default is None else list(default)
    if isinstance(arr, dict) and "data" in arr:
        arr = arr["data"]
    arr = list(arr)
    try:
        arr = [float(x) for x in arr]
    except Exception:
        arr = [] if default is None else list(default)
    if expected_len is not None and len(arr) != expected_len:
        arr = [] if default is None else list(default)
    return arr


def read_sensor_yaml(sensor_yaml: Path, fallback_w: int = 0, fallback_h: int = 0):
    """
    EuRoC 기본 스타일(intrinsics, distortion_coefficients, image_width/height)
    Kalibr 스타일(camera_matrix/projection_matrix/rectification_matrix 등) 모두 수용
    """
    if not sensor_yaml.exists():
        return None
    with open(sensor_yaml, "r") as f:
        data = yaml.safe_load(f)

    ci = CameraInfo()

    # 해상도
    w = data.get("image_width", None)
    h = data.get("image_height", None)
    if (w is None or h is None) and isinstance(data.get("resolution", None), (list, tuple)):
        res = data["resolution"]
        if len(res) >= 2:
            w, h = res[0], res[1]
    ci.width = int(w if w is not None else fallback_w)
    ci.height = int(h if h is not None else fallback_h)

    # 왜곡 모델
    dm = str(data.get("distortion_model", "plumb_bob")).lower()
    if dm in ["radtan", "plumb_bob"]:
        ci.distortion_model = "plumb_bob"
    elif dm in ["equidistant", "fisheye"]:
        # ROS 표준상 fisheye는 별도 처리하는 경우가 있으나, 일단 plumb_bob로 통일
        ci.distortion_model = "plumb_bob"
    else:
        ci.distortion_model = "plumb_bob"

    # 우선 intrinsics = [fx, fy, cx, cy] 우선 사용
    intr = to_float_list(data.get("intrinsics", None), expected_len=4, default=None)
    if intr and len(intr) == 4:
        fx, fy, cx, cy = intr
        K = [fx, 0.0, cx,
             0.0, fy, cy,
             0.0, 0.0, 1.0]
        P = [fx, 0.0, cx, 0.0,
             0.0, fy, cy, 0.0,
             0.0, 0.0, 1.0, 0.0]
    else:
        # Kalibr matrix 스타일
        K = to_float_list(data.get("camera_matrix", None), expected_len=9,
                          default=[1.0,0.0,0.0, 0.0,1.0,0.0, 0.0,0.0,1.0])
        P = to_float_list(data.get("projection_matrix", None), expected_len=12,
                          default=[K[0],0.0,K[2],0.0,
                                   0.0,K[4],K[5],0.0,
                                   0.0,0.0,1.0,0.0])
        if K == [1.0,0.0,0.0, 0.0,1.0,0.0, 0.0,0.0,1.0] and ci.width and ci.height:
            # 기본값일 때는 대략적인 K 재구성
            cx = (ci.width - 1) * 0.5
            cy = (ci.height - 1) * 0.5
            fx = fy = max(ci.width, ci.height)
            K = [fx,0.0,cx, 0.0,fy,cy, 0.0,0.0,1.0]
            P = [fx,0.0,cx,0.0,
                 0.0,fy,cy,0.0,
                 0.0,0.0,1.0,0.0]

    D = to_float_list(data.get("distortion_coefficients", None), default=[])

    ci.d = D
    ci.k = [float(x) for x in K][:9] + [0.0] * (9 - len(K))
    ci.r = [1.0,0.0,0.0, 0.0,1.0,0.0, 0.0,0.0,1.0]
    ci.p = [float(x) for x in P][:12] + [0.0] * (12 - len(P))

    return ci


# ----------------- 이미지 인덱스 로더 -----------------
def load_image_index(cam_dir: Path):
    data_csv = cam_dir / "data.csv"
    data_dir = cam_dir / "data"
    items = []
    if data_csv.exists():
        with open(data_csv, "r") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row or row[0].startswith("#"):
                    continue
                ts_ns = int(row[0])
                filename = row[1]
                items.append((ts_ns, filename))
    else:
        pngs = sorted(data_dir.glob("*.png"))
        for p in pngs:
            try:
                ts_ns = int(p.stem)
            except Exception:
                ts_ns = 0
            items.append((ts_ns, p.name))
    items.sort(key=lambda x: x[0])
    return items


# ------------- cv_bridge 없이 Image 메시지 생성 -------------
def np_to_image_msg(img: np.ndarray, header: Header) -> Image:
    msg = Image()
    msg.header = header
    msg.height, msg.width = int(img.shape[0]), int(img.shape[1])

    if img.ndim == 2:
        if img.dtype == np.uint8:
            msg.encoding = "mono8"
            msg.step = msg.width
        elif img.dtype == np.uint16:
            msg.encoding = "mono16"
            msg.step = msg.width * 2
        else:
            raise ValueError(f"Unsupported grayscale dtype: {img.dtype}")
    elif img.ndim == 3 and img.shape[2] == 3:
        if img.dtype != np.uint8:
            raise ValueError(f"Unsupported color dtype: {img.dtype}")
        msg.encoding = "bgr8"  # OpenCV 메모리는 BGR
        msg.step = msg.width * 3
    else:
        raise ValueError(f"Unsupported image shape: {img.shape}")

    msg.is_bigendian = 0
    msg.data = img.tobytes()
    return msg


# ------------------- 메인 노드 -------------------
class EuRoCImagePublisher(Node):
    def __init__(self, root: Path, cam: str, use_timestamps: bool, playback_rate: float,
                 loop: bool, topic_ns: str, frame_id: str,
                 qos_reliability: str = "reliable", qos_depth: int = 10):
        super().__init__("euroc_image_publisher")

        self.cam_dir = root / cam
        self.data_dir = self.cam_dir / "data"
        if not self.data_dir.exists():
            raise RuntimeError(f"{self.data_dir} 경로가 존재하지 않습니다.")

        self.items = load_image_index(self.cam_dir)
        if not self.items:
            raise RuntimeError(f"{self.data_dir} 에 이미지가 없습니다.")

        # QoS
        qos = make_qos(qos_reliability, qos_depth)
        self.pub_img = self.create_publisher(Image, f"{topic_ns}/image_raw", qos)
        self.pub_info = self.create_publisher(CameraInfo, f"{topic_ns}/camera_info", qos)

        # 첫 프레임으로 해상도 fallback
        first_img = cv2.imread(str(self.data_dir / self.items[0][1]), cv2.IMREAD_UNCHANGED)
        h0, w0 = (first_img.shape[0], first_img.shape[1]) if first_img is not None else (0, 0)

        # CameraInfo
        sensor_yaml = self.cam_dir / "sensor.yaml"
        self.ci_template = read_sensor_yaml(sensor_yaml, fallback_w=w0, fallback_h=h0)
        if self.ci_template is None:
            self.get_logger().warn(f"sensor.yaml이 없어 CameraInfo를 기본값으로 보냅니다: {sensor_yaml}")

        # 재생 설정
        self.use_timestamps = use_timestamps
        self.playback_rate = max(playback_rate, 1e-6)
        self.loop = loop
        self.frame_id = frame_id

        self.idx = 0
        self._prev_monotonic = None
        self._timer = self.create_timer(0.0, self._tick)  # 최대한 빠른 주기

        self.get_logger().info(
            f"Publishing {len(self.items)} frames from {self.data_dir} to {topic_ns}/image_raw "
            f"(timestamps={'on' if use_timestamps else 'off'}, rate={playback_rate}x, loop={loop}, "
            f"qos={qos_reliability}, depth={qos_depth})"
        )

    def _tick(self):
        if self.idx >= len(self.items):
            if self.loop:
                self.idx = 0
                self._prev_monotonic = None
            else:
                self.get_logger().info("재생 종료")
                rclpy.shutdown()
                return

        ts_ns, fname = self.items[self.idx]
        img_path = self.data_dir / fname
        img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            self.get_logger().warn(f"이미지 로드 실패: {img_path}")
            self.idx += 1
            return

        # 타임스탬프 간격 재현(옵션)
        if self.use_timestamps and self.idx > 0:
            prev_ts = self.items[self.idx - 1][0]
            dt_ns_original = max(ts_ns - prev_ts, 0)
            dt_ns_scaled = int(dt_ns_original / self.playback_rate)
            target = (self._prev_monotonic or time.monotonic_ns()) + dt_ns_scaled
            while time.monotonic_ns() < target:
                time.sleep(0.0005)
            self._prev_monotonic = time.monotonic_ns()
        else:
            self._prev_monotonic = time.monotonic_ns()

        # 헤더
        header = Header()
        header.frame_id = self.frame_id
        if self.use_timestamps:
            sec = ts_ns // 1_000_000_000
            nsec = ts_ns % 1_000_000_000
            header.stamp = RosTime(sec=int(sec), nanosec=int(nsec))
        else:
            header.stamp = self.get_clock().now().to_msg()

        # 이미지 메시지
        try:
            img_msg = np_to_image_msg(img, header)
        except Exception as e:
            self.get_logger().error(f"이미지 변환 실패: {e}")
            self.idx += 1
            return

        # CameraInfo (구독자가 있을 때만 퍼블리시해도 됨)
        if self.ci_template is not None and self.pub_info.get_subscription_count() > 0:
            ci = CameraInfo()
            ci.width  = self.ci_template.width or img.shape[1]
            ci.height = self.ci_template.height or img.shape[0]
            ci.distortion_model = self.ci_template.distortion_model
            ci.d = list(self.ci_template.d)
            ci.k = list(self.ci_template.k)
            ci.r = list(self.ci_template.r)
            ci.p = list(self.ci_template.p)
            ci.header = header
            self.pub_info.publish(ci)

        # 이미지 퍼블리시
        self.pub_img.publish(img_msg)
        self.idx += 1


# ----------------------- main -----------------------
def main():
    parser = argparse.ArgumentParser(description="Publish EuRoC images to /camera/image_raw")
    parser.add_argument("--root", type=str, required=True,
                        help="EuRoC 시퀀스의 mav0 경로 (예: /path/EuRoC_MH_01_easy/mav0)")
    parser.add_argument("--cam", type=str, default="cam0", choices=["cam0", "cam1"])
    parser.add_argument("--topic-ns", type=str, default="/camera")
    parser.add_argument("--frame-id", type=str, default="cam0")
    parser.add_argument("--use-timestamps", action="store_true")
    parser.add_argument("--playback-rate", type=float, default=1.0)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--qos-reliability", type=str, default="reliable",
                        choices=["reliable", "best_effort"],
                        help="퍼블리셔 QoS Reliability (기본: reliable)")
    parser.add_argument("--qos-depth", type=int, default=10,
                        help="QoS history depth (기본: 10)")

    args = parser.parse_args()

    rclpy.init()
    node = EuRoCImagePublisher(
        root=Path(args.root),
        cam=args.cam,
        use_timestamps=args.use_timestamps,
        playback_rate=args.playback_rate,
        loop=args.loop,
        topic_ns=args.topic_ns,
        frame_id=args.frame_id,
        qos_reliability=args.qos_reliability,
        qos_depth=args.qos_depth
    )
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

