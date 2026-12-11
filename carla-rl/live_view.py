"""Live chase-camera view of the hero car in a browser (GPU nodes only: with -nullrhi CARLA
renders nothing). Attaches an RGB camera 6 m behind and 3 m above the hero (or a fixed camera
at a spawn point if there is no hero) and serves the frames as an MJPEG stream on port 8080:
open http://<node>:8080/ through an SSH tunnel. Started by start_all.sh; stops on Ctrl+C."""
import io
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import carla
from PIL import Image

from hero import find_hero

PORT = 8080
WIDTH, HEIGHT, FOV = 800, 600, 90
FRAME_INTERVAL_S = 0.1   # camera tick and stream rate (10 fps)
JPEG_QUALITY = 75

PAGE = b"""<!DOCTYPE html>
<html>
<head><title>CARLA Live View</title>
<style>
body {background:#111;color:white;text-align:center;font-family:Arial}
img {width:90%;max-width:1000px}
</style></head>
<body>
<h2>CARLA Live Camera</h2>
<img src="/stream">
</body></html>"""


class FrameBuffer:
    """The latest camera frame as JPEG bytes, shared between the camera thread and the server."""

    def __init__(self):
        self._jpeg = None
        self._lock = threading.Lock()

    def put(self, image):
        # The raw frame is BGRA; Pillow converts it to JPEG for the browser.
        """Camera callback: converts the BGRA frame to JPEG and keeps it as the latest one."""
        img = Image.frombytes("RGBA", (image.width, image.height),
                              bytes(image.raw_data), "raw", "BGRA").convert("RGB")
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=JPEG_QUALITY)
        with self._lock:
            self._jpeg = out.getvalue()

    def get(self):
        """The latest frame as JPEG bytes (None before the first one)."""
        with self._lock:
            return self._jpeg


def attach_camera(world):
    """An RGB camera behind the hero car, or at the first spawn point if there is no hero."""
    bp = world.get_blueprint_library().find("sensor.camera.rgb")
    bp.set_attribute("image_size_x", str(WIDTH))
    bp.set_attribute("image_size_y", str(HEIGHT))
    bp.set_attribute("sensor_tick", str(FRAME_INTERVAL_S))
    bp.set_attribute("fov", str(FOV))
    try:
        vehicle = find_hero(world)
    except RuntimeError:
        vehicle = None
    if vehicle is not None:
        camera = world.spawn_actor(bp, carla.Transform(carla.Location(x=-6, z=3)), attach_to=vehicle)
        print("Camera attached to vehicle:", vehicle.id)
    else:
        spawn = world.get_map().get_spawn_points()[0]
        spawn.location.z += 3
        camera = world.spawn_actor(bp, spawn)
        print("No vehicle found; using fixed camera")
    return camera


def make_handler(frames, running):
    """HTTP handler: "/" is the page, "/stream" the MJPEG stream of `frames`."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            """Serves the page at / and the MJPEG stream at /stream; 404 otherwise."""
            if self.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(PAGE)))
                self.end_headers()
                self.wfile.write(PAGE)
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while running.is_set():
                        frame = frames.get()
                        if frame:
                            self.wfile.write(b"--frame\r\n")
                            self.wfile.write(b"Content-Type: image/jpeg\r\n")
                            self.wfile.write(f"Content-Length: {len(frame)}\r\n\r\n".encode())
                            self.wfile.write(frame + b"\r\n")
                            self.wfile.flush()
                        time.sleep(FRAME_INTERVAL_S)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(404)

        def log_message(self, *args):
            """No log line per request."""
            pass  # no per-request log lines

    return Handler


def main():
    # start_all.sh stops this with SIGTERM: exit normally so the camera is destroyed below.
    """Attaches the camera and serves the live view on PORT until stopped (Ctrl+C or SIGTERM)."""
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(20.0)
    world = client.get_world()
    frames = FrameBuffer()
    running = threading.Event()
    running.set()
    camera = attach_camera(world)
    camera.listen(frames.put)
    server = ThreadingHTTPServer(("0.0.0.0", PORT), make_handler(frames, running))
    try:
        print(f"Live view server running on port {PORT}")
        server.serve_forever()
    finally:
        running.clear()
        server.server_close()
        camera.stop()
        camera.destroy()


if __name__ == "__main__":
    main()
