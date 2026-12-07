"""Compare against the actual local launch and compiled original C++ functions."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import tkinter as tk
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from PIL import Image

from simulator.config import load_config as _load_config
from simulator.controller import SetpointLimiter, VisualPNG
from simulator.engine import iter_simulation, simulate
from simulator.geometry import Observation, R_C2B, rotation
from simulator.rendering import Camera
from simulator.ros_source import parameter_audit


def load_config(path=None, overrides=()):
    """These regression cases exercise the preserved original PNG path."""
    args = {} if path is None else {"path": path}
    return _load_config(**args, overrides=["controller.method=png", "source.sync_camera_resolution=true", *overrides])


def original_function(text, name):
    start = text.index(f"void VisionPNG::{name}()")
    brace = text.index("{", start)
    depth = 1
    end = brace+1
    while depth:
        if text[end] == "{":
            depth += 1
        elif text[end] == "}":
            depth -= 1
        end += 1
    return text[start:end]


class LaunchParity(unittest.TestCase):
    def test_all_parameters_and_actual_timer_match_launch(self):
        c = load_config()
        self.assertTrue(parameter_audit(c)["identical"])
        self.assertEqual(c["simulation"]["guidance_period"], .025)
        self.assertEqual(c["simulation"]["control_period"], .005)
        self.assertEqual(c["observer"]["source_fps"], 30)
        self.assertEqual(c["observer"]["publish_rate"], 60)
        self.assertEqual(c["observer"]["coast_thresh"], 30)
        self.assertEqual(c["observer"]["lost_thresh"], 90)

    def test_tuning_is_explicitly_reported_as_nonidentical(self):
        c = load_config(overrides=["controller.kz=2"])
        audit = parameter_audit(c)
        self.assertFalse(audit["identical"])
        self.assertEqual([row["name"] for row in audit["differences"]], ["kz"])

    def test_saved_snapshot_does_not_depend_on_future_source_changes(self):
        c = load_config(overrides=["simulation.duration=1.0"])
        with tempfile.TemporaryDirectory() as tmp:
            a = simulate(c)
            a.save(tmp)
            snapshot = load_config(Path(tmp)/"config.yaml")
            self.assertFalse(snapshot["source"]["sync"])
            assert_allclose(a.data, simulate(snapshot).data, atol=0)
            audit = json.loads((Path(tmp)/"parameter_audit.json").read_text())
            self.assertTrue(audit["identical"])

    def test_gui_incremental_engine_is_identical_to_batch(self):
        c = load_config(overrides=["simulation.duration=1.0"])
        generator = iter_simulation(c)
        rows = []
        while True:
            try:
                _, row = next(generator)
                rows.append(row)
            except StopIteration as done:
                result = done.value
                break
        assert_allclose(rows, simulate(c).data, atol=0)
        assert_allclose(rows, result.data, atol=0)

    def test_renderer_uses_sensor_intrinsics_extrinsics(self):
        c = _load_config(overrides=["controller.method=png"])
        observer = c["observer"]
        self.assertEqual((observer["image_width"], observer["image_height"]), (1080, 1440))
        self.assertEqual([item["name"] for item in parameter_audit(c)["differences"]], ["image_width", "image_height"])
        attitude = (.1, -.2, .7)
        own = np.array([0., 0., -5.])
        target = own + rotation(*attitude) @ np.array([10., 1., -.5])
        from simulator.geometry import observe
        ob = observe(own, target, attitude, observer)
        camera = Camera(own, attitude, observer, (540, 720))
        assert_allclose(camera.project(target), [(540+ob.ex)/2, (720+ob.ey)/2], atol=1e-12)

    def test_live_layout_fills_portrait_view_and_scrolls_parameters(self):
        from simulator.live import LiveWindow
        try:
            root = tk.Tk()
        except tk.TclError:
            self.skipTest("No display")
        root.overrideredirect(True)
        with tempfile.TemporaryDirectory() as tmp:
            window = LiveWindow(_load_config(overrides=["controller.method=png"]), tmp, root=root)
            try:
                root.geometry("3200x1700")
                root.update()
                window.render()
                for name in window.parameters.tabs():
                    window.parameters.select(name)
                    root.update()
                    page = root.nametowidget(name)
                    self.assertEqual(page.canvas.yview(), (0.0, 1.0))
                width, height = window.photo_camera.width(), window.photo_camera.height()
                self.assertGreaterEqual(height, window.camera.winfo_height()-4)
                self.assertLessEqual(abs(width-height*0.75), 1)

                root.geometry("1100x680")
                window.parameters.select(0)
                root.update()
                page = root.nametowidget(window.parameters.select())
                entry = window.entry_widgets["target.speed"]
                self.assertTrue(entry.winfo_ismapped())
                self.assertGreaterEqual(entry.winfo_rooty(), page.canvas.winfo_rooty())
                self.assertLess(page.canvas.yview()[1], 1.0)
                page.canvas.event_generate("<Button-5>", x=10, y=10)
                root.update()
                self.assertGreater(page.canvas.yview()[0], 0.0)
                page.canvas.yview_moveto(1.0)
                root.update()
                entry = window.entry_widgets["target.velocity.2"]
                self.assertTrue(entry.winfo_ismapped())
                self.assertLessEqual(entry.winfo_rooty()+entry.winfo_height(),
                                     page.canvas.winfo_rooty()+page.canvas.winfo_height())

                path = window.save_images()
                with Image.open(path/"camera_view.png") as camera:
                    self.assertEqual(camera.size, (1080, 1440))
            finally:
                window.close()

    def test_stream_timeout_matches_source_transition(self):
        c = load_config(overrides=["observer.stream_stop_at=0.2", "simulation.duration=2.0"])
        r = simulate(c)
        searching = r.column("time_s")[r.column("phase") == 4]
        self.assertGreaterEqual(searching[0], .68)
        self.assertLessEqual(searching[0], .705)

    def test_lost_threshold_counts_republished_messages(self):
        c = load_config(overrides=["target.mode=constant_velocity", "target.speed=10",
                                   "controller.max_yaw_rate=0.01", "controller.max_yaw_accel=0.01",
                                   "simulation.duration=4.0"])
        r = simulate(c)
        lost = r.column("lost_frames")
        phases = r.column("phase")
        self.assertTrue(np.all(lost[phases == 2] < 30))
        self.assertTrue(np.all(lost[phases == 3] >= 30))
        self.assertTrue(np.all(lost[phases == 4] >= 90))

    def test_republished_frames_do_not_duplicate_guidance_updates(self):
        c = load_config(overrides=["simulation.duration=1.0"])
        original = VisualPNG.update
        seen = []
        def tracked(controller, observation):
            seen.append(observation)
            return original(controller, observation)
        with patch.object(VisualPNG, "update", tracked):
            simulate(c)
        self.assertEqual(len(seen), 31)  # source frames at 0/30 ... 30/30; not 41 or 61

    @unittest.skipUnless(shutil.which("g++") and Path("/usr/include/eigen3/Eigen/Core").exists(), "C++ compiler/Eigen unavailable")
    def test_compiled_original_png_and_limiter_match_python(self):
        c = load_config()
        root = Path(c["source"]["repository"])
        original = (root/"uav_vision_png/src/vision_png_control.cpp").read_text()
        funcs = original_function(original, "png_calculate")+"\n"+original_function(original, "handle_intercept")
        fields = sorted(set(re.findall(r"data\.(\w+)", funcs)))
        data_fields = "float "+", ".join(name+"=0" for name in fields)+";"
        doubles = ("focal_length_,roll_,pitch_,yaw_,ex_,ey_,last_ex_,LOS_angle_v_,LOS_angle_z_,"
                   "last_LOS_angle_v_,last_LOS_angle_z_,d_v_angle_v_,d_v_angle_z_,"
                   "last_v_angle_v_,last_v_angle_z_,d_yaw_,kv_,kz_,k1_yaw_,k2_yaw_,"
                   "k_ey_,max_vertical_correction_,speed_cmd_,d_gain_")
        assignments = "\n".join(f"node.{key}_ = {value!r};" for key, value in c["controller"].items()
                                if key in ("kv", "kz", "k1_yaw", "k2_yaw", "k_ey", "max_vertical_correction", "speed_cmd", "d_gain"))
        for key in ("focal_length", "image_width", "image_height"):
            assignments += f"\nnode.{key}_ = {c['observer'][key]!r};"
        limits = c["controller"]
        limit_init = ",".join(str(limits[key]) for key in ("speed_cmd", "max_vertical_speed", "max_accel_xy", "max_accel_z", "max_yaw_rate", "max_yaw_accel"))
        harness = r'''
#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <iomanip>
#include "LIMITER_HEADER"
#define RCLCPP_INFO(...) do {} while(0)
#define RCLCPP_INFO_THROTTLE(...) do {} while(0)
#define RCLCPP_WARN_THROTTLE(...) do {} while(0)
enum class VpngState { INTERCEPT, TRACK_LOST };
struct DataMsg { DATA_FIELDS };
struct Publisher { void publish(const DataMsg&) {} };
struct CameraInfo { std::array<double, 9> k; };
class VisionPNG {
public:
 VpngState state_ = VpngState::INTERCEPT;
 int detect_x_=0,detect_y_=0,detect_w_=10,detect_h_=10,image_width_=1920,image_height_=1080;
 int lost_frames_=0,coast_thresh_=30,lost_thresh_=90;
 bool detect_fresh_=true,png_initialized_=false;
 // This fixture exercises the configured landscape camera.
 const bool detect_uses_portrait_camera_ = false;
 const CameraInfo *portrait_camera_info_ = nullptr;
 double DOUBLES;
 float vx_=0,vy_=0,vz_=0,coast_vx_=0,coast_vy_=0,coast_vz_=0,coast_yaw_=0;
 Eigen::Matrix3d R_c2b_;
 Eigen::Vector3d LOS_vec_,last_LOS_vec_;
 vpng::SetpointLimits setpoint_limits_;
 Publisher pub; Publisher *data_pub_=&pub;
 Eigen::Vector3d output; double output_yaw;
 VisionPNG() { R_c2b_ << 0,0,1, 1,0,0, 0,1,0; }
 void png_calculate(); void handle_intercept();
 void arm(){} void set_offboard_mode(){} void publish_offboard_velocity_mode(){} void handle_track_lost(){}
 void publish_velocity_setpoint(float x,float y,float z,float yaw) { output<<x,y,z;output_yaw=yaw; }
};
FUNCTIONS
int main(){
 VisionPNG node;
 ASSIGNMENTS
 node.setpoint_limits_ = vpng::SetpointLimits{LIMIT_INIT};
 vpng::SetpointLimiter limiter;
 limiter.reset(Eigen::Vector3d::Zero());
 std::cout << std::setprecision(17);
 while(std::cin >> node.detect_x_ >> node.detect_y_ >> node.roll_ >> node.pitch_ >> node.yaw_ >> node.vx_ >> node.vy_ >> node.vz_) {
  node.detect_fresh_=true;node.png_calculate();node.handle_intercept();
  limiter.update(node.output,node.output_yaw,.005,node.setpoint_limits_);
  std::cout << node.d_v_angle_v_ << ' ' << node.d_v_angle_z_ << ' ' << node.output.transpose() << ' ' << node.output_yaw << ' ' << limiter.velocity().transpose() << ' ' << limiter.yaw_rate() << '\n';
 }
}
'''
        harness = (harness.replace("LIMITER_HEADER", str(root/"uav_vision_png/include/uav_vision_png/setpoint_limiter.hpp"))
                   .replace("DATA_FIELDS", data_fields).replace("DOUBLES", doubles)
                   .replace("FUNCTIONS", funcs).replace("ASSIGNMENTS", assignments).replace("LIMIT_INIT", limit_init))
        rng = np.random.default_rng(7)
        samples = np.column_stack((rng.integers(200, 1700, 80), rng.integers(100, 900, 80),
                                   rng.uniform(-.3, .3, (80, 2)), rng.uniform(-3., 3., 80), rng.normal(0, 1, (80, 3))))
        with tempfile.TemporaryDirectory() as tmp:
            cpp, binary = Path(tmp)/"fixture.cpp", Path(tmp)/"fixture"
            cpp.write_text(harness)
            compiled = subprocess.run(
                ["g++", "-std=c++17", "-O2", "-I/usr/include/eigen3", str(cpp), "-o", str(binary)],
                capture_output=True, text=True,
            )
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            inputs = "\n".join(" ".join(str(int(x)) if i < 2 else repr(float(x)) for i, x in enumerate(row)) for row in samples)
            completed = subprocess.run([str(binary)], input=inputs, text=True, capture_output=True, check=True)
        expected = np.array([[float(x) for x in row.split()] for row in completed.stdout.splitlines()])
        png, limiter = VisualPNG(c["controller"]), SetpointLimiter(c["controller"], np.zeros(3))
        actual = []
        for row in samples:
            ex, ey = row[0]+5-960, row[1]+5-540
            cam_ray = np.array([ex, ey, c["observer"]["focal_length"]])
            los = rotation(*row[2:5]) @ R_C2B @ cam_ray
            png.update(Observation(los, ex, ey, True, True))
            raw, yaw = png.command(row[5:8])
            command, yaw_command = limiter.update(raw, yaw, .005)
            actual.append([*png.angles, *raw, yaw, *command, yaw_command])
        assert_allclose(actual, expected, atol=2e-12, rtol=2e-12)


if __name__ == "__main__":
    unittest.main()
