#!/usr/bin/env python3
"""
Interactive Web Viewer & Video Dashboard for Dual-DH116 3-Grasp Wire Manipulation on A100.
Serves on http://0.0.0.0:8765 (auto-forwarded by VS Code Remote-SSH to http://localhost:8765):
  - Live MJPEG stream running MuJoCo + EGL in real time (switchable between Pinch / Tripod / Power
    and Privileged Teacher / Stereo-RGB Student)
  - Built-in MP4 video & peak image gallery for all 3 grasp modes
"""

import io
import json
import os
import pathlib
import threading
import time
from datetime import datetime
from zoneinfo import ZoneInfo
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import numpy as np
from PIL import Image, ImageDraw
import torch
from stable_baselines3 import PPO

os.environ.setdefault("MUJOCO_GL", "egl")

from wire_pipeline.scene_builder import TASK_XML
from wire_pipeline.env import DualDH116WireEnv
from wire_pipeline.distill_student import StereoStudentPolicy, img_to_chw_uint8

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
TEACHER_CKPT = ROOT / "checkpoints/teacher_3grasp_ppo.zip"
STUDENT_CKPT = ROOT / "checkpoints/student_3grasp_stereo.pt"

STATE = {
    "mode": "power",       # pinch | tripod | power
    "policy": "teacher",   # teacher | student
    "reset_flag": True,
    "latest_jpeg": b"",
    "stereo_jpeg": b"",
    "hud_text": "Initializing...",
    "metrics": {},
}
LOCK = threading.Lock()


def sim_loop():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = DualDH116WireEnv(xml_path=TASK_XML, grasp_mode="multi", enable_renderer=True)

    teacher = None
    student = None
    last_t_mtime = 0
    last_s_mtime = 0

    ep_seed = 100
    obs, _ = env.reset(seed=ep_seed, options={"grasp_mode": STATE["mode"]})

    while True:
        # Reload checkpoints dynamically whenever new training finishes
        if TEACHER_CKPT.exists() and TEACHER_CKPT.stat().st_mtime > last_t_mtime:
            try:
                teacher = PPO.load(str(TEACHER_CKPT), device="cpu")
                last_t_mtime = TEACHER_CKPT.stat().st_mtime
            except Exception:
                pass
        if STUDENT_CKPT.exists() and STUDENT_CKPT.stat().st_mtime > last_s_mtime:
            try:
                s_net = StereoStudentPolicy(proprio_dim=43, action_dim=20).to(device)
                s_net.load_state_dict(torch.load(STUDENT_CKPT, map_location=device))
                s_net.eval()
                student = s_net
                last_s_mtime = STUDENT_CKPT.stat().st_mtime
            except Exception:
                pass

        with LOCK:
            mode = STATE["mode"]
            pol = STATE["policy"]
            do_reset = STATE["reset_flag"]
            STATE["reset_flag"] = False

        if do_reset:
            ep_seed += 1
            obs, _ = env.reset(seed=ep_seed, options={"grasp_mode": mode})

        img_l, img_r = env.render_stereo()
        if pol == "student" and student is not None:
            prop = env.get_proprio()
            with torch.no_grad():
                tl = torch.from_numpy(img_to_chw_uint8(img_l)).unsqueeze(0).to(device, dtype=torch.float32) / 255.0
                tr = torch.from_numpy(img_to_chw_uint8(img_r)).unsqueeze(0).to(device, dtype=torch.float32) / 255.0
                tp = torch.from_numpy(prop).unsqueeze(0).to(device, dtype=torch.float32)
                pa, _ = student(tl, tr, tp)
                act = pa.squeeze(0).cpu().numpy()
        elif teacher is not None:
            act, _ = teacher.predict(obs, deterministic=True)
        else:
            act = np.zeros(20, dtype=np.float32)

        obs, r, term, trunc, info = env.step(act)
        ov = env.render_overview()
        vis = ov.copy()
        stereo_buf = io.BytesIO()
        Image.fromarray(np.concatenate((img_l, img_r), axis=1)).save(stereo_buf, format="JPEG", quality=94)

        pil_img = Image.fromarray(vis)
        draw = ImageDraw.Draw(pil_img)
        lines = [
            f"{pol.upper()} | {mode.upper()} | Step {env.step_count}/{env.max_steps}",
            f"Tip contacts L/R: {len(info['left_tip_fingers'])}/{len(info['right_tip_fingers'])} | "
            f"Palm L/R: {int(info['left_palm_contact'])}/{int(info['right_palm_contact'])}",
            f"Normal force L/R: {info['left_normal_force_n']:.2f}/{info['right_normal_force_n']:.2f} N | "
            f"Hold: {info['hold_seconds']:.2f}s | Slip: {info['slip_mm']:.1f}mm",
            f"Mode valid L/R: {int(info['left_mode_compliant'])}/{int(info['right_mode_compliant'])} | "
            f"Lift and hold: {int(info['success'])} | Lift: {info['lift_cm']:.1f}cm",
        ]
        hud = "\n".join(lines)
        draw.rectangle([8, 400, 632, 476], fill=(20, 24, 30))
        draw.multiline_text((16, 408), hud, fill=(240, 245, 255), spacing=4)

        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=85)
        with LOCK:
            STATE["latest_jpeg"] = buf.getvalue()
            STATE["stereo_jpeg"] = stereo_buf.getvalue()
            STATE["hud_text"] = hud
            saved_at = last_s_mtime if pol == "student" else last_t_mtime
            STATE["metrics"] = {
                **info, "policy": pol, "step": env.step_count,
                "student_input_bchw": list(tl.shape) if pol == "student" and student is not None else None,
                "checkpoint_saved_at": datetime.fromtimestamp(saved_at, ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M"),
            }

        if term or trunc:
            with LOCK:
                STATE["reset_flag"] = True
        time.sleep(0.03)


HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>A100 MuJoCo - Dual DH116 + Deformable Wire 3-Grasp Viewer</title>
<style>
  body { font-family: system-ui, sans-serif; background: #0f172a; color: #f1f5f9; margin: 0; padding: 20px; }
  h1 { font-size: 20px; margin: 0 0 12px 0; color: #38bdf8; }
  .bar { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; align-items: center; }
  button { background: #1e293b; color: #e2e8f0; border: 1px solid #334155; padding: 8px 14px; border-radius: 6px; cursor: pointer; font-weight: 600; }
  button:hover { background: #334155; border-color: #38bdf8; }
  .live-box { background: #1e293b; padding: 12px; border-radius: 10px; display: inline-block; border: 1px solid #334155; }
  .grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-top: 20px; max-width: 1280px; }
  .card { background: #1e293b; padding: 10px; border-radius: 8px; border: 1px solid #334155; }
  .card h3 { margin: 0 0 8px 0; font-size: 15px; color: #93c5fd; }
  video, img { width: 100%; border-radius: 6px; background: #000; }
</style>
</head>
<body>
  <h1>A100 MuJoCo 实时仿真画面：双雷赛 DH116 + 5mm 柔性线缆（OakInk 三姿态先验）</h1>
  <div class="bar">
    <span>切换抓姿：</span>
    <button onclick="setCfg('mode','pinch')">二指指尖夹持</button>
    <button onclick="setCfg('mode','tripod')">三指指尖夹持</button>
    <button onclick="setCfg('mode','power')">五指全握式抓取</button>
    <span style="margin-left:16px">切换策略：</span>
    <button onclick="setCfg('policy','teacher')">特权 Teacher (PPO)</button>
    <button onclick="setCfg('policy','student')">双目 RGB Student (DAgger)</button>
    <button onclick="setCfg('reset','1')" style="margin-left:16px;background:#0284c7">立即重置回合</button>
  </div>

  <p>二指使用拇指和食指的指尖，三指增加中指指尖。其余手指伸直避让。全握式要求五指弯曲包住线缆，并形成掌面接触。</p>
  <p id="grasp-status" role="status">正在读取实际接触状态……</p>

  <h2 style="font-size:17px">Stereo RGB &middot; L / R &middot; 640 &times; 480 per eye</h2>
  <img src="/stereo.mjpg" alt="Stereo left and right" style="width:1280px;max-width:100%" />
  <div class="live-box">
    <img id="live" src="/stream.mjpg" style="width:760px;max-width:100%" />
  </div>

  <h2 style="font-size:17px;margin-top:24px;color:#38bdf8">历史模型录像（尚未按当前指尖／全握式标准通过验证）</h2>
  <div class="grid">
    <div class="card"><h3>Teacher - Pinch (两指捏)</h3><video src="/file/teacher_pinch.mp4" controls loop muted autoplay></video></div>
    <div class="card"><h3>Teacher - Tripod (三指捏)</h3><video src="/file/teacher_tripod.mp4" controls loop muted autoplay></video></div>
    <div class="card"><h3>Teacher - Power (全手包络)</h3><video src="/file/teacher_power.mp4" controls loop muted autoplay></video></div>
    <div class="card"><h3>Stereo Student - Pinch (含双目小窗)</h3><video src="/file/student_pinch.mp4" controls loop muted autoplay></video></div>
    <div class="card"><h3>Stereo Student - Tripod (含双目小窗)</h3><video src="/file/student_tripod.mp4" controls loop muted autoplay></video></div>
    <div class="card"><h3>Stereo Student - Power (含双目小窗)</h3><video src="/file/student_power.mp4" controls loop muted autoplay></video></div>
  </div>

<script>
function setCfg(k, v) {
  fetch('/set?' + k + '=' + v);
}
async function updateStatus() {
  const label = document.getElementById('grasp-status');
  try {
    const metrics = await (await fetch('/status', {cache: 'no-store'})).json();
    if (!metrics.grasp_mode) return;
    const names = {pinch: '二指指尖', tripod: '三指指尖', power: '五指全握式'};
    const valid = v => v ? '符合' : '未满足';
    label.textContent = names[metrics.grasp_mode] + ' · 左手' + valid(metrics.left_mode_compliant)
      + ' · 右手' + valid(metrics.right_mode_compliant)
      + ' · 法向接触力合计（左／右）' + metrics.left_normal_force_n.toFixed(2)
      + '／' + metrics.right_normal_force_n.toFixed(2) + ' N'
      + ' · 抬升保持' + metrics.unsupported_hold_seconds.toFixed(2) + ' 秒'
      + ' · 稳定抓取' + (metrics.success ? '已达标' : '未达标')
      + ' · 当前权重保存于 ' + metrics.checkpoint_saved_at;
  } catch (error) {
    label.textContent = '暂时无法读取接触状态';
  }
}
setInterval(updateStatus, 500);
updateStatus();
</script>
</body>
</html>
"""


class ViewerHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif parsed.path == "/status":
            with LOCK:
                body = json.dumps(STATE["metrics"]).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif parsed.path == "/set":
            qs = parse_qs(parsed.query)
            with LOCK:
                if "mode" in qs and qs["mode"][0] in ("pinch", "tripod", "power"):
                    STATE["mode"] = qs["mode"][0]
                    STATE["reset_flag"] = True
                if "policy" in qs and qs["policy"][0] in ("teacher", "student"):
                    STATE["policy"] = qs["policy"][0]
                    STATE["reset_flag"] = True
                if "reset" in qs:
                    STATE["reset_flag"] = True
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"OK")
        elif parsed.path in ("/stream.mjpg", "/stereo.mjpg"):
            key = "stereo_jpeg" if parsed.path == "/stereo.mjpg" else "latest_jpeg"
            self.send_response(200)
            self.send_header("Age", "0")
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Pragma", "no-cache")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
            self.end_headers()
            try:
                while True:
                    with LOCK:
                        frame = STATE[key]
                    if frame:
                        self.wfile.write(b"--FRAME\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(frame)}\r\n\r\n".encode())
                        self.wfile.write(frame)
                        self.wfile.write(b"\r\n")
                    time.sleep(0.04)
            except Exception:
                pass
        elif parsed.path.startswith("/file/"):
            fname = pathlib.Path(parsed.path.replace("/file/", "")).name
            fpath = OUT_DIR / fname
            if not fpath.exists():
                self.send_response(404)
                self.end_headers()
                return
            data = fpath.read_bytes()
            ctype = "video/mp4" if fname.endswith(".mp4") else "image/png"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_response(404)
            self.end_headers()


if __name__ == "__main__":
    t = threading.Thread(target=sim_loop, daemon=True)
    t.start()
    server = ThreadingHTTPServer(("0.0.0.0", 8765), ViewerHandler)
    print("Live Web Viewer running on http://localhost:8765")
    server.serve_forever()
