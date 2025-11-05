# web_app/flask_app.py
import os
import sys
import time
from datetime import datetime
from flask import Flask, Response, render_template_string, jsonify, request, send_from_directory, abort

THIS_FILE = os.path.abspath(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(THIS_FILE), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    import web_app.core as core
except Exception:
    try:
        import core
    except Exception:
        raise

app = Flask(__name__)

# ---- CONFIG ----
ATTENDANCE_START = (9, 30)   # 9:30 AM
ATTENDANCE_END = (10, 0)     # 10:00 AM
TIMEZONE = "Asia/Kolkata"    # adjust if needed


def is_attendance_time():
    """Check if current time is between allowed attendance window."""
    now = datetime.now()
    start_time = now.replace(hour=ATTENDANCE_START[0], minute=ATTENDANCE_START[1], second=0, microsecond=0)
    end_time = now.replace(hour=ATTENDANCE_END[0], minute=ATTENDANCE_END[1], second=0, microsecond=0)
    return start_time <= now <= end_time


PAGE = """
<!doctype html>
<title>Attendance Camera</title>
<h2>Attendance Camera</h2>

{% if allowed %}
<div>
  <button id="start">Start Stream</button>
  <button id="stop">Stop Stream</button>
  <button id="export">Export Attendance CSV</button>
  <span id="status">Status: stopped</span>
</div>
<div style="margin-top:10px;">
  <img id="stream" src="" style="max-width:100%;border:1px solid #ddd;"/>
</div>
<div id="export-link" style="margin-top:8px;"></div>
{% else %}
<h3 style="color:red;">Attendance window closed.</h3>
<p>Please come back between <b>9:30 AM and 10:00 AM</b>.</p>
{% endif %}

<script>
{% if allowed %}
const startBtn = document.getElementById('start');
const stopBtn = document.getElementById('stop');
const exportBtn = document.getElementById('export');
const img = document.getElementById('stream');
const status = document.getElementById('status');
const exportDiv = document.getElementById('export-link');

startBtn.onclick = async () => {
  const r = await fetch('/start_stream', {method:'POST'});
  const j = await r.json();
  status.textContent = "Status: " + (j.streaming ? "streaming" : "failed");
  if (j.streaming) img.src = '/video_feed';
};

stopBtn.onclick = async () => {
  const r = await fetch('/stop_stream', {method:'POST'});
  const j = await r.json();
  status.textContent = "Status: stopped";
  img.src = '';
};

exportBtn.onclick = async () => {
  exportDiv.textContent = "Exporting...";
  const r = await fetch('/export_attendance', {method:'POST'});
  const j = await r.json();
  if (j.success && j.url) {
    exportDiv.innerHTML = `Export ready: <a href="${j.url}" target="_blank">Download CSV</a>`;
  } else {
    exportDiv.textContent = "Export failed.";
  }
};
{% endif %}
</script>
"""

@app.route("/")
def index():
    allowed = is_attendance_time()
    return render_template_string(PAGE, allowed=allowed)

def mjpeg_generator():
    core.init_models()
    while True:
        jpeg, ts = core.get_latest_frame()
        if jpeg is None:
            time.sleep(0.05)
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpeg + b'\r\n')
        time.sleep(max(0.01, 1.0 / max(1, core.DEFAULT_FPS)))

@app.route("/video_feed")
def video_feed():
    if not is_attendance_time():
        return jsonify({"error": "Attendance window closed."}), 403
    core.start_capture_if_needed(device=0, fps=core.DEFAULT_FPS, width=core.DEFAULT_WIDTH, height=core.DEFAULT_HEIGHT)
    return Response(mjpeg_generator(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/start_stream", methods=['POST'])
def start_stream():
    if not is_attendance_time():
        return jsonify({"error": "Attendance window closed."}), 403
    core.init_models()
    core.start_capture_if_needed(device=0, fps=core.DEFAULT_FPS, width=core.DEFAULT_WIDTH, height=core.DEFAULT_HEIGHT)
    return jsonify({"streaming": True})

@app.route("/stop_stream", methods=['POST'])
def stop_stream():
    core.stop_capture()
    return jsonify({"stopped": True})

@app.route("/status")
def status():
    return jsonify(core.status())

@app.route("/export_attendance", methods=['POST'])
def export_attendance():
    if not is_attendance_time():
        return jsonify({"error": "Attendance window closed."}), 403
    out_path = core.export_attendance_csv()
    if not out_path:
        return jsonify({"success": False, "error": "export failed"}), 500
    exports_dir = os.path.abspath(os.path.join(PROJECT_ROOT, "exports"))
    fname = os.path.basename(out_path)
    url = f"/downloads/{fname}"
    return jsonify({"success": True, "url": url})

@app.route("/downloads/<path:filename>")
def downloads(filename):
    exports_dir = os.path.abspath(os.path.join(PROJECT_ROOT, "exports"))
    full = os.path.join(exports_dir, filename)
    if not os.path.exists(full):
        return abort(404)
    return send_from_directory(exports_dir, filename, as_attachment=True)

if __name__ == "__main__":
    core.init_models()
    app.run(host="127.0.0.1", port=5000, threaded=True)
