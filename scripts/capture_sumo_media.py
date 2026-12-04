"""
scripts/capture_sumo_media.py -- screenshots (and optional video frames) of the SUMO grids, for the report.
Run from the project root with the conda env active, e.g.
    python scripts/capture_sumo_media.py --net 4x4
    python scripts/capture_sumo_media.py --net 3x3 --video
Needs sumo-gui (SUMO_HOME set or sumo-gui on PATH). Output goes to docs/media/.
It uses SUMO's own default signal programs (not a trained agent), so it is only a picture of the environment.
"""
import argparse, glob, os, shutil, subprocess, sys
import traci, sumolib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NETS = {"4x4": ("sumo_4x4_network", ["grid4x4.net.xml", "grid4x4_net.xml"], ["routes.rou.xml", "routes_rou.xml"]),
        "3x3": ("sumo_3x3_network", ["grid3x3.net.xml", "grid3x3_net.xml"], ["routes3x3.rou.xml", "routes3x3_rou.xml"])}
VIEW = "View #0"


def first_existing(folder, names):
    for n in names:
        p = os.path.join(ROOT, folder, n)
        if os.path.exists(p): return p
    sys.exit(f"none of {names} found in {folder}/")


def sumo_gui_binary():
    exe = shutil.which("sumo-gui")
    if exe: return exe
    home = os.environ.get("SUMO_HOME")
    if home:
        p = os.path.join(home, "bin", "sumo-gui.exe")
        if os.path.exists(p): return p
    sys.exit("sumo-gui not found: install SUMO and set SUMO_HOME (or add its bin folder to PATH).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", choices=list(NETS), default="4x4")
    ap.add_argument("--shots", type=int, nargs="+", default=[300, 900, 1800], help="simulation seconds at which to save a full-grid screenshot")
    ap.add_argument("--junction", default="J1_1", help="junction for the close-up shot (taken at the first --shots time)")
    ap.add_argument("--radius", type=float, default=150.0, help="half-width of the close-up view in metres")
    ap.add_argument("--video", action="store_true", help="also save frames and, if ffmpeg exists, an mp4")
    ap.add_argument("--video_seconds", type=int, default=600, help="simulated seconds to record")
    ap.add_argument("--frame_every", type=int, default=3, help="one frame every N simulated seconds")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--seed", type=int, default=1000)
    a = ap.parse_args()

    folder, nets, routes = NETS[a.net]
    net_file, route_file = first_existing(folder, nets), first_existing(folder, routes)
    out_dir = os.path.join(ROOT, "docs", "media"); os.makedirs(out_dir, exist_ok=True)
    frames_dir = os.path.join(out_dir, f"_frames_{a.net}")
    if a.video:
        shutil.rmtree(frames_dir, ignore_errors=True); os.makedirs(frames_dir)

    xmin, ymin, xmax, ymax = sumolib.net.readNet(net_file).getBoundary()
    pad = 60
    full = (xmin - pad, ymin - pad, xmax + pad, ymax + pad)
    end = max(max(a.shots), a.video_seconds if a.video else 0)

    traci.start([sumo_gui_binary(), "-n", net_file, "-r", route_file, "--seed", str(a.seed),
                 "--window-size", f"{a.width},{a.height}", "--window-position", "0,0",
                 "--no-warnings", "--no-step-log", "--quit-on-end"])
    try:
        traci.gui.setSchema(VIEW, "real world")
        shots_left, frame = sorted(set(a.shots)), 0
        closeup_done = False
        for t in range(1, end + 1):
            traci.simulationStep()
            if t in shots_left:
                traci.gui.setBoundary(VIEW, *full)
                p = os.path.join(out_dir, f"{a.net}_grid_t{t}.png")
                traci.gui.screenshot(VIEW, p, a.width, a.height); traci.simulationStep()
                print("saved", p)
                if not closeup_done:
                    x, y = traci.junction.getPosition(a.junction)
                    traci.gui.setBoundary(VIEW, x - a.radius, y - a.radius * a.height / a.width, x + a.radius, y + a.radius * a.height / a.width)
                    p = os.path.join(out_dir, f"{a.net}_junction_{a.junction}_t{t}.png")
                    traci.gui.screenshot(VIEW, p, a.width, a.height); traci.simulationStep()
                    print("saved", p); closeup_done = True
            if a.video and t <= a.video_seconds and t % a.frame_every == 0:
                traci.gui.setBoundary(VIEW, *full)
                traci.gui.screenshot(VIEW, os.path.join(frames_dir, f"f_{frame:05d}.png"), a.width, a.height)
                frame += 1
    finally:
        traci.close()

    if a.video:
        ff = shutil.which("ffmpeg")
        mp4 = os.path.join(out_dir, f"{a.net}_traffic.mp4")
        if ff and glob.glob(os.path.join(frames_dir, "f_*.png")):
            subprocess.run([ff, "-y", "-framerate", str(a.fps), "-i", os.path.join(frames_dir, "f_%05d.png"),
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "28", mp4], check=True)
            shutil.rmtree(frames_dir, ignore_errors=True)
            print("saved", mp4, f"({os.path.getsize(mp4) / 1e6:.1f} MB)")
        else:
            print(f"ffmpeg not found (or no frames); frames are in {frames_dir}. Install ffmpeg and run:\n"
                  f"  ffmpeg -framerate {a.fps} -i {frames_dir}\\f_%05d.png -c:v libx264 -pix_fmt yuv420p -crf 28 {mp4}")


if __name__ == "__main__":
    main()