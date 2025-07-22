"""Simple desktop interface: python app.py"""
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2

from detect import run

TYPES = {
    "image": [("Images", "*.jpg *.jpeg *.png *.bmp *.webp")],
    "video": [("Videos", "*.mp4 *.avi *.mov *.mkv")],
}


def browse():
    path = filedialog.askopenfilename(filetypes=TYPES[mode.get()])
    if path:
        source.set(path)


def change_mode():
    live = mode.get() == "live"
    source.set("0" if live else "")
    browse_button.config(state="disabled" if live else "normal")


def start():
    global worker
    value = source.get().strip().strip('"')
    if not value:
        messagebox.showwarning("Missing input", "Choose a file or enter a camera number / stream URL.")
        return
    cancel.clear()
    start_button.config(state="disabled")
    cancel_button.config(state="normal", text="Stop and save" if mode.get() == "live" else "Cancel")
    status.set("Loading...")
    bar.config(mode="indeterminate")
    bar.start(10)
    worker = threading.Thread(target=work, args=(value, conf.get()), daemon=True)
    worker.start()


def work(value, confidence):
    """Runs in the background so the window stays responsive."""
    def progress(done, total, frame):
        if events.qsize() < 2:  # drop updates if the window is busy
            h, w = frame.shape[:2]
            scale = min(480 / w, 270 / h, 1)
            small = cv2.resize(frame, (max(int(w * scale), 1), max(int(h * scale), 1)))
            events.put(("frame", done, total, cv2.imencode(".ppm", small)[1].tobytes()))

    try:
        events.put(("done", run(value, conf=confidence, progress=progress, cancel=cancel)))
    except Exception as error:
        events.put(("error", str(error)))


def poll():
    while not events.empty():
        kind, *data = events.get()
        if kind == "frame":
            done, total, ppm = data
            picture = tk.PhotoImage(data=ppm, format="PPM")
            preview.config(image=picture)
            preview.image = picture
            if total:
                bar.stop()
                bar.config(mode="determinate", value=min(done * 100 / total, 100))
                status.set(f"Processing {min(done * 100 // total, 100)}%")
            else:
                status.set(f"Recording... {done} frames")
        else:
            finish(kind, data[0])
    root.after(30, poll)


def finish(kind, result):
    bar.stop()
    bar.config(mode="determinate", value=100 if kind == "done" and result else 0)
    preview.config(image="")
    start_button.config(state="normal")
    cancel_button.config(state="disabled", text="Cancel")
    if kind == "error":
        status.set("Failed")
        messagebox.showerror("Error", result)
    elif result is None:
        status.set("Cancelled")
    else:
        status.set(f"Saved: {result}")


def stop():
    cancel.set()
    cancel_button.config(state="disabled")
    status.set("Stopping...")


def close(waited=0):
    """Cancel any running job, wait up to 3 seconds for it, then exit."""
    cancel.set()
    if worker and worker.is_alive() and waited < 3000:
        root.after(100, close, waited + 100)
    else:
        root.destroy()


root = tk.Tk()
root.title("Helmet & Ghutra Detector - Sites and Roads")
root.resizable(False, False)
mode, source, status = tk.StringVar(value="image"), tk.StringVar(), tk.StringVar()
conf = tk.DoubleVar(value=0.35)
events, cancel, worker = queue.Queue(), threading.Event(), None
pad = {"padx": 12, "pady": 6}

row = tk.Frame(root)
row.pack(**pad)
for text, value in (("Image", "image"), ("Video", "video"), ("Live", "live")):
    tk.Radiobutton(row, text=text, value=value, variable=mode, command=change_mode).pack(side="left", padx=8)

tk.Label(root, text="Input (file path, camera number or stream URL)").pack()
row = tk.Frame(root)
row.pack(**pad)
tk.Entry(row, textvariable=source, width=48).pack(side="left")
browse_button = tk.Button(row, text="Browse", command=browse)
browse_button.pack(side="left", padx=6)

tk.Scale(root, label="Confidence", variable=conf, from_=0.1, to=0.9, resolution=0.05,
         orient="horizontal", length=300).pack(**pad)
start_button = tk.Button(root, text="Start detection", command=start, width=24)
start_button.pack(**pad)
cancel_button = tk.Button(root, text="Cancel", command=stop, width=24, state="disabled")
cancel_button.pack(**pad)
bar = ttk.Progressbar(root, length=420)
bar.pack(**pad)
tk.Label(root, textvariable=status, wraplength=440).pack(**pad)
preview = tk.Label(root)
preview.pack(**pad)
root.protocol("WM_DELETE_WINDOW", close)
root.after(30, poll)
root.mainloop()
