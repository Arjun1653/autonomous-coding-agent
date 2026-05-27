"""Launcher — picks a project directory then opens a terminal running the agent."""

import json
import subprocess
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

PYTHON = r"C:\Users\Arjun\AppData\Local\Programs\Python\Python311\python.exe"
AGENT  = r"C:\Users\Arjun\Live_O1\main.py"
RECENT_FILE = Path(__file__).parent / ".launcher_recent.json"
MAX_RECENT = 8

# ---------------------------------------------------------------------------
# Recent projects
# ---------------------------------------------------------------------------

def load_recent() -> list[str]:
    try:
        return json.loads(RECENT_FILE.read_text())
    except Exception:
        return []

def save_recent(path: str, existing: list[str]) -> list[str]:
    updated = [path] + [p for p in existing if p != path]
    updated = updated[:MAX_RECENT]
    try:
        RECENT_FILE.write_text(json.dumps(updated))
    except Exception:
        pass
    return updated

# ---------------------------------------------------------------------------
# Launch
# ---------------------------------------------------------------------------

def do_launch(project: str) -> None:
    if not project.strip():
        messagebox.showwarning("No directory", "Please select or type a project directory.")
        return
    p = Path(project.strip())
    if not p.is_dir():
        messagebox.showerror("Not found", f"Directory does not exist:\n{p}")
        return

    cmd = f'{PYTHON} {AGENT} --project {p}'
    subprocess.Popen(
        ['cmd.exe', '/k', cmd],
        creationflags=subprocess.CREATE_NEW_CONSOLE,
        cwd=str(p),
    )
    recent = save_recent(str(p), load_recent())
    refresh_recent(recent)

# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------

BG      = "#0d1117"
SURFACE = "#161b22"
BORDER  = "#30363d"
ACCENT  = "#58a6ff"
TEXT    = "#e6edf3"
SUB     = "#8b949e"
GREEN   = "#3fb950"

root = tk.Tk()
root.title("Autonomous Coding Agent — Launcher")
root.configure(bg=BG)
root.resizable(False, False)

# Centre on screen
W, H = 520, 340
root.geometry(f"{W}x{H}+{(root.winfo_screenwidth()-W)//2}+{(root.winfo_screenheight()-H)//2}")

def label(parent, text, size=10, color=TEXT, bold=False):
    font = ("Segoe UI", size, "bold" if bold else "normal")
    return tk.Label(parent, text=text, bg=BG, fg=color, font=font)

# Header
hdr = tk.Frame(root, bg=SURFACE, pady=14)
hdr.pack(fill="x")
label(hdr, "Autonomous Coding Agent", size=13, color=ACCENT, bold=True).pack()
label(hdr, "Select a project to work on", size=9, color=SUB).pack(pady=(2, 0))

body = tk.Frame(root, bg=BG, padx=24, pady=16)
body.pack(fill="both", expand=True)

# Path row
label(body, "Project directory", size=9, color=SUB).pack(anchor="w")
path_row = tk.Frame(body, bg=BG)
path_row.pack(fill="x", pady=(4, 0))

path_var = tk.StringVar()
entry = tk.Entry(
    path_row, textvariable=path_var, bg=SURFACE, fg=TEXT, insertbackground=TEXT,
    relief="flat", font=("Segoe UI", 10), bd=0,
    highlightthickness=1, highlightbackground=BORDER, highlightcolor=ACCENT,
)
entry.pack(side="left", fill="x", expand=True, ipady=6, ipadx=8)

def browse():
    d = filedialog.askdirectory(title="Select project directory")
    if d:
        path_var.set(d)
        entry.icursor("end")

tk.Button(
    path_row, text="Browse", command=browse,
    bg=ACCENT, fg=BG, relief="flat", font=("Segoe UI", 9, "bold"),
    padx=14, pady=6, cursor="hand2", activebackground="#79c0ff", activeforeground=BG,
).pack(side="left", padx=(8, 0))

# Launch button
tk.Button(
    body, text="Launch Agent",
    command=lambda: do_launch(path_var.get()),
    bg=GREEN, fg=BG, relief="flat", font=("Segoe UI", 11, "bold"),
    pady=10, cursor="hand2", activebackground="#56d364", activeforeground=BG,
).pack(fill="x", pady=(16, 0))

# Bind Enter key
root.bind("<Return>", lambda _: do_launch(path_var.get()))

# Recent projects
sep = tk.Frame(body, bg=BORDER, height=1)
sep.pack(fill="x", pady=(16, 8))
label(body, "Recent projects", size=9, color=SUB).pack(anchor="w")

recent_frame = tk.Frame(body, bg=BG)
recent_frame.pack(fill="x", pady=(4, 0))

def refresh_recent(recent: list[str]) -> None:
    for w in recent_frame.winfo_children():
        w.destroy()
    for p in recent:
        btn = tk.Button(
            recent_frame, text=p, anchor="w",
            command=lambda v=p: (path_var.set(v), do_launch(v)),
            bg=BG, fg=ACCENT, relief="flat", font=("Segoe UI", 9),
            cursor="hand2", activebackground=SURFACE, activeforeground=ACCENT,
            pady=2,
        )
        btn.pack(fill="x")

refresh_recent(load_recent())

root.mainloop()
