"""ParkEye - interface principale (CustomTkinter).

Navigation par onglets en haut, lecture de plaque en direct, pointage
Entrée / Sortie, tarification, tickets imprimables et rapports.
"""

import html
import math
import os
import queue
import sys
import threading
import time
import tkinter as tk
import webbrowser
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox

import cv2
import customtkinter as ctk
import numpy as np
from PIL import Image

from interface import auth, database, detector, plate_ocr
from interface.plate_utils import (
    LRM,
    TUNIS,
    PlateVoter,
    display_plate,
    is_valid_plate,
    normalize_plate_input,
    similar_plates,
    split_plate,
)

try:  # Windows uniquement
    import winsound
except ImportError:  # pragma: no cover
    winsound = None

ROOT = Path(__file__).resolve().parent.parent
CAPTURES_DIR = ROOT / "captures"
EXPORTS_DIR = ROOT / "exports"
TICKETS_DIR = EXPORTS_DIR / "tickets"

# ---- Palette Rose / Plum / Gold --------------------------------------------
BG = "#F8F5F2"
BAR = "#302438"
BAR_HOVER = "#43324D"
CARD = "#FFFFFF"
BORDER = "#E8DDE1"
TEXT = "#2B2230"
MUTED = "#8A7C86"
ROSE = "#B78B9B"
ROSE_HOVER = "#A07686"
ROSE_LIGHT = "#F3E6EA"
GOLD = "#B49A70"
GOLD_HOVER = "#9C855E"
GOLD_LIGHT = "#F4EBDD"
GREEN = "#5E8B72"
GREEN_HOVER = "#4C7561"
GREEN_LIGHT = "#E3EFE8"
RED = "#C0566A"
RED_HOVER = "#A8465A"
RED_LIGHT = "#F8E1E6"

# Couleurs OpenCV (BGR)
BGR_VEHICLE = (133, 153, 115)
BGR_PLATE = (155, 139, 183)
BGR_ENTRY = (114, 139, 94)
BGR_EXIT = (106, 86, 192)

PAGES = [
    "Tableau de bord",
    "Caméras",
    "Historique",
    "Pointages",
    "Abonnés / VIP",
    "Rapports",
    "Paramètres",
    "À propos",
]

# Pages réservées à l'Administrateur (l'Opérateur ne les voit pas)
ADMIN_PAGES = {"Abonnés / VIP", "Rapports", "Paramètres"}

CATEGORIES = ["VIP / Abonné", "Employé", "Liste Noire"]
LIVE_DETECT_EVERY = 0.25
AUTO_COOLDOWN = 20.0
FREEZE_SECONDS = 4.0
PLATE_TEXT_TTL = 3.0
LONG_STAY_SECONDS = 8 * 3600
MIN_PLATE_WIDTH = 22


def _alive(widget):
    """True si le widget existe encore (page non détruite)."""

    if widget is None:
        return False
    try:
        return bool(widget.winfo_exists())
    except Exception:
        return False


def _to_ctk_image(image, max_size):
    """Convertit une image OpenCV (BGR ou gris) en CTkImage à la bonne taille."""

    if image is None or getattr(image, "size", 0) == 0:
        return None
    if image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = min(max_size[0] / w, max_size[1] / h)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return ctk.CTkImage(light_image=Image.fromarray(resized), size=(new_w, new_h))


def _tunis_plate_label(plate):
    """Format plate as '<series> تونس <serial>' with LRM so order stays left-to-right."""

    if not plate:
        return f"--- {TUNIS} ---"
    parts = split_plate(plate)
    if parts:
        return f"{parts[0]} {TUNIS}{LRM} {parts[1]}"
    return display_plate(plate)


class ParkingDashboard(ctk.CTk):
    """Fenêtre principale de ParkEye."""

    def __init__(self):
        super().__init__()
        self.withdraw()  # cachée jusqu'à la connexion
        self.current_user = None
        self.current_role = None
        ctk.set_appearance_mode("light")

        self.title("ParkEye - Smart Parking System")
        self.geometry("1380x900")
        self.minsize(1220, 740)
        self.configure(fg_color=BG)

        for folder in (CAPTURES_DIR, EXPORTS_DIR, TICKETS_DIR):
            folder.mkdir(parents=True, exist_ok=True)

        database.init_db()
        auth.init_users()
        self.settings = database.get_settings()

        # ---- État ----
        self._closed = False
        self.current_page = None
        self.current_plate = None
        self.last_confidence = 0.0
        self.last_result = None
        self.last_frame = None
        self.last_capture_frame = None
        self.barrier_state = "closed"

        self.cap = None
        self._camera_job = None
        self._clock_job = None
        self._poll_job = None
        self._barrier_job = None
        self._status_job = None

        self._queue = queue.Queue()
        self._model_lock = threading.Lock()
        self._analyzing = False
        self._live_busy = False
        self._last_live_time = 0.0
        self._live_boxes = []
        self._live_plate_boxes = []
        self._live_plate_text = None
        self._live_plate_time = 0.0
        self._frozen_frame = None
        self._frozen_until = 0.0
        self._last_auto = (None, 0.0)

        self.voter = PlateVoter(needed=self.settings["votes_needed"])

        # ---- Variables Tk ----
        self.auto_var = tk.BooleanVar(value=False)
        self.direction_var = tk.StringVar(value="Entrée")
        self.manual_plate_var = tk.StringVar()
        self.vip_plate_var = tk.StringVar()
        self.vip_owner_var = tk.StringVar()
        self.vip_cat_var = tk.StringVar(value=CATEGORIES[0])
        self.vip_notes_var = tk.StringVar()
        self.search_var = tk.StringVar()
        self.status_filter_var = tk.StringVar(value="Tous")
        self.date_filter_var = tk.StringVar(value="Toutes")
        self.sim_duration_var = tk.StringVar(value="2h")

        # ---- Widgets (recréés à chaque page) ----
        self._reset_widget_refs()
        self._video_size = (620, 310)
        self._image_refs = {}

        # ---- Modèles IA ----
        self.vehicle_model = None
        self.plate_model = None
        self.model_error = None
        try:
            self.vehicle_model, self.plate_model = detector.load_models(
                ROOT / "yolov8n.pt", ROOT / "license_plate.pt"
            )
        except Exception as exc:
            self.model_error = str(exc)

        self._build_layout()
        self.show_page("Tableau de bord")

        if self.model_error:
            self.set_status(f"Modeles YOLO non charges : {self.model_error}", "error")

        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self._tick_clock()
        self._poll_job = self.after(100, self._poll_results)
        self.after(200, self._open_login)

    def _reset_widget_refs(self):
        self.video_label = None
        self.plate_label = None
        self.conf_label = None
        self.crop_label = None
        self.enhanced_label = None
        self.barrier_canvas = None
        self.barrier_text = None
        self.cam_button = None
        self.cam_status_label = None
        self.log_box = None
        self.live_info_label = None
        self.gauge_canvas = None
        self.gauge_text = None
        self.stat_labels = {}
        self.dashboard_table = None
        self.history_table = None
        self.sim_result_label = None

    # ======================================================================
    # Structure générale
    # ======================================================================

    def _build_brand_logo(self, parent):
        """Logo chic ParkEye en vectoriel (cercle doré/rose + icône œil/caméra)."""

        brand = ctk.CTkFrame(parent, fg_color="transparent")
        brand.pack(side="left", padx=(14, 8))

        logo_canvas = tk.Canvas(
            brand, width=42, height=42, bg=BAR, highlightthickness=0
        )
        logo_canvas.pack(side="left", padx=(0, 10), pady=10)

        # Anneau extérieur doré et cœur rose
        logo_canvas.create_oval(3, 3, 39, 39, outline=GOLD, width=2.2, fill="#3B2C45")
        logo_canvas.create_arc(
            9, 12, 33, 30, start=0, extent=180, style="arc", outline=ROSE, width=2
        )
        logo_canvas.create_arc(
            9, 12, 33, 30, start=180, extent=180, style="arc", outline=ROSE, width=2
        )
        logo_canvas.create_oval(16, 16, 26, 26, fill=GOLD, outline="")
        logo_canvas.create_oval(19, 19, 23, 23, fill="#F8F5F2", outline="")

        text_col = ctk.CTkFrame(brand, fg_color="transparent")
        text_col.pack(side="left", pady=8)
        ctk.CTkLabel(
            text_col, text="ParkEye", font=("Georgia", 21, "bold"), text_color="#F8F5F2"
        ).pack(anchor="w")
        ctk.CTkLabel(
            text_col, text="SMART PARKING", font=("Arial", 8, "bold"), text_color=GOLD
        ).pack(anchor="w")

    def _build_layout(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        bar = ctk.CTkFrame(self, fg_color=BAR, corner_radius=0, height=62)
        bar.grid(row=0, column=0, sticky="ew")
        bar.grid_propagate(False)
        bar.pack_propagate(False)

        self._build_brand_logo(bar)

        tabs = ctk.CTkFrame(bar, fg_color="transparent")
        tabs.pack(side="left", padx=8)
        self.nav_buttons = {}
        for name in PAGES:
            button = ctk.CTkButton(
                tabs,
                text=name,
                width=max(72, len(name) * 7 + 14),
                height=34,
                corner_radius=17,
                fg_color="transparent",
                hover_color=BAR_HOVER,
                text_color="#E9DCE1",
                font=("Arial", 12, "bold"),
                command=lambda page=name: self.show_page(page),
            )
            button.pack(side="left", padx=1, pady=14)
            self.nav_buttons[name] = button


        self.user_label = ctk.CTkLabel(
            bar, text="", font=("Arial", 12, "bold"), text_color=GOLD
        )
        self.user_label.pack(side="right", padx=24)

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.grid(row=1, column=0, sticky="nsew", padx=20, pady=(12, 8))
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=1)

        self.page_container = ctk.CTkFrame(body, fg_color="transparent")
        self.page_container.grid(row=0, column=0, sticky="nsew")

        footer = ctk.CTkFrame(body, fg_color="transparent")
        footer.grid(row=1, column=0, sticky="ew", pady=(8, 0))

        # De la droite vers la gauche : Déconnexion, horloge
        self.logout_button = ctk.CTkButton(
            footer, text="Déconnexion", width=96, height=30, corner_radius=15,
            fg_color=ROSE, hover_color=ROSE_HOVER, font=("Arial", 11, "bold"),
            command=self.logout,
        )
        self.logout_button.pack(side="right", padx=(8, 0))
        self.clock_label = ctk.CTkLabel(
            footer, text="", font=("Arial", 12, "bold"), text_color=MUTED
        )
        self.clock_label.pack(side="right", padx=(0, 14))

        self.banner = ctk.CTkLabel(
            footer, text="", height=32, corner_radius=10, fg_color="transparent",
            font=("Arial", 12, "bold"), anchor="w",
        )
        self.banner.pack(side="left", fill="x", expand=True)

    def _open_login(self):
        auth.LoginWindow(self, on_success=self._on_login_success, on_cancel=self.on_close)

    def _on_login_success(self, username, role):
        self.current_user = username
        self.current_role = role
        is_admin = role == auth.ROLE_ADMIN
        for page, button in self.nav_buttons.items():
            button.pack_forget()
            if page in ADMIN_PAGES and not is_admin:
                continue
            button.pack(side="left", padx=1, pady=14)
        label = "Administrateur" if is_admin else "Opérateur"
        self.user_label.configure(text="Admin" if is_admin else "Opérateur")
        self.deiconify()
        self.show_page("Tableau de bord")
        self.set_status(f"Bienvenue {username} ({label}).", "success")

    def logout(self):
        if not messagebox.askyesno("Déconnexion", "Voulez-vous vous déconnecter ?"):
            return
        self.stop_camera()
        self.auto_var.set(False)
        self.current_user = None
        self.current_role = None
        self.current_plate = None
        self.last_result = None
        self.user_label.configure(text="")
        self.withdraw()
        self.after(100, self._open_login)

    def _tick_clock(self):
        if self._closed:
            return
        self.clock_label.configure(text=datetime.now().strftime("%d/%m/%Y  %H:%M:%S"))
        self._clock_job = self.after(1000, self._tick_clock)

    def show_page(self, name):
        if name not in PAGES:
            return
        if name in ADMIN_PAGES and self.current_role != auth.ROLE_ADMIN:
            self.set_status("Accès réservé à l'Administrateur.", "error")
            return

        for child in self.page_container.winfo_children():
            child.destroy()
        self._reset_widget_refs()

        self.current_page = name
        for page, button in self.nav_buttons.items():
            button.configure(fg_color=ROSE if page == name else "transparent")

        {
            "Tableau de bord": self.render_dashboard_page,
            "Caméras": self.render_cameras_page,
            "Historique": self.render_history_page,
            "Pointages": self.render_pointages_page,
            "Abonnés / VIP": self.render_vip_page,
            "Rapports": self.render_reports_page,
            "Paramètres": self.render_settings_page,
            "À propos": self.render_about_page,
        }[name]()

    def create_header(self, title, subtitle=""):
        header = ctk.CTkFrame(self.page_container, fg_color="transparent")
        header.pack(fill="x", pady=(0, 10))
        ctk.CTkLabel(
            header, text=title, font=("Georgia", 22, "bold"), text_color=TEXT
        ).pack(side="left")
        if subtitle:
            ctk.CTkLabel(
                header, text="   " + subtitle, font=("Arial", 12), text_color=MUTED
            ).pack(side="left", pady=(6, 0))
        return header

    def _card(self, parent, **pack_kwargs):
        card = ctk.CTkFrame(
            parent, fg_color=CARD, corner_radius=16, border_width=1, border_color=BORDER
        )
        if pack_kwargs:
            card.pack(**pack_kwargs)
        return card

    def set_status(self, text, kind="info"):
        palette = {
            "success": (GREEN_LIGHT, GREEN),
            "error": (RED_LIGHT, RED),
            "warning": (GOLD_LIGHT, GOLD),
            "info": (ROSE_LIGHT, BAR),
        }
        bg, fg = palette.get(kind, palette["info"])
        if _alive(self.banner):
            self.banner.configure(text="   " + text, fg_color=bg, text_color=fg)
        if self._status_job is not None:
            try:
                self.after_cancel(self._status_job)
            except Exception:
                pass
        self._status_job = self.after(9000, self._clear_status)

    def _clear_status(self):
        self._status_job = None
        if not self._closed and _alive(self.banner):
            self.banner.configure(text="", fg_color="transparent")

    # ======================================================================
    # Tableaux
    # ======================================================================

    def _table_header(self, parent, columns):
        row = ctk.CTkFrame(parent, fg_color=ROSE_LIGHT, corner_radius=8, height=32)
        row.pack(fill="x", pady=(0, 4))
        for label, width in columns:
            ctk.CTkLabel(
                row, text=label, width=width, anchor="w",
                font=("Arial", 11, "bold"), text_color=BAR,
            ).pack(side="left", padx=(8, 0), pady=5)

    def _table_row(self, parent, cells, columns, actions=None):
        """cells : (texte, couleur, police) ; actions : (texte, commande, couleur)."""

        row = ctk.CTkFrame(parent, fg_color=CARD, corner_radius=8, border_width=1, border_color=BORDER)
        row.pack(fill="x", pady=2)
        for (text, color, weight), (_, width) in zip(cells, columns):
            if text in ("Terminé", "En cours"):
                chip_bg, chip_fg = (GREEN_LIGHT, GREEN) if text == "Terminé" else (GOLD_LIGHT, GOLD)
                holder = ctk.CTkFrame(row, fg_color="transparent", width=width, height=30)
                holder.pack(side="left", padx=(8, 0), pady=4)
                holder.pack_propagate(False)
                ctk.CTkLabel(
                    holder, text=text, fg_color=chip_bg, text_color=chip_fg,
                    corner_radius=10, width=78, font=("Arial", 11, "bold"),
                ).pack(anchor="w")
                continue
            ctk.CTkLabel(
                row, text=text, width=width, anchor="w", text_color=color,
                font=("Arial", 12, weight),
            ).pack(side="left", padx=(8, 0), pady=6)

        if actions:
            holder = ctk.CTkFrame(row, fg_color="transparent")
            holder.pack(side="left", padx=(8, 4))
            for text, command, color in actions:
                ctk.CTkButton(
                    holder, text=text, width=64, height=26, corner_radius=8,
                    fg_color=color, hover_color=ROSE_HOVER, font=("Arial", 11, "bold"),
                    command=command,
                ).pack(side="left", padx=2)
        return row

    @staticmethod
    def _inside_duration(passage):
        entry = datetime.strptime(passage["entry_time"], database.TIME_FORMAT)
        return int((datetime.now() - entry).total_seconds())

    def _fee_cell(self, passage):
        inside = passage["exit_time"] is None
        fee = passage.get("fee_tnd") or 0.0
        if inside:
            return ("—", MUTED, "bold")
        if fee == 0.0:
            return ("Gratuit", GREEN, "bold")
        return (f"{fee:.2f} DT", TEXT, "bold")

    def _passage_cells(self, p):
        inside = p["exit_time"] is None
        duration = (
            database.format_duration_human(self._inside_duration(p))
            if inside
            else database.format_duration_human(p.get("duration_seconds"))
        )
        return [
            (str(p["id"]), MUTED, "normal"),
            (database.display_date(p["entry_time"]), TEXT, "normal"),
            (display_plate(p["plate"]), TEXT, "bold"),
            (database.display_clock(p["entry_time"]), TEXT, "normal"),
            ("—" if inside else database.display_clock(p["exit_time"]), TEXT, "normal"),
            (duration, TEXT, "normal"),
            self._fee_cell(p),
            ("En cours" if inside else "Terminé", TEXT, "bold"),
        ]

    PASSAGE_COLUMNS = [
        ("#", 40), ("Date", 90), ("Immatriculation", 170), ("Entrée", 80),
        ("Sortie", 80), ("Durée", 90), ("Tarif", 90), ("Statut", 100),
    ]

    # ======================================================================
    # Page : Tableau de bord
    # ======================================================================

    def _kpi_card(self, parent, title, color, tint):
        card = ctk.CTkFrame(
            parent, fg_color=tint, corner_radius=14, border_width=1, border_color=BORDER
        )
        card.pack(side="left", expand=True, fill="both", padx=5)
        ctk.CTkLabel(card, text=title, text_color=MUTED, font=("Arial", 11, "italic")).pack(
            anchor="w", padx=16, pady=(12, 2)
        )
        value = ctk.CTkLabel(card, text="-", text_color=color, font=("Arial", 25, "bold"))
        value.pack(anchor="w", padx=16, pady=(0, 10))
        return value

    def _build_kpi_strip(self):
        strip = ctk.CTkFrame(self.page_container, fg_color="transparent", height=104)
        strip.pack(fill="x", pady=(0, 10))
        strip.pack_propagate(False)

        gauge_card = self._card(strip)
        gauge_card.pack(side="left", fill="y", padx=(0, 5))
        self.gauge_canvas = tk.Canvas(gauge_card, width=90, height=90, bg=CARD, highlightthickness=0)
        self.gauge_canvas.pack(side="left", padx=(10, 4), pady=6)
        info = ctk.CTkFrame(gauge_card, fg_color="transparent")
        info.pack(side="left", padx=(4, 16))
        ctk.CTkLabel(info, text="Occupation", text_color=MUTED, font=("Arial", 11, "italic")).pack(
            anchor="w", pady=(18, 0)
        )
        self.gauge_text = ctk.CTkLabel(info, text="-", text_color=BAR, font=("Arial", 14, "bold"))
        self.gauge_text.pack(anchor="w")

        self.stat_labels = {
            "entries": self._kpi_card(strip, "Entrées aujourd'hui", GREEN, CARD),
            "exits": self._kpi_card(strip, "Sorties aujourd'hui", ROSE_HOVER, ROSE_LIGHT),
            "revenue": self._kpi_card(strip, "Recettes aujourd'hui", GOLD, CARD),
        }
        self.refresh_stats()

    def _draw_gauge(self, inside, capacity):
        canvas = self.gauge_canvas
        if not _alive(canvas):
            return
        canvas.delete("all")
        ratio = min(1.0, inside / capacity) if capacity else 0.0
        color = GREEN if ratio < 0.7 else (GOLD if ratio < 0.9 else RED)
        box = (10, 10, 80, 80)
        canvas.create_arc(*box, start=90, extent=359.9, style="arc", width=11, outline=ROSE_LIGHT)
        if ratio > 0:
            canvas.create_arc(
                *box, start=90, extent=-359.9 * ratio, style="arc", width=11, outline=color
            )
        canvas.create_text(45, 45, text=f"{ratio * 100:.0f}%", fill=BAR, font=("Arial", 13, "bold"))

    def refresh_stats(self):
        stats = database.get_summary_stats()
        cfg = self.settings
        if _alive(self.gauge_canvas):
            self._draw_gauge(stats["inside"], cfg["capacity"])
        if _alive(self.gauge_text):
            free = max(0, cfg["capacity"] - stats["inside"])
            self.gauge_text.configure(text=f"{stats['inside']} / {cfg['capacity']}  ·  {free} libres")
        values = {
            "entries": str(stats["entries_today"]),
            "exits": str(stats["exits_today"]),
            "revenue": f"{stats['revenue_today']:.2f} DT",
        }
        for key, text in values.items():
            label = self.stat_labels.get(key)
            if _alive(label):
                label.configure(text=text)

    def render_dashboard_page(self):
        self.create_header("Tableau de bord", "Lecture de plaque en direct et pointage")
        self._build_kpi_strip()

        middle = ctk.CTkFrame(self.page_container, fg_color="transparent")
        middle.pack(fill="both", expand=True)
        middle.grid_columnconfigure(0, weight=5)
        middle.grid_columnconfigure(1, weight=3)
        middle.grid_rowconfigure(0, weight=1)

        cam_card = self._card(middle)
        cam_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self._build_camera_card(cam_card, size=(620, 325))

        plate_card = self._card(middle)
        plate_card.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        self._build_plate_card(plate_card)

        self._refresh_plate_card()
        self._draw_barrier()
        self._refresh_camera_buttons()

    def refresh_dashboard_table(self):
        """No-op kept for compatibility when passages are updated."""

        return

    # ---- Carte caméra ------------------------------------------------------

    def _build_camera_card(self, card, size):
        self._video_size = size

        top = ctk.CTkFrame(card, fg_color="transparent")
        top.pack(fill="x", padx=16, pady=(10, 6))
        ctk.CTkLabel(
            top, text="Caméra", font=("Arial", 14, "bold"), text_color=TEXT
        ).pack(side="left")
        self.cam_status_label = ctk.CTkLabel(
            top, text="● Arrêtée", font=("Arial", 11, "bold"), text_color=MUTED
        )
        self.cam_status_label.pack(side="right")

        self.video_label = ctk.CTkLabel(
            card,
            text="Caméra arrêtée\nClique sur « Démarrer » ou « Importer une image »",
            width=size[0], height=size[1], fg_color=BAR, text_color="#D8B9C5",
            corner_radius=12, font=("Arial", 12),
        )
        self.video_label.pack(padx=16, pady=(0, 8))

        row1 = ctk.CTkFrame(card, fg_color="transparent")
        row1.pack(fill="x", padx=16, pady=(0, 6))
        row1_center = ctk.CTkFrame(row1, fg_color="transparent")
        row1_center.pack(anchor="center")
        self.cam_button = ctk.CTkButton(
            row1_center, text="Démarrer", width=130, height=34, fg_color=ROSE, hover_color=ROSE_HOVER,
            font=("Arial", 12, "bold"), command=self.toggle_camera,
        )
        self.cam_button.pack(side="left", padx=5)
        ctk.CTkButton(
            row1_center, text="Capturer", width=110, height=34, fg_color=BAR, hover_color=BAR_HOVER,
            font=("Arial", 12, "bold"), command=self.capture_action,
        ).pack(side="left", padx=5)
        ctk.CTkButton(
            row1_center, text="Importer une image", width=150, height=34, fg_color=GOLD,
            hover_color=GOLD_HOVER, font=("Arial", 12, "bold"), command=self.import_image_action,
        ).pack(side="left", padx=5)

        row2 = ctk.CTkFrame(card, fg_color="transparent")
        row2.pack(fill="x", padx=16, pady=(0, 6))
        ctk.CTkButton(
            row2, text="↳  ENTRÉE", height=38, fg_color=GREEN, hover_color=GREEN_HOVER,
            font=("Arial", 13, "bold"),
            command=lambda: self.apply_pointage(self.current_plate, "Entrée"),
        ).pack(side="left", expand=True, fill="x", padx=(0, 4))
        ctk.CTkButton(
            row2, text="↲  SORTIE", height=38, fg_color=RED, hover_color=RED_HOVER,
            font=("Arial", 13, "bold"),
            command=lambda: self.apply_pointage(self.current_plate, "Sortie"),
        ).pack(side="left", expand=True, fill="x", padx=(4, 0))

        row3 = ctk.CTkFrame(card, fg_color="transparent")
        row3.pack(fill="x", padx=16, pady=(0, 10))
        ctk.CTkSwitch(
            row3, text="Pointage automatique", variable=self.auto_var, progress_color=ROSE,
            font=("Arial", 12), command=self._on_auto_toggle,
        ).pack(side="left")
        ctk.CTkSegmentedButton(
            row3, values=["Entrée", "Sortie"], variable=self.direction_var,
            selected_color=ROSE, selected_hover_color=ROSE_HOVER, unselected_color=ROSE_LIGHT,
            text_color=TEXT, width=150, command=lambda _v: self.voter.reset(),
        ).pack(side="right")
        ctk.CTkLabel(
            row3, text="Sens auto :", font=("Arial", 11), text_color=MUTED
        ).pack(side="right", padx=8)

    def _refresh_camera_buttons(self):
        running = self.cap is not None
        if _alive(self.cam_button):
            self.cam_button.configure(text="Arrêter" if running else "Démarrer")
        if _alive(self.cam_status_label):
            self.cam_status_label.configure(
                text="● En direct" if running else "● Arrêtée",
                text_color=GREEN if running else MUTED,
            )

    # ---- Carte plaque ------------------------------------------------------

    def _build_plate_card(self, card):
        ctk.CTkLabel(
            card, text="Plaque lue", font=("Arial", 14, "bold"), text_color=TEXT
        ).pack(anchor="w", padx=16, pady=(10, 4))

        self.plate_label = ctk.CTkLabel(
            card,
            text=_tunis_plate_label(self.current_plate),
            fg_color=ROSE_LIGHT, text_color=BAR, font=("Arial", 21, "bold"),
            corner_radius=10, height=52,
        )
        self.plate_label.pack(fill="x", padx=14, pady=(0, 4))
        ctk.CTkFrame(card, height=2, fg_color=GOLD, corner_radius=2).pack(fill="x", padx=20, pady=(0, 4))

        self.conf_label = ctk.CTkLabel(card, text="Confiance : -", font=("Arial", 11), text_color=MUTED)
        self.conf_label.pack(anchor="w", padx=16)

        previews = ctk.CTkFrame(card, fg_color="transparent")
        previews.pack(fill="x", padx=14, pady=(6, 4))
        for attr, title in (("crop_label", "Plaque extraite"), ("enhanced_label", "Image améliorée")):
            col = ctk.CTkFrame(previews, fg_color="transparent")
            col.pack(side="left", expand=True, fill="x", padx=3)
            ctk.CTkLabel(col, text=title, font=("Arial", 10), text_color=MUTED).pack()
            label = ctk.CTkLabel(
                col, text="-", width=150, height=50, fg_color=BG, corner_radius=8, text_color=MUTED
            )
            label.pack()
            setattr(self, attr, label)

        ctk.CTkLabel(
            card, text="Barrière automatique", font=("Arial", 12, "bold"), text_color=TEXT
        ).pack(anchor="w", padx=16, pady=(8, 0))
        self.barrier_canvas = tk.Canvas(card, width=300, height=78, bg=CARD, highlightthickness=0)
        self.barrier_canvas.pack(padx=14)
        self.barrier_text = ctk.CTkLabel(card, text="", font=("Arial", 11, "bold"))
        self.barrier_text.pack(pady=(0, 10))

    def _refresh_plate_card(self):
        result = self.last_result or {}
        if _alive(self.plate_label):
            if self.current_plate:
                text = _tunis_plate_label(self.current_plate)
            elif self.last_result is not None:
                text = "Plaque non lue"
            else:
                text = f"--- {TUNIS} ---"
            self.plate_label.configure(text=text)
        if _alive(self.conf_label):
            conf = self.last_confidence
            self.conf_label.configure(
                text=f"Confiance OCR : {conf * 100:.0f} %" if conf else "Confiance : -"
            )
        for attr, key, size in (("crop_label", "crop", (150, 50)), ("enhanced_label", "enhanced", (150, 50))):
            label = getattr(self, attr)
            image = _to_ctk_image(result.get(key), size)
            if _alive(label) and image is not None:
                self._image_refs[attr] = image
                label.configure(image=image, text="")
        if _alive(self.log_box):
            self.log_box.configure(state="normal")
            self.log_box.delete("1.0", "end")
            self.log_box.insert("end", result.get("raw_log") or "Aucune lecture pour le moment.")
            self.log_box.configure(state="disabled")
        if _alive(self.live_info_label):
            self.live_info_label.configure(
                text=f"Véhicules : {len(self._live_boxes)}  ·  Plaques : {len(self._live_plate_boxes)}"
            )

    # ---- Barrière ----------------------------------------------------------

    def _draw_barrier(self):
        canvas = self.barrier_canvas
        if not _alive(canvas):
            return
        canvas.delete("all")
        opened = self.barrier_state == "open"
        canvas.create_line(20, 72, 280, 72, fill=BORDER, width=3)
        canvas.create_rectangle(30, 36, 50, 72, fill=BAR, outline="")
        pivot = (40, 42)
        length = 220
        angle = math.radians(65 if opened else 0)
        end = (pivot[0] + length * math.cos(angle), pivot[1] - length * math.sin(angle))
        canvas.create_line(*pivot, *end, fill=ROSE, width=9, capstyle="round")
        for i in range(1, 6):
            t = i / 6.0
            x = pivot[0] + (end[0] - pivot[0]) * t
            y = pivot[1] + (end[1] - pivot[1]) * t
            canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill="#FFFFFF", outline="")
        canvas.create_oval(34, 26, 46, 38, fill=GREEN if opened else RED, outline="")
        if _alive(self.barrier_text):
            self.barrier_text.configure(
                text="Barrière OUVERTE" if opened else "Barrière fermée",
                text_color=GREEN if opened else MUTED,
            )

    def open_barrier(self, seconds=5):
        self.barrier_state = "open"
        self._draw_barrier()
        if self._barrier_job is not None:
            try:
                self.after_cancel(self._barrier_job)
            except Exception:
                pass
        self._barrier_job = self.after(int(seconds * 1000), self.close_barrier)

    def close_barrier(self):
        self._barrier_job = None
        self.barrier_state = "closed"
        if not self._closed:
            self._draw_barrier()

    def _beep(self, kind="ok"):
        if not self.settings.get("sound_enabled"):
            return

        def play():
            try:
                if winsound is None:
                    return
                if kind == "ok":
                    winsound.Beep(880, 140)
                else:
                    for _ in range(3):
                        winsound.Beep(320, 260)
            except Exception:
                pass

        threading.Thread(target=play, daemon=True).start()

    # ======================================================================
    # Caméra, détection et OCR en direct
    # ======================================================================

    def toggle_camera(self):
        if self.cap is not None:
            self.stop_camera()
        else:
            self.start_camera()

    def start_camera(self):
        if self.cap is not None:
            return
        index = self.settings.get("camera_index", 0)
        if sys.platform.startswith("win"):
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            cap.release()
            self.set_status(
                f"Impossible d'ouvrir la caméra {index}. Verifie qu'elle est branchee et libre.", "error"
            )
            return
        self.cap = cap
        self._refresh_camera_buttons()
        self._camera_loop()

    def stop_camera(self, update_ui=True):
        if self._camera_job is not None:
            try:
                self.after_cancel(self._camera_job)
            except Exception:
                pass
            self._camera_job = None
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        self._live_boxes = []
        self._live_plate_boxes = []
        self._live_plate_text = None
        if update_ui and not self._closed:
            self._refresh_camera_buttons()
            if _alive(self.video_label):
                blank = ctk.CTkImage(Image.new("RGB", (2, 2), BAR), size=self._video_size)
                self._image_refs["video"] = blank
                self.video_label.configure(image=blank, text="Caméra arrêtée")

    def _camera_loop(self):
        if self._closed or self.cap is None:
            return
        ok, frame = self.cap.read()
        if ok and frame is not None:
            self.last_frame = frame
            self._maybe_live_detect(frame)
            if time.monotonic() < self._frozen_until and self._frozen_frame is not None:
                self._show_frame(self._frozen_frame)
            else:
                self._show_frame(self._annotate_live(frame))
        self._camera_job = self.after(30, self._camera_loop)

    def _annotate_live(self, frame):
        """Dessine vehicules, plaques et derniere plaque lue sur l'image en direct."""

        image = frame.copy()
        for x1, y1, x2, y2 in self._live_boxes:
            cv2.rectangle(image, (x1, y1), (x2, y2), BGR_VEHICLE, 2)
            cv2.putText(
                image, "VEHICULE", (x1, max(20, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, BGR_VEHICLE, 2,
            )
        for x1, y1, x2, y2 in self._live_plate_boxes:
            cv2.rectangle(image, (x1, y1), (x2, y2), BGR_PLATE, 3)
            label = "LICENSE PLATE"
            fresh = (
                self._live_plate_text
                and time.monotonic() - self._live_plate_time < PLATE_TEXT_TTL
            )
            parts = split_plate(self._live_plate_text) if fresh else None
            if parts:
                label = f"{parts[0]} TN {parts[1]}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            ty = max(th + 8, y1 - 8)
            cv2.rectangle(image, (x1, ty - th - 6), (x1 + tw + 10, ty + 4), BGR_PLATE, -1)
            cv2.putText(
                image, label, (x1 + 5, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
            )
            break
        return image

    def _show_frame(self, frame):
        if not _alive(self.video_label):
            return
        ctk_image = _to_ctk_image(frame, self._video_size)
        if ctk_image is None:
            return
        self._image_refs["video"] = ctk_image
        self.video_label.configure(image=ctk_image, text="")

    def _maybe_live_detect(self, frame):
        now = time.monotonic()
        if self.vehicle_model is None or self._live_busy or self._analyzing:
            return
        if now - self._last_live_time < LIVE_DETECT_EVERY:
            return
        self._last_live_time = now
        self._live_busy = True
        snapshot = frame.copy()
        require_vehicle = bool(self.settings.get("require_vehicle", False))

        def work():
            payload = {"vehicles": [], "plates": [], "plate": None}
            if self._model_lock.acquire(blocking=False):
                try:
                    vehicles, _ = detector.detect_vehicles(snapshot, self.vehicle_model, conf=0.2)
                    payload["vehicles"] = vehicles
                    if self.plate_model is not None:
                        plates, _ = detector.detect_plates(
                            snapshot, self.plate_model, vehicles,
                            require_vehicle=require_vehicle, conf=0.18,
                        )
                        payload["plates"] = [p["box"] for p in plates]
                        if plates:
                            x1, _y1, x2, _y2 = plates[0]["box"]
                            crop = plates[0]["crop"]
                            enhanced = plate_ocr.preprocess_plate(crop)
                            payload.update(crop=crop, enhanced=enhanced)
                            if x2 - x1 >= MIN_PLATE_WIDTH:
                                text, conf = plate_ocr.read_plate_detailed(crop)
                                if text and is_valid_plate(text):
                                    payload.update(
                                        plate=text,
                                        confidence=conf,
                                        raw_log=plate_ocr.last_raw_reading,
                                    )
                except Exception:
                    pass
                finally:
                    self._model_lock.release()
            self._queue.put(("live", snapshot, payload, None))

        threading.Thread(target=work, daemon=True).start()

    def _start_analysis(self, frame, source):
        if self._analyzing:
            return False
        if self.vehicle_model is None or self.plate_model is None:
            self.set_status("Modeles YOLO non charges : analyse impossible.", "error")
            return False
        self._analyzing = True
        snapshot = frame.copy()
        require_vehicle = bool(self.settings.get("require_vehicle", False))

        def work():
            try:
                with self._model_lock:
                    result = detector.analyze_single_image(
                        snapshot, self.vehicle_model, self.plate_model,
                        require_vehicle=require_vehicle,
                    )
                self._queue.put((source, snapshot, result, None))
            except Exception as exc:
                self._queue.put((source, snapshot, None, exc))

        threading.Thread(target=work, daemon=True).start()
        return True

    def _poll_results(self):
        if self._closed:
            return
        try:
            while True:
                source, frame, payload, error = self._queue.get_nowait()
                if source == "live":
                    self._handle_live_payload(frame, payload)
                    continue

                self._analyzing = False
                if error is not None:
                    self.set_status(f"Erreur d'analyse : {error}", "error")
                    continue

                self.last_capture_frame = frame
                self._apply_capture_result(payload)
                if payload.get("plate"):
                    self.set_status(
                        f"Plaque lue : {_tunis_plate_label(payload['plate'])}. Clique sur ENTRÉE ou SORTIE.",
                        "success",
                    )
                elif payload.get("vehicle_count", 0) == 0:
                    self.set_status("Aucune voiture détectée sur cette image.", "warning")
                else:
                    self.set_status(
                        "Voiture détectée mais plaque illisible. Réessaie avec une image plus nette.",
                        "warning",
                    )
        except queue.Empty:
            pass
        self._poll_job = self.after(100, self._poll_results)

    def _handle_live_payload(self, frame, payload):
        self._live_busy = False
        self._live_boxes = payload.get("vehicles") or []
        self._live_plate_boxes = payload.get("plates") or []

        text = payload.get("plate")
        if text and is_valid_plate(text):
            self._live_plate_text = text
            self._live_plate_time = time.monotonic()
            result = {
                "plate": text,
                "confidence": payload.get("confidence", 0.0),
                "crop": payload.get("crop"),
                "enhanced": payload.get("enhanced"),
                "raw_log": payload.get("raw_log"),
                "annotated": None,
                "vehicle_count": len(self._live_boxes),
            }
            self.last_capture_frame = frame
            self._apply_capture_result(result)
            if self.auto_var.get():
                self._handle_auto_result(result, frame)
        elif payload.get("crop") is not None or self._live_boxes or self._live_plate_boxes:
            if self.last_result is None:
                self.last_result = {}
            if payload.get("crop") is not None:
                self.last_result["crop"] = payload.get("crop")
                self.last_result["enhanced"] = payload.get("enhanced")
            if payload.get("raw_log"):
                self.last_result["raw_log"] = payload.get("raw_log")
            self._refresh_plate_card()

    def _handle_auto_result(self, result, frame):
        plate = result.get("plate")
        if not plate:
            return
        confirmed = self.voter.add(plate)
        if confirmed is None:
            self.set_status(
                f"Lecture {self.voter.last_count}/{self.settings['votes_needed']} : {_tunis_plate_label(plate)}",
                "info",
            )
            return
        last_plate, last_time = self._last_auto
        now = time.monotonic()
        if last_plate and similar_plates(last_plate, confirmed) and now - last_time < AUTO_COOLDOWN:
            return
        self._last_auto = (confirmed, now)
        self.apply_pointage(confirmed, self.direction_var.get(), frame=frame)

    def _apply_capture_result(self, result):
        """Affiche le résultat d'une analyse (plaque, aperçus, journal OCR)."""

        self.last_result = result
        plate = result.get("plate")
        self.current_plate = plate if plate and is_valid_plate(plate) else None
        self.last_confidence = float(result.get("confidence") or 0.0)

        annotated = result.get("annotated")
        if annotated is not None:
            self._frozen_frame = annotated
            self._frozen_until = time.monotonic() + FREEZE_SECONDS
            if self.cap is None:
                self._show_frame(annotated)
        self._refresh_plate_card()

    def capture_action(self):
        if self.last_frame is None or self.cap is None:
            self.set_status("Démarre la caméra d'abord, ou utilise « Importer une image ».", "warning")
            return
        if self._start_analysis(self.last_frame, "capture"):
            self.set_status("Analyse de l'image en cours...", "info")
        else:
            self.set_status("Analyse déjà en cours...", "info")

    def import_image_action(self):
        path = filedialog.askopenfilename(
            title="Choisir une image de voiture",
            initialdir=str(ROOT),
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp"), ("Tous les fichiers", "*.*")],
        )
        if path:
            self.analyze_image_file(path)

    def analyze_image_file(self, path):
        try:
            pil = Image.open(path).convert("RGB")
        except Exception as exc:
            self.set_status(f"Image illisible : {exc}", "error")
            return
        frame = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        self.last_frame = frame
        if self._start_analysis(frame, "capture"):
            self.set_status("Analyse de l'image en cours...", "info")

    def _on_auto_toggle(self):
        self.voter.reset()
        if self.auto_var.get() and self.cap is None:
            self.set_status("Pointage automatique : démarre la caméra pour l'activer.", "warning")
        elif self.auto_var.get():
            self.set_status(f"Pointage automatique activé (sens : {self.direction_var.get()}).", "success")

    # ======================================================================
    # Pointage
    # ======================================================================

    def _save_capture(self, frame):
        if frame is None:
            return None
        try:
            CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
            path = CAPTURES_DIR / datetime.now().strftime("passage_%Y%m%d_%H%M%S_%f.jpg")
            Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).save(path, quality=85)
            return path.relative_to(ROOT).as_posix()
        except Exception:
            return None

    def _save_ticket(self, passage):
        known = database.get_known_vehicle(passage["plate"])
        TICKETS_DIR.mkdir(parents=True, exist_ok=True)
        path = TICKETS_DIR / f"ticket_{passage['id']}.txt"
        path.write_text(database.build_ticket_text(passage, known), encoding="utf-8")
        return path

    def apply_pointage(self, plate, mode="Entrée", frame=None):
        """Enregistre une entrée ou une sortie. Retourne (statut, passage)."""

        normalized = normalize_plate_input(plate) if plate else None
        if normalized is None:
            self.set_status(
                "Plaque absente ou invalide : lis une plaque ou saisis-la (ex : 153 3217).", "error"
            )
            return "invalid", None

        cfg = self.settings = database.get_settings()
        if frame is None:
            frame = self.last_capture_frame
        image_path = self._save_capture(frame)
        shown = _tunis_plate_label(normalized)

        if mode == "Entrée":
            status, passage = database.register_entry(
                normalized, capacity=cfg["capacity"], image_path=image_path
            )
        else:
            status, passage = database.register_exit(
                normalized, hourly_rate=cfg["hourly_rate"],
                free_minutes=cfg["free_minutes"], image_path=image_path,
            )

        if status not in ("entry", "exit") and image_path:
            try:
                (ROOT / image_path).unlink()
            except OSError:
                pass

        if status == "entry":
            known = database.get_known_vehicle(normalized)
            tag = f" ({known['category']})" if known else ""
            inside = database.count_inside()
            self.set_status(
                f"Entrée enregistrée : {shown}{tag}  -  {inside}/{cfg['capacity']} places occupées", "success"
            )
            self.open_barrier()
            self._beep("ok")
        elif status == "exit":
            self._save_ticket(passage)
            fee = passage.get("fee_tnd") or 0.0
            fee_text = "Gratuit" if fee == 0 else f"{fee:.2f} DT à payer"
            duration = database.format_duration_human(passage["duration_seconds"])
            self.set_status(
                f"Sortie enregistrée : {shown}  -  durée {duration}  -  {fee_text}", "success"
            )
            self.open_barrier()
            self._beep("ok")
            if cfg["auto_ticket"]:
                self.show_ticket(passage["id"])
        elif status == "already_inside":
            self.set_status(
                f"{shown} est déjà dans le parking (entrée du {database.display_time(passage['entry_time'])}).",
                "warning",
            )
        elif status == "full":
            self.set_status(f"Parking complet ({cfg['capacity']} places) : entrée refusée.", "error")
            self._beep("alarm")
        elif status == "blocked":
            self.set_status(
                f"ACCES REFUSE : {shown} est en Liste Noire ({passage.get('owner_name', '')}).", "error"
            )
            self._beep("alarm")
        elif status == "no_entry":
            self.set_status(f"Aucune entrée en cours pour {shown} : sortie impossible.", "warning")

        self._after_data_change()
        return status, passage

    def _after_data_change(self):
        """Rafraîchit la page courante après une modification de la base."""

        if self.current_page == "Tableau de bord":
            self.refresh_stats()
            self.refresh_dashboard_table()
        elif self.current_page:
            page = self.current_page
            self.after(
                60,
                lambda: self.show_page(page) if self.current_page == page and not self._closed else None,
            )

    # ======================================================================
    # Tickets
    # ======================================================================

    def show_ticket(self, passage_id):
        passage = self._get_passage(passage_id)
        if passage is None:
            self.set_status("Ticket introuvable.", "error")
            return
        known = database.get_known_vehicle(passage["plate"])
        inside = passage["exit_time"] is None
        fee = passage.get("fee_tnd") or 0.0
        ticket_plate = _tunis_plate_label(passage["plate"])

        window = ctk.CTkToplevel(self)
        window.title(f"Ticket n°{passage_id}")
        window.geometry("460x600")
        window.configure(fg_color=BG)
        window.after(120, window.lift)

        ctk.CTkLabel(
            window, text=ticket_plate, font=("Arial", 22, "bold"),
            text_color=BAR, fg_color=ROSE_LIGHT, corner_radius=10, height=48,
        ).pack(fill="x", padx=16, pady=(16, 8))

        if inside:
            amount, color = "En cours", GOLD
        elif fee == 0:
            amount, color = "Gratuit", GREEN
        else:
            amount, color = f"{fee:.2f} DT", RED
        ctk.CTkLabel(window, text="Montant à payer", font=("Arial", 11), text_color=MUTED).pack()
        ctk.CTkLabel(window, text=amount, font=("Arial", 30, "bold"), text_color=color).pack(pady=(0, 8))

        box = ctk.CTkTextbox(window, font=("Consolas", 11), fg_color=CARD, text_color=TEXT, wrap="none")
        box.pack(fill="both", expand=True, padx=16, pady=(0, 8))
        box.insert("end", database.build_ticket_text(passage, known))
        box.configure(state="disabled")

        buttons = ctk.CTkFrame(window, fg_color="transparent")
        buttons.pack(fill="x", padx=16, pady=(0, 16))
        ctk.CTkButton(
            buttons, text="Imprimer", fg_color=ROSE, hover_color=ROSE_HOVER,
            font=("Arial", 12, "bold"), command=lambda: self.print_ticket(passage_id),
        ).pack(side="left", expand=True, fill="x", padx=(0, 4))
        ctk.CTkButton(
            buttons, text="Enregistrer .txt", fg_color=GOLD, hover_color=GOLD_HOVER,
            font=("Arial", 12, "bold"), command=lambda: self._save_ticket_action(passage_id),
        ).pack(side="left", expand=True, fill="x", padx=4)
        ctk.CTkButton(
            buttons, text="Fermer", fg_color=BAR, hover_color=BAR_HOVER,
            font=("Arial", 12, "bold"), command=window.destroy,
        ).pack(side="left", expand=True, fill="x", padx=(4, 0))

    def _save_ticket_action(self, passage_id):
        passage = self._get_passage(passage_id)
        if passage is not None:
            path = self._save_ticket(passage)
            self.set_status(f"Ticket enregistré : exports/tickets/{path.name}", "success")

    def _ticket_html(self, passage):
        known = database.get_known_vehicle(passage["plate"])
        text = html.escape(database.build_ticket_text(passage, known))
        return (
            "<!doctype html><html><head><meta charset='utf-8'><title>Ticket ParkEye</title>"
            "<style>body{font-family:Consolas,monospace;background:#fff;margin:24px}"
            "pre{font-size:15px;line-height:1.5;border:2px dashed #B78B9B;padding:18px;"
            "display:inline-block}@media print{body{margin:0}}</style></head>"
            f"<body><pre>{text}</pre>"
            "<script>window.onload=function(){window.print();}</script></body></html>"
        )

    def print_ticket(self, passage_id):
        passage = self._get_passage(passage_id)
        if passage is None:
            return
        TICKETS_DIR.mkdir(parents=True, exist_ok=True)
        path = TICKETS_DIR / f"ticket_{passage_id}.html"
        path.write_text(self._ticket_html(passage), encoding="utf-8")
        try:
            webbrowser.open(path.resolve().as_uri())
            self.set_status("Ticket ouvert dans le navigateur : la fenêtre d'impression s'affiche.", "info")
        except Exception as exc:
            self.set_status(f"Impossible d'ouvrir le ticket : {exc}", "error")

    @staticmethod
    def _get_passage(passage_id):
        with database.connect() as connection:
            row = connection.execute("SELECT * FROM passages WHERE id = ?", (passage_id,)).fetchone()
            return dict(row) if row is not None else None

    # ======================================================================
    # Page : Caméras
    # ======================================================================

    def render_cameras_page(self):
        self.create_header("Caméras", "Flux en direct et diagnostic de la lecture de plaque")

        body = ctk.CTkFrame(self.page_container, fg_color="transparent")
        body.pack(fill="both", expand=True)
        body.grid_columnconfigure(0, weight=5)
        body.grid_columnconfigure(1, weight=3)

        cam_card = self._card(body)
        cam_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self._build_camera_card(cam_card, size=(640, 350))

        side = ctk.CTkFrame(body, fg_color="transparent")
        side.grid(row=0, column=1, sticky="nsew", padx=(8, 0))

        plate_card = self._card(side, fill="x")
        self._build_plate_card(plate_card)

        diag = self._card(side, fill="both", expand=True, pady=(10, 0))
        ctk.CTkLabel(
            diag, text="Diagnostic", font=("Arial", 14, "bold"), text_color=TEXT
        ).pack(anchor="w", padx=16, pady=(10, 2))
        self.live_info_label = ctk.CTkLabel(
            diag, text="Véhicules : 0  ·  Plaques : 0", font=("Arial", 11), text_color=MUTED
        )
        self.live_info_label.pack(anchor="w", padx=16)
        ctk.CTkLabel(
            diag, text=f"Caméra utilisée : n° {self.settings['camera_index']} (voir Paramètres)",
            font=("Arial", 11), text_color=MUTED,
        ).pack(anchor="w", padx=16)
        self.log_box = ctk.CTkTextbox(
            diag, height=70, fg_color=BG, text_color=TEXT, font=("Consolas", 10), wrap="word"
        )
        self.log_box.pack(fill="both", expand=True, padx=14, pady=(6, 6))
        ctk.CTkButton(
            diag, text="Tester avec voiture.jpg", height=30, fg_color=GOLD, hover_color=GOLD_HOVER,
            command=lambda: self.analyze_image_file(str(ROOT / "voiture.jpg")),
        ).pack(padx=14, pady=(0, 10), anchor="w")

        self._refresh_plate_card()
        self._draw_barrier()
        self._refresh_camera_buttons()

    # ======================================================================
    # Page : Historique
    # ======================================================================

    def render_history_page(self):
        self.create_header("Historique des pointages", "Recherche, filtres, détails et export")

        bar = self._card(self.page_container, fill="x", pady=(0, 10))
        row = ctk.CTkFrame(bar, fg_color="transparent")
        row.pack(fill="x", padx=14, pady=12)

        ctk.CTkEntry(
            row, textvariable=self.search_var, placeholder_text="Rechercher une plaque...",
            width=240, height=34, border_color=BORDER,
        ).pack(side="left", padx=(0, 8))
        self.search_var.trace_add("write", lambda *_: self.refresh_history_table())

        for variable, values in (
            (self.status_filter_var, ["Tous", "En cours", "Terminé"]),
            (self.date_filter_var, ["Toutes", "Aujourd'hui"]),
        ):
            ctk.CTkOptionMenu(
                row, variable=variable, values=values, width=130, height=34,
                fg_color=ROSE_LIGHT, button_color=ROSE, button_hover_color=ROSE_HOVER,
                text_color=TEXT, command=lambda _v: self.refresh_history_table(),
            ).pack(side="left", padx=4)

        ctk.CTkButton(
            row, text="Exporter CSV", width=130, height=34, fg_color=ROSE, hover_color=ROSE_HOVER,
            font=("Arial", 12, "bold"), command=self.export_csv_action,
        ).pack(side="right")

        card = self._card(self.page_container, fill="both", expand=True)
        self.history_table = ctk.CTkScrollableFrame(card, fg_color="transparent")
        self.history_table.pack(fill="both", expand=True, padx=8, pady=8)
        self.refresh_history_table()

    def refresh_history_table(self):
        if not _alive(self.history_table):
            return
        for child in self.history_table.winfo_children():
            child.destroy()
        passages = database.list_passages(
            limit=300,
            search=self.search_var.get(),
            status_filter=self.status_filter_var.get(),
            date_filter=self.date_filter_var.get(),
        )
        self._table_header(self.history_table, self.PASSAGE_COLUMNS + [("Actions", 210)])
        if not passages:
            ctk.CTkLabel(self.history_table, text="Aucun pointage trouvé.", text_color=MUTED).pack(pady=30)
            return
        for p in passages:
            actions = [
                ("Détails", lambda pid=p["id"]: self.open_passage_details(pid), ROSE),
                ("Ticket", lambda pid=p["id"]: self.show_ticket(pid), GOLD),
            ]
            if self.current_role == auth.ROLE_ADMIN:
                actions.append(
                    ("Suppr.", lambda pid=p["id"]: self.delete_passage_action(pid), RED)
                )
            self._table_row(
                self.history_table, self._passage_cells(p), self.PASSAGE_COLUMNS, actions=actions
            )

    def delete_passage_action(self, passage_id):
        if messagebox.askyesno("Supprimer", f"Supprimer le pointage n°{passage_id} ?"):
            database.delete_passage(passage_id)
            self.set_status(f"Pointage n°{passage_id} supprimé.", "info")
            self.after(40, self.refresh_history_table)

    def export_csv_action(self):
        path = EXPORTS_DIR / datetime.now().strftime("pointages_%Y%m%d_%H%M%S.csv")
        database.export_passages_csv(path)
        self.set_status(f"Export CSV créé : exports/{path.name}", "success")

    def open_passage_details(self, passage_id):
        passage = self._get_passage(passage_id)
        if passage is None:
            self.set_status("Pointage introuvable.", "error")
            return

        known = database.get_known_vehicle(passage["plate"])
        window = ctk.CTkToplevel(self)
        window.title(f"Pointage n°{passage_id}")
        window.geometry("760x520")
        window.configure(fg_color=BG)
        window.after(100, window.lift)

        left = ctk.CTkFrame(window, fg_color=CARD, corner_radius=14)
        left.pack(side="left", fill="both", expand=True, padx=(14, 7), pady=14)
        ctk.CTkLabel(
            left, text=_tunis_plate_label(passage["plate"]), font=("Arial", 22, "bold"), text_color=BAR,
            fg_color=ROSE_LIGHT, corner_radius=10, height=48,
        ).pack(fill="x", padx=14, pady=(14, 8))

        photo_label = ctk.CTkLabel(
            left, text="Pas de photo", width=300, height=200, fg_color=BG, corner_radius=10, text_color=MUTED
        )
        photo_label.pack(padx=14, pady=4)
        if passage.get("image_path"):
            path = Path(passage["image_path"])
            path = path if path.is_absolute() else ROOT / path
            if path.exists():
                try:
                    image = Image.open(path).convert("RGB")
                    image.thumbnail((300, 200))
                    ctk_image = ctk.CTkImage(light_image=image, size=image.size)
                    window._photo = ctk_image
                    photo_label.configure(image=ctk_image, text="")
                except Exception:
                    pass

        right = ctk.CTkFrame(window, fg_color=CARD, corner_radius=14)
        right.pack(side="left", fill="both", expand=True, padx=(7, 14), pady=14)
        box = ctk.CTkTextbox(right, font=("Consolas", 11), fg_color=BG, text_color=TEXT, wrap="none")
        box.pack(fill="both", expand=True, padx=12, pady=(12, 8))
        box.insert("end", database.build_ticket_text(passage, known))
        box.configure(state="disabled")
        ctk.CTkButton(
            right, text="Ticket / Imprimer", fg_color=ROSE, hover_color=ROSE_HOVER,
            command=lambda: self.show_ticket(passage_id),
        ).pack(padx=12, pady=(0, 12), anchor="e")

    # ======================================================================
    # Page : Pointages (manuel, tarification, tickets)
    # ======================================================================

    def render_pointages_page(self):
        self.create_header("Pointages", "Pointage manuel, tarification et tickets")
        cfg = database.get_settings()

        top = ctk.CTkFrame(self.page_container, fg_color="transparent")
        top.pack(fill="x", pady=(0, 10))
        top.grid_columnconfigure(0, weight=1)
        top.grid_columnconfigure(1, weight=1)

        manual = self._card(top)
        manual.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        ctk.CTkLabel(
            manual, text="Pointage manuel", font=("Arial", 14, "bold"), text_color=TEXT
        ).pack(anchor="w", padx=16, pady=(12, 6))
        ctk.CTkEntry(
            manual, textvariable=self.manual_plate_var, placeholder_text="Plaque (ex : 153 3217)",
            height=38, border_color=BORDER, font=("Arial", 14),
        ).pack(fill="x", padx=16, pady=(0, 8))
        buttons = ctk.CTkFrame(manual, fg_color="transparent")
        buttons.pack(fill="x", padx=16, pady=(0, 14))
        ctk.CTkButton(
            buttons, text="↳  ENTRÉE", height=40, fg_color=GREEN, hover_color=GREEN_HOVER,
            font=("Arial", 13, "bold"), command=lambda: self._manual_pointage("Entrée"),
        ).pack(side="left", expand=True, fill="x", padx=(0, 4))
        ctk.CTkButton(
            buttons, text="↲  SORTIE", height=40, fg_color=RED, hover_color=RED_HOVER,
            font=("Arial", 13, "bold"), command=lambda: self._manual_pointage("Sortie"),
        ).pack(side="left", expand=True, fill="x", padx=(4, 0))

        tariff = self._card(top)
        tariff.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        ctk.CTkLabel(
            tariff, text="Tarification", font=("Arial", 14, "bold"), text_color=TEXT
        ).pack(anchor="w", padx=16, pady=(12, 2))
        ctk.CTkLabel(
            tariff,
            text=(
                f"{cfg['hourly_rate']:.2f} DT / heure  ·  facturation par tranche de 30 min "
                f"({cfg['hourly_rate'] / 2:.2f} DT)  ·  {cfg['free_minutes']} min gratuites  ·  VIP / Employés gratuits"
            ),
            font=("Arial", 11), text_color=MUTED, wraplength=560, justify="left",
        ).pack(anchor="w", padx=16)

        grid = ctk.CTkFrame(tariff, fg_color="transparent")
        grid.pack(fill="x", padx=12, pady=(8, 4))
        for minutes, label in ((30, "30 min"), (60, "1 h"), (120, "2 h"), (180, "3 h"), (300, "5 h"), (1440, "24 h")):
            fee = database.compute_fee(minutes * 60, cfg["hourly_rate"], cfg["free_minutes"])
            chip = ctk.CTkFrame(grid, fg_color=GOLD_LIGHT, corner_radius=10)
            chip.pack(side="left", expand=True, fill="x", padx=3)
            ctk.CTkLabel(chip, text=label, font=("Arial", 10), text_color=MUTED).pack(pady=(4, 0))
            ctk.CTkLabel(
                chip, text="Gratuit" if fee == 0 else f"{fee:.2f} DT",
                font=("Arial", 12, "bold"), text_color=BAR,
            ).pack(pady=(0, 4))

        sim = ctk.CTkFrame(tariff, fg_color="transparent")
        sim.pack(fill="x", padx=16, pady=(4, 12))
        ctk.CTkLabel(
            sim, text="Simulateur : durée (ex : 90, 2h, 24h)", font=("Arial", 11), text_color=TEXT
        ).pack(side="left")
        ctk.CTkEntry(
            sim, textvariable=self.sim_duration_var, width=95, height=28, border_color=BORDER
        ).pack(side="left", padx=8)
        ctk.CTkButton(
            sim, text="Calculer", width=80, height=28, fg_color=ROSE, hover_color=ROSE_HOVER,
            command=self._simulate_fee,
        ).pack(side="left")
        self.sim_result_label = ctk.CTkLabel(sim, text="", font=("Arial", 13, "bold"), text_color=GOLD)
        self.sim_result_label.pack(side="left", padx=12)
        self._simulate_fee()

        card = self._card(self.page_container, fill="both", expand=True)
        tabs = ctk.CTkTabview(
            card, fg_color="transparent", segmented_button_selected_color=ROSE,
            segmented_button_selected_hover_color=ROSE_HOVER,
            segmented_button_unselected_color=ROSE_LIGHT, text_color=TEXT,
        )
        tabs.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        inside_tab = tabs.add("Dans le parking")
        tickets_tab = tabs.add("Tickets émis")

        self._render_inside_list(inside_tab, cfg)
        self._render_tickets_list(tickets_tab)

    @staticmethod
    def _parse_sim_minutes(raw_value):
        text = (raw_value or "").strip().lower().replace(",", ".").replace(" ", "")
        if not text:
            raise ValueError("empty")
        if "h" in text and not text.endswith("h"):
            parts = text.split("h", 1)
            hours = float(parts[0] or 0)
            mins = float(parts[1].rstrip("m") or 0)
            return hours * 60.0 + mins
        if text.endswith("h"):
            return float(text[:-1]) * 60.0
        return float(text)

    def _simulate_fee(self):
        if not _alive(self.sim_result_label):
            return
        cfg = self.settings
        try:
            minutes = self._parse_sim_minutes(self.sim_duration_var.get())
        except ValueError:
            self.sim_result_label.configure(text="Durée invalide (ex : 90, 2h, 24h)", text_color=RED)
            return
        mins_int = int(round(max(0.0, minutes)))
        fee = database.compute_fee(max(0.0, minutes) * 60, cfg["hourly_rate"], cfg["free_minutes"])
        amount_str = "Gratuit" if fee == 0 else f"{fee:.2f} DT"
        self.sim_result_label.configure(
            text=f"{amount_str} ({mins_int} min)",
            text_color=GREEN if fee == 0 else GOLD,
        )

    def _render_inside_list(self, parent, cfg):
        table = ctk.CTkScrollableFrame(parent, fg_color="transparent")
        table.pack(fill="both", expand=True)
        columns = [("#", 40), ("Immatriculation", 170), ("Entrée", 150), ("Durée", 110),
                   ("Montant estimé", 120), ("Catégorie", 110)]
        self._table_header(table, columns)
        inside = database.list_passages(limit=300, status_filter="En cours")
        if not inside:
            ctk.CTkLabel(table, text="Aucun véhicule dans le parking.", text_color=MUTED).pack(pady=24)
            return
        for p in inside:
            known = database.get_known_vehicle(p["plate"])
            duration = self._inside_duration(p)
            free = known is not None and known["category"] in ("VIP / Abonné", "Employé")
            fee = database.compute_fee(duration, cfg["hourly_rate"], cfg["free_minutes"], is_vip=free)
            long_stay = duration > LONG_STAY_SECONDS
            self._table_row(
                table,
                [
                    (str(p["id"]), MUTED, "normal"),
                    (display_plate(p["plate"]), TEXT, "bold"),
                    (database.display_time(p["entry_time"]), TEXT, "normal"),
                    (database.format_duration_human(duration) + ("  !" if long_stay else ""),
                     RED if long_stay else TEXT, "normal"),
                    ("Gratuit" if fee == 0 else f"{fee:.2f} DT", GREEN if fee == 0 else TEXT, "bold"),
                    (known["category"] if known else "Visiteur", MUTED, "normal"),
                ],
                columns,
                actions=[
                    ("Sortie", lambda pl=p["plate"]: self.apply_pointage(pl, "Sortie"), RED),
                    ("Ticket", lambda pid=p["id"]: self.show_ticket(pid), GOLD),
                ],
            )

    def _render_tickets_list(self, parent):
        table = ctk.CTkScrollableFrame(parent, fg_color="transparent")
        table.pack(fill="both", expand=True)
        columns = [("#", 40), ("Immatriculation", 170), ("Sortie", 150), ("Durée", 110), ("Montant", 110)]
        self._table_header(table, columns)
        done = database.list_passages(limit=100, status_filter="Terminé")
        if not done:
            ctk.CTkLabel(table, text="Aucun ticket émis pour le moment.", text_color=MUTED).pack(pady=24)
            return
        for p in done:
            self._table_row(
                table,
                [
                    (str(p["id"]), MUTED, "normal"),
                    (display_plate(p["plate"]), TEXT, "bold"),
                    (database.display_time(p["exit_time"]), TEXT, "normal"),
                    (database.format_duration_human(p["duration_seconds"]), TEXT, "normal"),
                    self._fee_cell(p),
                ],
                columns,
                actions=[
                    ("Voir", lambda pid=p["id"]: self.show_ticket(pid), ROSE),
                    ("Imprimer", lambda pid=p["id"]: self.print_ticket(pid), GOLD),
                ],
            )

    def _manual_pointage(self, mode):
        status, _ = self.apply_pointage(self.manual_plate_var.get(), mode)
        if status in ("entry", "exit"):
            self.manual_plate_var.set("")

    # ======================================================================
    # Page : Abonnés / VIP
    # ======================================================================

    def render_vip_page(self):
        self.create_header(
            "Abonnés / VIP & Contrôle d'accès",
            "VIP et employés gratuits, Liste Noire bloquée",
        )

        legend_card = ctk.CTkFrame(
            self.page_container, fg_color=GOLD_LIGHT, corner_radius=14, border_width=1, border_color=BORDER
        )
        legend_card.pack(fill="x", pady=(0, 10))
        legend_inner = ctk.CTkFrame(legend_card, fg_color="transparent")
        legend_inner.pack(fill="x", padx=20, pady=12)
        ctk.CTkLabel(
            legend_inner, text="Guide des catégories :", font=("Arial", 12, "bold"), text_color=TEXT
        ).pack(side="left", padx=(0, 20))
        for icon, label, bg, fg in [
            ("*", "VIP / Abonné : stationnement GRATUIT", GOLD_LIGHT, GOLD),
            ("+", "Employé : stationnement GRATUIT", GREEN_LIGHT, GREEN),
            ("X", "Liste Noire : ACCES REFUSE + alerte sonore", RED_LIGHT, RED),
        ]:
            pill = ctk.CTkFrame(legend_inner, fg_color=bg, corner_radius=10)
            pill.pack(side="left", padx=6)
            ctk.CTkLabel(
                pill, text=f"{icon}  {label}", font=("Arial", 11, "bold"), text_color=fg, padx=10, pady=5
            ).pack()

        form_card = self._card(self.page_container, fill="x", pady=(0, 10))
        ctk.CTkLabel(
            form_card, text="Ajouter / Modifier un véhicule", font=("Arial", 13, "bold"), text_color=TEXT
        ).pack(anchor="w", padx=18, pady=(12, 4))
        ctk.CTkLabel(
            form_card,
            text="Saisis la plaque (série et numéro séparés par un espace), le nom du propriétaire, choisis une catégorie puis clique sur Enregistrer.",
            font=("Arial", 11), text_color=MUTED, wraplength=900, justify="left",
        ).pack(anchor="w", padx=18, pady=(0, 10))

        row = ctk.CTkFrame(form_card, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=(0, 14))
        ctk.CTkEntry(
            row, textvariable=self.vip_plate_var, placeholder_text="Plaque (ex : 153 3217)",
            width=200, height=34, border_color=BORDER,
        ).pack(side="left", padx=(0, 8))
        ctk.CTkEntry(
            row, textvariable=self.vip_owner_var, placeholder_text="Nom complet",
            width=220, height=34, border_color=BORDER,
        ).pack(side="left", padx=4)
        ctk.CTkOptionMenu(
            row, variable=self.vip_cat_var, values=CATEGORIES, width=145, height=34,
            fg_color=ROSE_LIGHT, button_color=ROSE, button_hover_color=ROSE_HOVER, text_color=TEXT,
        ).pack(side="left", padx=4)
        ctk.CTkEntry(
            row, textvariable=self.vip_notes_var, placeholder_text="Remarque (optionnel)",
            height=34, border_color=BORDER,
        ).pack(side="left", fill="x", expand=True, padx=4)
        ctk.CTkButton(
            row, text="+ Enregistrer", fg_color=ROSE, hover_color=ROSE_HOVER, width=130, height=34,
            font=("Arial", 12, "bold"), command=self.save_vip_action,
        ).pack(side="right", padx=(6, 0))

        card = self._card(self.page_container, fill="both", expand=True)
        frame = ctk.CTkScrollableFrame(card, fg_color="transparent")
        frame.pack(fill="both", expand=True, padx=8, pady=8)

        vehicles = database.list_known_vehicles()
        if not vehicles:
            ctk.CTkLabel(
                frame,
                text=(
                    "Aucun véhicule enregistré pour le moment.\n\n"
                    "Ajoute un VIP (gratuit), un Employé (gratuit) ou un véhicule en Liste Noire "
                    "(accès refusé) via le formulaire ci-dessus."
                ),
                text_color=MUTED, wraplength=700, justify="center", font=("Arial", 12),
            ).pack(pady=36)
            return

        columns = [("Immatriculation", 170), ("Propriétaire", 200), ("Catégorie", 130), ("Remarque", 280)]
        self._table_header(frame, columns)
        colors = {"VIP / Abonné": GOLD, "Employé": GREEN, "Liste Noire": RED}
        for v in vehicles:
            self._table_row(
                frame,
                [
                    (display_plate(v["plate"]), TEXT, "bold"),
                    (v["owner_name"], TEXT, "normal"),
                    (v["category"], colors.get(v["category"], TEXT), "bold"),
                    (v.get("notes") or "-", MUTED, "normal"),
                ],
                columns,
                actions=[("Suppr.", lambda vid=v["id"]: self.delete_vip_action(vid), RED)],
            )

    def save_vip_action(self):
        plate = normalize_plate_input(self.vip_plate_var.get())
        owner = self.vip_owner_var.get().strip()
        if plate is None:
            self.set_status("Plaque invalide. Exemple : 153 3217", "error")
            return
        if not owner:
            self.set_status("Saisis le nom du propriétaire.", "error")
            return
        database.upsert_known_vehicle(plate, owner, self.vip_cat_var.get(), self.vip_notes_var.get())
        self.set_status(f"{display_plate(plate)} enregistré ({self.vip_cat_var.get()}).", "success")
        for var in (self.vip_plate_var, self.vip_owner_var, self.vip_notes_var):
            var.set("")
        self.after(40, lambda: self.show_page("Abonnés / VIP") if self.current_page == "Abonnés / VIP" else None)

    def delete_vip_action(self, vehicle_id):
        if messagebox.askyesno("Supprimer", "Retirer ce véhicule de la liste ?"):
            database.delete_known_vehicle(vehicle_id)
            self.set_status("Véhicule retiré de la liste.", "info")
            self.after(40, lambda: self.show_page("Abonnés / VIP") if self.current_page == "Abonnés / VIP" else None)

    # ======================================================================
    # Page : Rapports
    # ======================================================================

    def render_reports_page(self):
        self.create_header("Rapports & statistiques", "Affluence, recettes et véhicules fréquents")
        stats = database.get_summary_stats()
        cfg = self.settings

        row = ctk.CTkFrame(self.page_container, fg_color="transparent")
        row.pack(fill="x", pady=(0, 10))
        occupancy = stats["inside"] / cfg["capacity"] * 100
        items = [
            ("Passages au total", str(stats["total_passages"]), BAR, CARD),
            ("Taux d'occupation", f"{occupancy:.0f} %", GREEN, ROSE_LIGHT),
            ("Recettes aujourd'hui", f"{stats['revenue_today']:.2f} DT", GOLD, CARD),
            ("Recettes totales", f"{stats['total_revenue']:.2f} DT", ROSE_HOVER, ROSE_LIGHT),
            ("Durée moyenne", database.format_duration_human(stats["avg_duration_seconds"]), BAR, CARD),
        ]
        for title, value, color, tint in items:
            self._kpi_card(row, title, color, tint).configure(text=value)

        charts = ctk.CTkFrame(self.page_container, fg_color="transparent")
        charts.pack(fill="both", expand=True)
        charts.grid_columnconfigure(0, weight=1)
        charts.grid_columnconfigure(1, weight=1)
        charts.grid_rowconfigure(0, weight=1)

        hourly_card = self._card(charts)
        hourly_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        top = ctk.CTkFrame(hourly_card, fg_color="transparent")
        top.pack(fill="x", padx=16, pady=(12, 0))
        ctk.CTkLabel(
            top, text="Entrées par heure (aujourd'hui)", font=("Arial", 14, "bold"), text_color=TEXT
        ).pack(side="left")
        hourly_canvas = tk.Canvas(hourly_card, bg=CARD, highlightthickness=0, height=220)
        hourly_canvas.pack(fill="both", expand=True, padx=12, pady=10)
        counts = database.get_hourly_entries()
        hours = [f"{h:02d}" for h in range(24)]
        values = [counts.get(h, 0) for h in range(24)]
        hourly_canvas.bind(
            "<Configure>", lambda _e: self._draw_bar_chart(hourly_canvas, hours, values, "{:.0f}")
        )
        self._draw_bar_chart(hourly_canvas, hours, values, "{:.0f}")

        revenue_card = self._card(charts)
        revenue_card.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        ctk.CTkLabel(
            revenue_card, text="Recettes des 7 derniers jours (DT)", font=("Arial", 14, "bold"), text_color=TEXT
        ).pack(anchor="w", padx=16, pady=(12, 0))
        revenue_canvas = tk.Canvas(revenue_card, bg=CARD, highlightthickness=0, height=220)
        revenue_canvas.pack(fill="both", expand=True, padx=12, pady=10)
        daily = database.get_daily_revenue(7)
        labels = [datetime.fromisoformat(d).strftime("%d/%m") for d, _r, _c in daily]
        revenue = [r for _d, r, _c in daily]
        revenue_canvas.bind(
            "<Configure>", lambda _e: self._draw_bar_chart(revenue_canvas, labels, revenue, "{:.1f}", GOLD)
        )
        self._draw_bar_chart(revenue_canvas, labels, revenue, "{:.1f}", GOLD)

        bottom = self._card(self.page_container, fill="x", pady=(10, 0))
        head = ctk.CTkFrame(bottom, fg_color="transparent")
        head.pack(fill="x", padx=16, pady=(10, 4))
        ctk.CTkLabel(
            head, text="Véhicules les plus fréquents", font=("Arial", 14, "bold"), text_color=TEXT
        ).pack(side="left")
        ctk.CTkButton(
            head, text="Exporter CSV", width=120, height=28, fg_color=ROSE, hover_color=ROSE_HOVER,
            command=self.export_csv_action,
        ).pack(side="right")
        ctk.CTkButton(
            head, text="Ouvrir le dossier exports", width=170, height=28, fg_color=GOLD,
            hover_color=GOLD_HOVER, command=self.open_exports_folder,
        ).pack(side="right", padx=8)

        top_plates = database.get_top_plates(5)
        if not top_plates:
            ctk.CTkLabel(bottom, text="Pas encore de données.", text_color=MUTED).pack(pady=(0, 14))
        else:
            line = ctk.CTkFrame(bottom, fg_color="transparent")
            line.pack(fill="x", padx=12, pady=(0, 12))
            for i, item in enumerate(top_plates, 1):
                chip = ctk.CTkFrame(line, fg_color=ROSE_LIGHT, corner_radius=12)
                chip.pack(side="left", expand=True, fill="x", padx=4)
                ctk.CTkLabel(
                    chip, text=_tunis_plate_label(item['plate']), font=("Arial", 13, "bold"), text_color=BAR
                ).pack(anchor="w", padx=12, pady=(8, 0))
                ctk.CTkLabel(
                    chip,
                    text=f"{item['visits']} visite(s) · {database.format_duration_human(item['total_seconds'])}",
                    font=("Arial", 11), text_color=MUTED,
                ).pack(anchor="w", padx=12, pady=(0, 8))

    def _draw_bar_chart(self, canvas, labels, values, fmt, color=ROSE):
        if not _alive(canvas):
            return
        canvas.delete("all")
        width = max(canvas.winfo_width(), 300)
        height = max(canvas.winfo_height(), 160)
        left, bottom, top = 34, height - 24, 18
        peak = max(values) if values and max(values) > 0 else 1
        slot = (width - left - 12) / max(len(values), 1)
        canvas.create_line(left, bottom, width - 8, bottom, fill=BORDER)
        for i in range(0, 5):
            level = peak * i / 4
            y = bottom - (bottom - top) * i / 4
            canvas.create_line(left, y, width - 8, y, fill=BG)
            canvas.create_text(left - 6, y, text=f"{level:.0f}" if peak >= 4 else f"{level:.1f}",
                               fill=MUTED, font=("Arial", 8), anchor="e")
        for i, (label, value) in enumerate(zip(labels, values)):
            x0 = left + i * slot + slot * 0.18
            x1 = left + (i + 1) * slot - slot * 0.18
            y = bottom - (bottom - top) * value / peak
            canvas.create_rectangle(x0, y, x1, bottom, fill=color if value else ROSE_LIGHT, outline="")
            if value:
                canvas.create_text((x0 + x1) / 2, y - 8, text=fmt.format(value), fill=TEXT, font=("Arial", 8, "bold"))
            if len(values) <= 12 or i % 2 == 0:
                canvas.create_text((x0 + x1) / 2, bottom + 11, text=label, fill=MUTED, font=("Arial", 8))

    def open_exports_folder(self):
        EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        try:
            if sys.platform.startswith("win"):
                os.startfile(str(EXPORTS_DIR))  # noqa: S606
            else:
                self.set_status(f"Dossier des exports : {EXPORTS_DIR}", "info")
        except Exception as exc:
            self.set_status(f"Impossible d'ouvrir le dossier : {exc}", "error")

    # ======================================================================
    # Page : Paramètres
    # ======================================================================

    def render_settings_page(self):
        self.create_header("Paramètres", "Tarification, capacité, caméra et reconnaissance")
        cfg = database.get_settings()

        card = self._card(self.page_container, fill="x")
        grid = ctk.CTkFrame(card, fg_color="transparent")
        grid.pack(fill="x", padx=20, pady=18)

        self._setting_vars = {
            "capacity": tk.StringVar(value=str(cfg["capacity"])),
            "hourly_rate": tk.StringVar(value=str(cfg["hourly_rate"])),
            "free_minutes": tk.StringVar(value=str(cfg["free_minutes"])),
            "votes_needed": tk.StringVar(value=str(cfg["votes_needed"])),
            "camera_index": tk.StringVar(value=str(cfg["camera_index"])),
        }
        fields = [
            ("capacity", "Capacité du parking (places)"),
            ("hourly_rate", "Tarif horaire (DT / heure)"),
            ("free_minutes", "Minutes gratuites"),
            ("votes_needed", "Lectures identiques avant pointage auto (1 à 5)"),
            ("camera_index", "Numéro de la caméra (0 = webcam par défaut)"),
        ]
        for r, (key, label) in enumerate(fields):
            ctk.CTkLabel(grid, text=label, font=("Arial", 12), text_color=TEXT, anchor="w").grid(
                row=r, column=0, sticky="w", pady=6, padx=(0, 20)
            )
            ctk.CTkEntry(
                grid, textvariable=self._setting_vars[key], width=120, height=32, border_color=BORDER
            ).grid(row=r, column=1, sticky="w", pady=6)

        self._require_var = tk.BooleanVar(value=cfg["require_vehicle"])
        self._sound_var = tk.BooleanVar(value=cfg["sound_enabled"])
        self._ticket_var = tk.BooleanVar(value=cfg["auto_ticket"])
        switches = [
            (self._require_var, "La plaque doit être dans une voiture détectée"),
            (self._sound_var, "Signaux sonores (entrée, alerte Liste Noire)"),
            (self._ticket_var, "Afficher le ticket automatiquement à la sortie"),
        ]
        for i, (variable, text) in enumerate(switches):
            ctk.CTkSwitch(grid, text=text, variable=variable, progress_color=ROSE).grid(
                row=len(fields) + i, column=0, columnspan=2, sticky="w", pady=(10 if i == 0 else 4, 4)
            )

        buttons = ctk.CTkFrame(card, fg_color="transparent")
        buttons.pack(fill="x", padx=20, pady=(0, 18))
        ctk.CTkButton(
            buttons, text="Enregistrer les paramètres", height=36, fg_color=ROSE, hover_color=ROSE_HOVER,
            font=("Arial", 12, "bold"), command=self.save_settings_action,
        ).pack(side="left")
        ctk.CTkButton(
            buttons, text="Vider l'historique", height=36, fg_color=RED, hover_color=RED_HOVER,
            font=("Arial", 12, "bold"), command=self.clear_history_action,
        ).pack(side="left", padx=10)

    def save_settings_action(self):
        try:
            values = {
                "capacity": int(self._setting_vars["capacity"].get()),
                "hourly_rate": float(self._setting_vars["hourly_rate"].get().replace(",", ".")),
                "free_minutes": int(self._setting_vars["free_minutes"].get()),
                "votes_needed": int(self._setting_vars["votes_needed"].get()),
                "camera_index": int(self._setting_vars["camera_index"].get()),
            }
        except ValueError:
            self.set_status("Valeurs invalides : utilise uniquement des nombres.", "error")
            return
        if values["capacity"] < 1 or values["hourly_rate"] < 0 or values["free_minutes"] < 0:
            self.set_status("Capacite >= 1, tarif et minutes gratuites >= 0.", "error")
            return
        values["votes_needed"] = min(5, max(1, values["votes_needed"]))
        values["camera_index"] = max(0, values["camera_index"])
        values["require_vehicle"] = bool(self._require_var.get())
        values["sound_enabled"] = bool(self._sound_var.get())
        values["auto_ticket"] = bool(self._ticket_var.get())

        database.save_settings(values)
        self.settings = database.get_settings()
        self.voter = PlateVoter(needed=self.settings["votes_needed"])
        self.set_status("Paramètres enregistrés.", "success")

    def clear_history_action(self):
        if not messagebox.askyesno(
            "Vider l'historique", "Supprimer TOUS les pointages ? (les VIP / Liste Noire sont conservés)"
        ):
            return
        with database.connect() as connection:
            connection.execute("DELETE FROM passages")
        self.set_status("Historique vidé.", "info")

    # ======================================================================
    # Page : À propos
    # ======================================================================

    def render_about_page(self):
        self.create_header("À propos", "Parking intelligent avec reconnaissance des plaques tunisiennes")
        card = self._card(self.page_container, fill="x")
        lines = [
            ("Projet", "ParkEye — Réalisé par Feryel El Fahem"),
            ("Détection des véhicules", "YOLOv8 (OpenCV), rectangle en direct"),
            ("Lecture de la plaque", "Localisation de la plaque + EasyOCR (arabe / chiffres), en direct"),
            ("Pointage", "SQLite : entrée, sortie, durée, tarification en TND"),
            ("Tickets", "Ticket affiché à la sortie, impression et export .txt"),
            ("Fonctions en plus", "VIP / Employés / Liste Noire, barrière simulée, jauge d'occupation, rapports, export CSV"),
            ("Format de plaque", f"<série> {TUNIS}{LRM} <numéro>   (exemple : 139 {TUNIS}{LRM} 5587)"),
        ]
        for title, value in lines:
            row = ctk.CTkFrame(card, fg_color="transparent")
            row.pack(fill="x", padx=20, pady=6)
            ctk.CTkLabel(
                row, text=title, width=210, anchor="w", font=("Arial", 12, "bold"), text_color=BAR
            ).pack(side="left")
            ctk.CTkLabel(row, text=value, anchor="w", font=("Arial", 12), text_color=TEXT).pack(side="left")

    # ======================================================================
    # Fermeture
    # ======================================================================

    def on_close(self):
        if self._closed:
            return
        self._closed = True
        for job in (self._camera_job, self._clock_job, self._poll_job, self._barrier_job, self._status_job):
            if job is not None:
                try:
                    self.after_cancel(job)
                except Exception:
                    pass
        self.stop_camera(update_ui=False)
        try:
            self.destroy()
        except Exception:
            pass