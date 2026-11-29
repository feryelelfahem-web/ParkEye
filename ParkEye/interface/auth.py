"""Authentification ParkEye : comptes, mots de passe hachés, fenêtre de login."""

import hashlib
import hmac
import os
from pathlib import Path

import tkinter as tk

import customtkinter as ctk
from PIL import Image

from interface import database

ROLE_ADMIN = "admin"
ROLE_AGENT = "agent"

BG = "#F8F5F2"
BAR = "#302438"
ROSE = "#B78B9B"
ROSE_HOVER = "#A07686"
RED = "#C0566A"
MUTED = "#8A7C86"
GOLD = "#B49A70"
PLUM = "#302438"

# Logo : mets le fichier dans le dossier "assets" à la racine du projet
LOGO_PATH = Path(__file__).resolve().parent.parent / "assets" / "parkeye_logo_plum_with_text.png"


def _hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 100_000).hex()


def init_users():
    """Crée la table users et deux comptes par défaut si elle est vide."""

    with database.connect() as connection:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS users ("
            "username TEXT PRIMARY KEY, salt TEXT NOT NULL, "
            "password_hash TEXT NOT NULL, role TEXT NOT NULL)"
        )
        count = connection.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        if count == 0:
            for username, password, role in (
                ("admin", "admin123", ROLE_ADMIN),
                ("agent", "agent123", ROLE_AGENT),
            ):
                salt = os.urandom(16)
                connection.execute(
                    "INSERT INTO users (username, salt, password_hash, role) VALUES (?, ?, ?, ?)",
                    (username, salt.hex(), _hash(password, salt), role),
                )


def check_login(username, password):
    """Retourne le rôle si les identifiants sont bons, sinon None."""

    with database.connect() as connection:
        row = connection.execute(
            "SELECT salt, password_hash, role FROM users WHERE username = ?",
            (username.strip().lower(),),
        ).fetchone()
    if row is None:
        return None
    salt = bytes.fromhex(row[0])
    if hmac.compare_digest(_hash(password, salt), row[1]):
        return row[2]
    return None


class LoginWindow(ctk.CTkToplevel):
    def __init__(self, parent, on_success, on_cancel):
        super().__init__(parent)
        self.on_success = on_success
        self.on_cancel = on_cancel
        self.title("ParkEye - Connexion")
        self.geometry("380x480")
        self.resizable(False, False)
        self.configure(fg_color=BG)
        self.protocol("WM_DELETE_WINDOW", self._cancel)

        self._build_header()

        ctk.CTkLabel(
            self, text="Nom d'utilisateur", font=("Arial", 12, "bold"), text_color=BAR
        ).pack(anchor="w", padx=55)
        self.user_entry = ctk.CTkEntry(
            self, placeholder_text="ex : admin", width=270, height=38
        )
        self.user_entry.pack(pady=(2, 10))
        ctk.CTkLabel(
            self, text="Mot de passe", font=("Arial", 12, "bold"), text_color=BAR
        ).pack(anchor="w", padx=55)
        self.pass_entry = ctk.CTkEntry(
            self, placeholder_text="••••••••", show="•", width=270, height=38
        )
        self.pass_entry.pack(pady=(2, 6))

        self.error_label = ctk.CTkLabel(
            self, text="", font=("Arial", 11, "bold"), text_color=RED
        )
        self.error_label.pack(pady=(6, 0))

        ctk.CTkButton(
            self, text="Se connecter", width=270, height=40, fg_color=ROSE,
            hover_color=ROSE_HOVER, font=("Arial", 13, "bold"), command=self._submit,
        ).pack(pady=(14, 0))

        self.bind("<Return>", lambda _e: self._submit())
        self.after(200, self.lift)
        self.after(250, self.user_entry.focus)

    def _build_header(self):
        """Logo image en bandeau ; si le fichier manque, on dessine le logo en vectoriel."""

        try:
            banner = ctk.CTkImage(light_image=Image.open(LOGO_PATH), size=(380, 135))
            self._logo_image = banner  # garder une référence
            ctk.CTkLabel(self, image=banner, text="", fg_color=PLUM, corner_radius=0).pack(fill="x")
            ctk.CTkLabel(
                self, text="Connexion", font=("Arial", 14, "bold"), text_color=BAR
            ).pack(pady=(22, 16))
        except Exception:
            self.geometry("380x560")
            self._draw_logo()
            ctk.CTkLabel(
                self, text="ParkEye", font=("Georgia", 30, "bold"), text_color=BAR
            ).pack(pady=(8, 0))
            ctk.CTkLabel(
                self, text="SMART PARKING", font=("Arial", 10, "bold"), text_color=GOLD
            ).pack()
            ctk.CTkLabel(
                self, text="Connexion", font=("Arial", 13), text_color=MUTED
            ).pack(pady=(14, 18))

    def _draw_logo(self):
        """Logo ParkEye (même dessin que dans la barre du haut, en plus grand)."""

        logo = tk.Canvas(self, width=90, height=90, bg=BG, highlightthickness=0)
        logo.pack(pady=(34, 0))
        logo.create_oval(6, 6, 84, 84, outline=GOLD, width=4, fill="#3B2C45")
        logo.create_arc(19, 26, 71, 64, start=0, extent=180, style="arc", outline=ROSE, width=4)
        logo.create_arc(19, 26, 71, 64, start=180, extent=180, style="arc", outline=ROSE, width=4)
        logo.create_oval(34, 34, 56, 56, fill=GOLD, outline="")
        logo.create_oval(41, 41, 49, 49, fill=BG, outline="")

    def _submit(self):
        username = self.user_entry.get()
        role = check_login(username, self.pass_entry.get())
        if role is None:
            self.error_label.configure(text="Nom d'utilisateur ou mot de passe incorrect")
            self.pass_entry.delete(0, "end")
            return
        callback = self.on_success
        self.destroy()
        callback(username.strip().lower(), role)

    def _cancel(self):
        self.on_cancel()