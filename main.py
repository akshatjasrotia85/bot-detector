import sys
from pathlib import Path
import joblib
import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, 
    QLabel, QLineEdit, QPushButton, QCheckBox, QFrame, QScrollArea, 
    QGraphicsDropShadowEffect, QSizePolicy, QSpacerItem, QMenu
)
from PyQt5.QtCore import Qt, QPropertyAnimation, QEasingCurve, pyqtProperty, QThread, pyqtSignal, QPoint, QEvent
from PyQt5.QtGui import QFont, QColor, QIcon, QPainter, QBrush, QCursor

# RosePine theme 
DARK = {
    "base":     "#191724", "surface":  "#1f1d2e", "overlay":  "#26233a",
    "muted":    "#6e6a86", "subtle":   "#908caa", "text":     "#e0def4",
    "love":     "#eb6f92", "gold":     "#f6c177", "rose":     "#ebbcba",
    "pine":     "#31748f", "foam":     "#9ccfd8", "iris":     "#c4a7e7",
    "hl_low":   "#21202e", "hl_med":   "#403d52", "hl_high":  "#524f67",
}
LIGHT = {
    "base":     "#faf4ed", "surface":  "#fffaf3", "overlay":  "#f2e9e1",
    "muted":    "#9893a5", "subtle":   "#797593", "text":     "#575279",
    "love":     "#b4637a", "gold":     "#ea9d34", "rose":     "#d7827e",
    "pine":     "#286983", "foam":     "#56949f", "iris":     "#907aa9",
    "hl_low":   "#f4ede8", "hl_med":   "#dfdad9", "hl_high":  "#cecacd",
}


# Worker thread for prediction
class PredictWorker(QThread):
    result = pyqtSignal(dict)
    error  = pyqtSignal(str)

    def __init__(self, account: dict):
        super().__init__()
        self.account = account

    def run(self):
        try:
            model_path = Path(__file__).parent / "models" / "model.joblib"
            if not model_path.exists():
                self.error.emit("Model bundle not found. Please run model.py first.")
                return

            bundle = joblib.load(model_path)
            model             = bundle["model"]
            scaler            = bundle["scaler"]
            selector          = bundle["selector"]
            all_features      = bundle["all_candidate_features"]
            label_map         = bundle["label_map"]
            inv_map = {v: k for k, v in label_map.items()}

            account = self.account
            row = dict.fromkeys(all_features, 0.0)

            for f in all_features:
                if f in account:
                    try:
                        row[f] = float(account[f])
                    except (ValueError, TypeError):
                        pass

            followers = float(account.get("followers_count", 0))
            friends   = float(account.get("friends_count", 0))
            statuses  = float(account.get("statuses_count", 0))
            age_days  = max(float(account.get("account_age_days", 1)), 1)

            if "popularity" in all_features:
                row["popularity"] = float(np.log1p(followers + friends))
            if "tweet_rate" in all_features:
                row["tweet_rate"] = statuses / age_days
            if "follower_friend_ratio" in all_features:
                row["follower_friend_ratio"] = followers / (friends + 1)
            if "has_description" in all_features:
                row["has_description"] = 1 if account.get("description", "").strip() else 0
            if "has_location" in all_features:
                loc = account.get("location", "")
                row["has_location"] = 1 if loc.strip() and loc.lower() != "unknown" else 0

            X_all = np.array([[row[f] for f in all_features]])
            X_sel = selector.transform(X_all)
            X_s = scaler.transform(X_sel)

            pred_idx = int(model.predict(X_s)[0])
            proba = model.predict_proba(X_s)[0]

            bot_idx   = label_map.get("bot", 0)
            human_idx = label_map.get("human", 1)

            self.result.emit({
                "label":      inv_map[pred_idx],
                "confidence": float(proba[pred_idx]),
                "bot_prob":   float(proba[bot_idx]),
                "human_prob": float(proba[human_idx]),
            })

        except Exception as e:
            self.error.emit(str(e))

class GaugeBar(QWidget):
    def __init__(self, p: dict, parent=None):
        super().__init__(parent)
        self.p = p
        self._value = 0.0
        self.setFixedHeight(18)
        self._color = p["pine"]

    def set_color(self, c):
        self._color = c
        self.update()

    @pyqtProperty(float)
    def value(self):
        return self._value

    @value.setter
    def value(self, v):
        self._value = v
        self.update()

    def animate_to(self, v):
        a = QPropertyAnimation(self, b"value", self)
        a.setDuration(800)
        a.setEasingCurve(QEasingCurve.OutCubic)
        a.setEndValue(float(v))
        a.start()
        self._anim = a

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = self.rect()
        p.setBrush(QBrush(QColor(self.p["hl_med"])))
        p.setPen(Qt.NoPen)
        p.drawRoundedRect(r, 9, 9)
        w = int(r.width() * max(0.0, min(1.0, self._value)))
        if w > 0:
            fr = r.adjusted(0, 0, -(r.width() - w), 0)
            p.setBrush(QBrush(QColor(self._color)))
            p.drawRoundedRect(fr, 9, 9)


# Cardwidget
class Card(QFrame):
    def __init__(self, p: dict, parent=None):
        super().__init__(parent)
        self.p = p
        self._apply(p)

    def _apply(self, p):
        self.setStyleSheet(f"""
            QFrame {{
                background: {p['surface']};
                border-radius: 16px;
                border: 1px solid {p['hl_med']};
            }}
        """)
        sh = QGraphicsDropShadowEffect(self)
        sh.setBlurRadius(24)
        sh.setOffset(0, 4)
        sh.setColor(QColor(0, 0, 0, 60))
        self.setGraphicsEffect(sh)


# Labelled input row 
def make_input(label: str, placeholder: str, p: dict) -> tuple:
    lbl = QLabel(label)
    lbl.setFont(QFont("Noto Sans", 10))
    lbl.setStyleSheet(f"color:{p['subtle']}; background:transparent; border:none;")
    inp = QLineEdit()
    inp.setPlaceholderText(placeholder)
    inp.setFont(QFont("Noto Sans", 11)) 
    inp.setFixedHeight(42)
    return lbl, inp


# Main window
class BotDetectorWindow(QWidget):
    def __init__(self):
        super().__init__()
        self._dark = True
        self.p = DARK
        self._worker = None
        
        # Frameless window
        self._dragging = False
        self._drag_start_pos = QPoint()
        self._last_verdict = None
        self._border_margin = 10

        # Frameless Setup
        self.setWindowTitle("Bot Detector")
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowSystemMenuHint | Qt.WindowMinMaxButtonsHint)
        self.setMouseTracking(True)
        self.setMinimumSize(665, 950)
        self.resize(665, 950)

        QApplication.instance().installEventFilter(self)

        self._build_ui()
        self._apply_theme()

    def _build_ui(self):
        self.root_layout = QVBoxLayout(self)
        self.root_layout.setContentsMargins(8, 8, 8, 8) 

        self.main_container = QWidget(self)
        self.main_container.setObjectName("MainContainer")
        self.main_container.setMouseTracking(True)
        self.root_layout.addWidget(self.main_container)

        self.container_layout = QVBoxLayout(self.main_container)
        self.container_layout.setContentsMargins(15, 10, 15, 20)
        self.container_layout.setSpacing(0)

        # Title Bar
        self.title_bar_widget = QWidget()
        self.title_bar_widget.setObjectName("TitleBar")
        title_bar = QHBoxLayout(self.title_bar_widget)
        title_bar.setContentsMargins(15, 8, 10, 5)

        self._logo = QLabel("Bot Detector")
        self._logo.setFont(QFont("Noto Color Emoji", 13, QFont.Bold))
        title_bar.addWidget(self._logo)
        title_bar.addStretch()

        self._theme_btn = QPushButton("☀  Light")
        self._theme_btn.setFixedSize(90, 26)
        self._theme_btn.setCursor(Qt.PointingHandCursor)
        self._theme_btn.clicked.connect(self._toggle_theme)
        title_bar.addWidget(self._theme_btn)

        for obj_name, callback in [
            ("MinBtn", self.showMinimized),
            ("MaxBtn", self._toggle_maximize),
            ("CloseBtn", self.close),
        ]:
            btn = QPushButton()
            btn.setObjectName(obj_name)
            btn.setFixedSize(12, 12)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(callback)
            title_bar.addWidget(btn)
            title_bar.setSpacing(8)

        self.container_layout.addWidget(self.title_bar_widget)

        # Content Layout
        content = QVBoxLayout()
        content.setContentsMargins(13, 10, 13, 4)
        content.setSpacing(14)

        self._subtitle = QLabel("Enter account metrics to classify as Human or Bot")
        self._subtitle.setFont(QFont("Noto Sans", 11))
        content.addWidget(self._subtitle)
        
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        
        scroll_w = QWidget()
        scroll_w.setMouseTracking(True)
        scroll.setWidget(scroll_w)
        self._scroll = scroll
        
        sv = QVBoxLayout(scroll_w)
        sv.setSpacing(14)
        sv.setContentsMargins(0, 0, 0, 0)
        content.addWidget(scroll, 1)

        # Card 1: Metrics
        card1 = Card(self.p)
        self._cards = [card1]
        c1l = QVBoxLayout(card1)
        c1l.setContentsMargins(24, 20, 24, 20)
        c1l.setSpacing(14)

        self._sec1 = QLabel("📊  Account Metrics")
        self._sec1.setFont(QFont("Noto Color Emoji", 13, QFont.Bold))
        c1l.addWidget(self._sec1)

        grid1 = QGridLayout()
        grid1.setHorizontalSpacing(16)
        grid1.setVerticalSpacing(10)

        self._inputs = {}
        fields = [
            ("followers_count",        "Followers Count",    "e.g. 1500"),
            ("friends_count",          "Friends Count",      "e.g. 400"),
            ("statuses_count",         "Statuses Count",     "e.g. 2200"),
            ("favourites_count",       "Favourites Count",   "e.g. 800"),
            ("average_tweets_per_day", "Avg Tweets / Day",   "e.g. 3.5"),
            ("account_age_days",       "Account Age (days)", "e.g. 1200"),
        ]
        for i, (key, label, ph) in enumerate(fields):
            lbl, inp = make_input(label, ph, self.p)
            row, col = divmod(i, 2)
            grid1.addWidget(lbl, row * 2, col)
            grid1.addWidget(inp, row * 2 + 1, col)
            self._inputs[key] = inp

        c1l.addLayout(grid1)
        sv.addWidget(card1)

        # Card 2: Profile Flags
        card2 = Card(self.p)
        self._cards.append(card2)
        c2l = QVBoxLayout(card2)
        c2l.setContentsMargins(24, 20, 24, 20)
        c2l.setSpacing(12)

        self._sec2 = QLabel("🔖 Profile Flags")
        self._sec2.setFont(QFont("Noto Color Emoji", 13, QFont.Bold))
        c2l.addWidget(self._sec2)

        flag_row = QHBoxLayout()
        flag_row.setSpacing(24)
        self._checks = {}
        for key, label in [
            ("default_profile",       "Default Profile"),
            ("default_profile_image", "Default Image"),
            ("geo_enabled",           "Geo Enabled"),
            ("verified",              "Verified"),
        ]:
            cb = QCheckBox(label)
            cb.setFont(QFont("Noto Sans", 11))
            self._checks[key] = cb
            flag_row.addWidget(cb)
        flag_row.addStretch()
        c2l.addLayout(flag_row)

        text_row = QGridLayout()
        text_row.setHorizontalSpacing(16)
        text_row.setVerticalSpacing(10)
        for i, (key, label, ph) in enumerate([
            ("description", "Bio / Description", "Leave empty if none"),
            ("location",    "Location",           "e.g. New York  (or 'unknown')"),
        ]):
            lbl, inp = make_input(label, ph, self.p)
            text_row.addWidget(lbl, 0, i)
            text_row.addWidget(inp, 1, i)
            self._inputs[key] = inp
        c2l.addLayout(text_row)
        
        c2l.addSpacing(4)
        sv.addWidget(card2)

    # Button
        self._analyse_btn = QPushButton("  Analyse Account")
        self._analyse_btn.setObjectName("AnalyseBtn")
        self._analyse_btn.setFont(QFont("Noto Sans", 12, QFont.Bold))
        self._analyse_btn.setFixedHeight(50)
        self._analyse_btn.setCursor(Qt.PointingHandCursor)
        self._analyse_btn.clicked.connect(self._run_predict)
        content.addWidget(self._analyse_btn)

        # Card 3: Results
        self._res_card = Card(self.p)
        self._cards.append(self._res_card)
        self._res_card.setVisible(False)
        rl = QVBoxLayout(self._res_card)
        rl.setContentsMargins(28, 22, 28, 22)
        rl.setSpacing(14)

        self._res_header = QLabel("Result")
        self._res_header.setFont(QFont("Noto Sans", 14, QFont.Bold))
        rl.addWidget(self._res_header)

        vrow = QHBoxLayout()
        self._verdict_icon = QLabel("🤖")
        self._verdict_icon.setFont(QFont("Noto Color Emoji", 36))
        vrow.addWidget(self._verdict_icon)
        vvl = QVBoxLayout()
        self._verdict_label = QLabel("—")
        self._verdict_label.setFont(QFont("Noto Sans", 22, QFont.Bold))
        vvl.addWidget(self._verdict_label)
        self._conf_label = QLabel("Confidence: —")
        self._conf_label.setFont(QFont("Noto Sans", 10))
        vvl.addWidget(self._conf_label)
        vrow.addLayout(vvl)
        vrow.addStretch()
        rl.addLayout(vrow)

        for key, label in [("bot", "Bot probability"), ("human", "Human probability")]:
            bl = QHBoxLayout()
            lbl = QLabel(label)
            lbl.setFont(QFont("Noto Sans", 10))
            lbl.setFixedWidth(140)
            bar = GaugeBar(self.p)
            pct = QLabel("0%")
            pct.setFont(QFont("Noto Sans", 10, QFont.Bold))
            pct.setFixedWidth(42)
            pct.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            bl.addWidget(lbl)
            bl.addWidget(bar, 1)
            bl.addWidget(pct)
            rl.addLayout(bl)
            setattr(self, f"_{key}_bar", bar)
            setattr(self, f"_{key}_pct", pct)

        content.addWidget(self._res_card)

        sv.addStretch(1)
        
        self.container_layout.addLayout(content, 1)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton and event.pos().y() < 55:
            self._toggle_maximize()
            event.accept()

    def _get_resize_edges(self, pos):
        if self.isMaximized():
            return None
        w, h = self.width(), self.height()
        lx = pos.x() < self._border_margin
        rx = pos.x() > w - self._border_margin
        ty = pos.y() < self._border_margin
        by = pos.y() > h - self._border_margin

        edges = Qt.Edge(0)
        if lx: edges |= Qt.LeftEdge
        if rx: edges |= Qt.RightEdge
        if ty: edges |= Qt.TopEdge
        if by: edges |= Qt.BottomEdge

        return edges if edges != Qt.Edge(0) else None

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            edges = self._get_resize_edges(event.pos())
            if edges is not None and self.windowHandle():
                self.windowHandle().startSystemResize(edges)
                event.accept()
            elif event.pos().y() < 55:
                self._dragging = True
                self._drag_start_pos = event.globalPos() - self.frameGeometry().topLeft()
                event.accept()

    def mouseMoveEvent(self, event):
        edges = self._get_resize_edges(event.pos())
        if edges is not None:
            if edges in (Qt.LeftEdge, Qt.RightEdge):
                self.setCursor(QCursor(Qt.SizeHorCursor))
            elif edges in (Qt.TopEdge, Qt.BottomEdge):
                self.setCursor(QCursor(Qt.SizeVerCursor))
            elif (edges & Qt.LeftEdge and edges & Qt.TopEdge) or (edges & Qt.RightEdge and edges & Qt.BottomEdge):
                self.setCursor(QCursor(Qt.SizeBDiagCursor))
            else:
                self.setCursor(QCursor(Qt.SizeFDiagCursor))
        else:
            self.setCursor(QCursor(Qt.ArrowCursor))

        if self._dragging:
            self.move(event.globalPos() - self._drag_start_pos)
            event.accept()

    def mouseReleaseEvent(self, event):
        self._dragging = False

    def _toggle_maximize(self):
        if self.isMaximized():
            self.showNormal()
            self.main_container.setObjectName("MainContainer")
            self.root_layout.setContentsMargins(8, 8, 8, 8)
        else:
            self.showMaximized()
            self.main_container.setObjectName("MainContainerMaximized")
            self.root_layout.setContentsMargins(0, 0, 0, 0)
        self._apply_theme()

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Show and isinstance(obj, QMenu):
            obj.setStyleSheet(self._get_menu_stylesheet())
        return super().eventFilter(obj, event)

    def _get_menu_stylesheet(self):
        p = self.p
        return f"""
            QMenu {{
                background-color: {p['surface']} !important;
                color: {p['text']} !important;
                border: 1px solid {p['hl_med']} !important;
                border-radius: 8px !important;
                padding: 4px 0px !important;
            }}
            QMenu::item {{
                padding: 6px 24px 6px 20px !important;
                background-color: transparent !important;
                color: {p['text']} !important;
            }}
            QMenu::item:selected {{
                background-color: {p['hl_med']} !important;
                color: {p['iris']} !important;
            }}
            QMenu::separator {{
                height: 1px !important;
                background: {p['hl_low']} !important;
                margin: 4px 8px !important;
            }}
        """

    # Theme Control
    def _toggle_theme(self):
        self._dark = not self._dark
        self.p = DARK if self._dark else LIGHT
        self._apply_theme()

    def _apply_theme(self):
        p = self.p

        QApplication.instance().setStyleSheet(self._get_menu_stylesheet())

        radius = "0px" if self.isMaximized() else "20px"
        self.main_container.setStyleSheet(f"""
            QWidget#MainContainer, QWidget#MainContainerMaximized {{ 
                background-color: {p['base']}; 
                border-radius: {radius}; 
            }}
        """)
        
        self.title_bar_widget.setStyleSheet("background: transparent;")
        self._logo.setStyleSheet(f"font-weight: bold; font-size: 13px; color: {p['iris']}; background: transparent;")

        self.findChild(QPushButton, "CloseBtn").setStyleSheet(f"background-color: {p['love']}; border: none; border-radius: 6px;")
        self.findChild(QPushButton, "MaxBtn").setStyleSheet(f"background-color: {p['gold']}; border: none; border-radius: 6px;")
        self.findChild(QPushButton, "MinBtn").setStyleSheet(f"background-color: {p['foam']}; border: none; border-radius: 6px;")

        self._theme_btn.setText("☀  Light" if self._dark else "☽  Dark")
        self._theme_btn.setStyleSheet(f"""
            QPushButton {{
                background: {p['overlay']}; color: {p['text']};
                border: 1.5px solid {p['hl_high']}; border-radius: 8px; font-size: 10px;
            }}
            QPushButton:hover {{ background: {p['hl_med']}; }}
        """)

        self._scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        self._scroll.widget().setStyleSheet("background: transparent;")

        self._subtitle.setStyleSheet(f"color: {p['subtle']}; background: transparent;")
        self._analyse_btn.setStyleSheet(f"""
            QPushButton#AnalyseBtn {{
                background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 {p['iris']}, stop:1 {p['pine']});
                color: {p['base']}; border: none; border-radius: 12px; padding: 0 24px;
            }}
            QPushButton#AnalyseBtn:hover {{
                background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 {p['rose']}, stop:1 {p['iris']});
            }}
        """)

        cb_style = f"""
            QCheckBox {{ color: {p['text']}; background: transparent; spacing: 8px; }}
            QCheckBox::indicator {{ width:18px; height:18px; border-radius:5px; border: 2px solid {p['hl_high']}; background: {p['overlay']}; }}
            QCheckBox::indicator:checked {{ background: {p['iris']}; border: 2px solid {p['iris']}; }}
        """
        for cb in self._checks.values():
            cb.setStyleSheet(cb_style)

        for card in self._cards:
            card.setStyleSheet(f"QFrame {{ background: {p['surface']}; color: {p['text']}; border-radius: 16px; border: 1px solid {p['hl_med']}; }}")

        for key in ["sec1", "sec2", "res_header"]:
            w = getattr(self, f"_{key}", None)
            if w: w.setStyleSheet(f"color: {p['text']}; background: transparent; border: none;")

        for inp in self._inputs.values():
            inp.setStyleSheet(f"""
                QLineEdit {{
                    background: {p['overlay']}; color: {p['text']};
                    border: 1.5px solid {p['hl_high']}; border-radius: 10px; padding: 0 12px;
                }}
                QLineEdit:focus {{ border: 1.5px solid {p['iris']}; }}
            """)

        v_color = p["love"] if self._last_verdict == "bot" else (p["foam"] if self._last_verdict == "human" else p["text"])
        self._verdict_label.setStyleSheet(f"color: {v_color}; background: transparent; border: none;")
        self._conf_label.setStyleSheet(f"color: {p['subtle']}; background: transparent; border: none;")
        self._verdict_icon.setStyleSheet("background: transparent; border: none;")
        
        for key in ["bot", "human"]:
            getattr(self, f"_{key}_bar").p = p
            getattr(self, f"_{key}_pct").setStyleSheet(f"color: {p['subtle']}; background: transparent; border: none;")

        label_names = [
            "Followers Count", "Friends Count", "Statuses Count", "Favourites Count",
            "Avg Tweets / Day", "Account Age (days)", "Bio / Description", "Location",
            "Bot probability", "Human probability",
        ]
        for widget in self.findChildren(QLabel):
            if widget.text() in label_names:
                widget.setStyleSheet(f"color:{p['subtle']}; background:transparent; border:none;")

    # Prediction Logic
    def _collect_account(self) -> dict:
        def fval(key, default=0.0):
            txt = self._inputs.get(key, QLineEdit()).text().strip()
            try: return float(txt)
            except Exception: return default

        return {
            "followers_count":        fval("followers_count"),
            "friends_count":          fval("friends_count"),
            "statuses_count":         fval("statuses_count"),
            "favourites_count":       fval("favourites_count"),
            "average_tweets_per_day": fval("average_tweets_per_day"),
            "account_age_days":       max(fval("account_age_days", 1), 1),
            "default_profile":        1 if self._checks["default_profile"].isChecked() else 0,
            "default_profile_image":  1 if self._checks["default_profile_image"].isChecked() else 0,
            "geo_enabled":            1 if self._checks["geo_enabled"].isChecked() else 0,
            "verified":               1 if self._checks["verified"].isChecked() else 0,
            "description":            self._inputs["description"].text().strip(),
            "location":               self._inputs["location"].text().strip(),
        }

    def _run_predict(self):
        self._analyse_btn.setEnabled(False)
        self._analyse_btn.setText("  Analysing …")
        account = self._collect_account()
        self._worker = PredictWorker(account)
        self._worker.result.connect(self._show_result)
        self._worker.error.connect(self._show_error)
        self._worker.finished.connect(lambda: self._analyse_btn.setEnabled(True))
        self._worker.finished.connect(lambda: self._analyse_btn.setText("  Analyse Account"))
        self._worker.start()

    def _show_result(self, r: dict):
        p = self.p
        label, bot_prob, human_prob, conf = r["label"], r["bot_prob"], r["human_prob"], r["confidence"]
        is_bot = label == "bot"
        self._last_verdict = label
        
        self._verdict_icon.setText("🤖" if is_bot else "🧑")
        self._verdict_label.setText("BOT" if is_bot else "HUMAN")
        self._verdict_label.setStyleSheet(f"color: {p['love'] if is_bot else p['foam']}; background: transparent; border: none;")
        self._conf_label.setText(f"Confidence: {conf * 100:.1f}%")

        self._bot_bar.set_color(p["love"])
        self._bot_bar.animate_to(bot_prob)
        self._bot_pct.setText(f"{bot_prob * 100:.1f}%")

        self._human_bar.set_color(p["foam"])
        self._human_bar.animate_to(human_prob)
        self._human_pct.setText(f"{human_prob * 100:.1f}%")
        self._res_card.setVisible(True)

    def _show_error(self, msg: str):
        self._verdict_label.setText("Error")
        self._verdict_label.setStyleSheet(f"color:{self.p['gold']}; background:transparent; border:none;")
        self._verdict_icon.setText("⚠️")
        self._conf_label.setText(msg[:120])
        self._res_card.setVisible(True)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setApplicationName("X Bot Detector")

    icon_path = str(Path(__file__).parent / "assets" / "icon.png")
    app_icon = QIcon(icon_path)
    app.setWindowIcon(app_icon)

    win = BotDetectorWindow()
    win.show()
    sys.exit(app.exec_())