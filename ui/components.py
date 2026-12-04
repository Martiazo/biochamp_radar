"""
Переиспользуемые компоненты дашборда. Каждый компонент: *_html(...) — чистая функция, возвращающая HTML-строку (удобно тестировать),
и одноимённая функция без суффикса, которая выводит её через st.markdown(unsafe_allow_html=True).
БЕЗОПАСНОСТЬ: тексты приходят из внешних реестров (названия молекул, спонсоры), поэтому ВСЁ динамическое экранируется (html.escape).
HTML собирается в одну строку: переносы и отступы Markdown может принять за блок кода.
"""
from html import escape

import streamlit as st

COLORS = {
    "primary": "#1A3A6B", "bg": "#F7F8FA", "card": "#FFFFFF", "text": "#1F2937", "muted": "#6B7280", "border": "#E5E7EB",
    "success": "#2E7D32", "warning": "#F9A825", "danger": "#C62828", "info": "#1565C0", "neutral": "#6B7280",
    # классы молекул (белый текст на этих фонах)
    "parp": "#1A3A6B", "radio": "#6A1B9A", "adc": "#00838F", "cell": "#AD1457", "mab": "#455A64", "small": "#5D6D7E",
}

# (фон, текст) для пилюль статуса. Для «внимание» текст тёмный: белый на жёлтом нечитаем.
_PILL = {
    "success": ("#E8F5E9", "#2E7D32"), "warning": ("#FFF8E1", "#8A6100"), "danger": ("#FFEBEE", "#C62828"),
    "info": ("#E3F2FD", "#1565C0"), "neutral": ("#F3F4F6", "#4B5563"),
}
# название класса (как в app.detect_class) -> (короткое имя, ключ цвета)
_CLASSES = {
    "PARP-ингибитор": ("PARP", "parp"), "Радиофармацевтика": ("Радиофарма", "radio"),
    "ADC (антитело-лекарственный конъюгат)": ("ADC", "adc"), "Клеточная терапия": ("Клеточная терапия", "cell"),
    "Моноклональные антитела": ("mAb", "mab"), "Малые молекулы (прочее)": ("Малые молекулы", "small"),
}


def _e(x):
    return escape(str(x), quote=True)


def class_short(class_name):
    """Короткое имя класса для таблиц: «PARP», «Радиофарма», «ADC», «mAb»…"""
    return _CLASSES.get(class_name, (str(class_name), "neutral"))[0]


def status_badge_html(text, kind="neutral"):
    bg, fg = _PILL.get(kind, _PILL["neutral"])
    return f'<span class="rx-pill" style="background:{bg};color:{fg}">{_e(text)}</span>'


def rating_kind(rating):
    """8–10 → success, 5–7 → warning, 1–4 → danger; нечисловое → neutral."""
    try:
        r = int(rating)
    except (TypeError, ValueError):
        return "neutral"
    return "success" if r >= 8 else "warning" if r >= 5 else "danger"


def rating_badge_html(rating):
    try:
        text = f"{int(rating)}/10"
    except (TypeError, ValueError):
        text = "—"
    return status_badge_html(text, rating_kind(rating))


def class_pill_html(class_name):
    short, key = _CLASSES.get(class_name, (str(class_name), "neutral"))
    return f'<span class="rx-pill" style="background:{COLORS[key]};color:#FFFFFF">{_e(short)}</span>'


def kpi_card_html(label, value, delta=None, icon=None, color="primary"):
    accent = COLORS.get(color, COLORS["primary"])
    icon_html = f'<span class="rx-kpi-icon">{_e(icon)}</span>' if icon else ""
    delta_html = ""
    if delta is not None and str(delta) != "":
        if isinstance(delta, (int, float)):
            text, neg, zero = f"{delta:+g}", delta < 0, delta == 0
        else:
            text = str(delta)
            neg, zero = text.strip().startswith(("-", "−")), False
        col = COLORS["muted"] if zero else (COLORS["danger"] if neg else COLORS["success"])
        delta_html = f'<div class="rx-kpi-delta" style="color:{col}">{_e(text)}</div>'
    return (f'<div class="rx-kpi" style="border-left:4px solid {accent}">'
            f'<div class="rx-kpi-label">{icon_html}{_e(label)}</div><div class="rx-kpi-value">{_e(value)}</div>{delta_html}</div>')


def section_header_html(title, subtitle=None):
    sub = f'<div class="rx-section-sub">{_e(subtitle)}</div>' if subtitle else ""
    return f'<div class="rx-section"><div class="rx-section-title">{_e(title)}</div>{sub}</div>'


def empty_state_html(title, text, icon="📊"):
    return (f'<div class="rx-empty"><div class="rx-empty-icon">{_e(icon)}</div>'
            f'<div class="rx-empty-title">{_e(title)}</div><div class="rx-empty-text">{_e(text)}</div></div>')


def _render(html):
    st.markdown(html, unsafe_allow_html=True)


def kpi_card(label, value, delta=None, icon=None, color="primary"):
    """Карточка показателя: подпись, крупное значение, необязательная дельта (зелёная — рост, красная — снижение)."""
    _render(kpi_card_html(label, value, delta, icon, color))


def status_badge(text, kind="neutral"):
    """Пилюля статуса без эмодзи: success | warning | danger | info | neutral."""
    _render(status_badge_html(text, kind))


def rating_badge(rating):
    _render(rating_badge_html(rating))


def class_pill(class_name):
    _render(class_pill_html(class_name))


def section_header(title, subtitle=None):
    _render(section_header_html(title, subtitle))


def empty_state(title, text, icon="📊"):
    _render(empty_state_html(title, text, icon))
