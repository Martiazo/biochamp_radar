"""
Тема дашборда: палитра фарма-консалтинга, шрифт Inter, оформление метрик, таблиц, вкладок, сайдбара.
Палитра: тёмно-синий #1A3A6B, фон #F7F8FA, белые карточки; акценты #2E7D32 (успех), #F9A825 (внимание), #C62828 (риск).
Базовые цвета и тема Streamlit — в .streamlit/config.toml; здесь — то, что config.toml задать не может.
Inter подключается с Google Fonts (нужен интернет в браузере); без сети работает системный шрифт из запасного списка.
"""
import streamlit as st

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

/* ── шрифт: НЕ трогаем span/иконки (Material Symbols), иначе вместо иконок появится текст ── */
html, body, .stApp, .stApp p, .stApp label, .stApp li, .stApp input, .stApp textarea, .stApp select, .stApp button,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp table, .stApp [data-testid="stMarkdownContainer"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
}

/* ── служебные элементы Streamlit. Шапку целиком НЕ скрываем: в ней кнопка раскрытия сайдбара ── */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
[data-testid="stToolbar"], [data-testid="stDeployButton"], .stDeployButton, [data-testid="stDecoration"] { display: none !important; }
header[data-testid="stHeader"] { background: transparent; }

/* ── контейнер и отступы ── */
.block-container, [data-testid="stMainBlockContainer"] { max-width: 1400px; padding-top: 1rem; padding-bottom: 2rem; }

/* ── заголовки ── */
.stApp h1 { font-size: 28px; font-weight: 700; color: #1A3A6B; margin-bottom: 0.6rem; padding-top: 0.2rem; }
.stApp h2 { font-size: 22px; font-weight: 600; color: #1A3A6B; margin-bottom: 0.5rem; }
.stApp h3 { font-size: 18px; font-weight: 600; color: #1A3A6B; margin-bottom: 0.4rem; }

/* ── st.metric ── */
[data-testid="stMetric"] { background: #FFFFFF; border-radius: 12px; box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    padding: 16px; border: 1px solid #E5E7EB; }
[data-testid="stMetricValue"] { font-size: 24px; font-weight: 700; color: #1A3A6B; }
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p { font-size: 12px; color: #6B7280; }

/* ── сайдбар ── */
[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #E5E7EB; }
[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] { border-radius: 12px; border-color: #E5E7EB; }
.rx-brand { font-size: 17px; font-weight: 700; color: #1A3A6B; line-height: 1.25; }
.rx-brand span { display: block; font-size: 12px; font-weight: 500; color: #6B7280; margin-top: 2px; }
.rx-hr { border: 0; border-top: 1px solid #E5E7EB; margin: 10px 0 14px 0; }

/* ── вкладки (запасной вариант без st.navigation и вложенные вкладки) ── */
button[data-baseweb="tab"] { color: #6B7280; font-weight: 500; }
button[data-baseweb="tab"][aria-selected="true"] { color: #1A3A6B; font-weight: 600; }
[data-baseweb="tab-highlight"] { background-color: #1A3A6B !important; height: 3px !important; }
[data-baseweb="tab-border"] { background-color: #E5E7EB !important; }

/* ── кнопки и таблицы ── */
button[kind="primary"] { background-color: #1A3A6B; border-color: #1A3A6B; font-weight: 600; }
button[kind="primary"]:hover { background-color: #14305A; border-color: #14305A; }
[data-testid="stDataFrame"] { border: 1px solid #E5E7EB; border-radius: 12px; overflow: hidden; }

/* ── скроллбар ── */
* { scrollbar-width: thin; scrollbar-color: #C5CCD8 transparent; }
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #C5CCD8; border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: #9AA5B8; }

/* ── компоненты ui/components.py ── */
.rx-pill { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; line-height: 1.6; white-space: nowrap; }
.rx-kpi { background: #FFFFFF; border-radius: 12px; box-shadow: 0 1px 3px rgba(0,0,0,0.06); padding: 16px; border: 1px solid #E5E7EB; margin-bottom: 8px; }
.rx-kpi-label { font-size: 12px; color: #6B7280; font-weight: 500; }
.rx-kpi-icon { margin-right: 6px; }
.rx-kpi-value { font-size: 24px; font-weight: 700; color: #1F2937; line-height: 1.3; margin-top: 2px; }
.rx-kpi-delta { font-size: 12px; font-weight: 600; margin-top: 2px; }
.rx-section { border-bottom: 1px solid #E5E7EB; padding-bottom: 6px; margin: 8px 0 14px 0; }
.rx-section-title { font-size: 18px; font-weight: 600; color: #1A3A6B; }
.rx-section-sub { font-size: 13px; color: #6B7280; margin-top: 2px; }
.rx-empty { text-align: center; padding: 40px 16px; background: #FFFFFF; border: 1px dashed #D1D5DB; border-radius: 12px; }
.rx-empty-icon { font-size: 34px; margin-bottom: 6px; }
.rx-empty-title { font-size: 16px; font-weight: 600; color: #1A3A6B; }
.rx-empty-text { font-size: 13px; color: #6B7280; margin-top: 4px; }
.rx-note { font-size: 12px; color: #6B7280; margin-left: 6px; }
"""


def inject_custom_css():
    """Подключает CSS на каждый прогон скрипта (st.markdown с unsafe_allow_html). Вызывать в начале main(), после set_page_config."""
    st.markdown("<style>" + CSS + "</style>", unsafe_allow_html=True)
