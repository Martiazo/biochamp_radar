"""
Совместимость с версиями Streamlit. Приложение рассчитано на streamlit>=1.30; новые возможности включаются по ПРИСУТСТВИЮ API,
иначе работает запасной вариант (fallback).

  возможность                                   нужна версия      fallback
  st.navigation + st.Page (многостраничность)   >= 1.36           st.tabs + CSS
  st.segmented_control (фильтр)                 >= 1.40           st.radio(horizontal=True)
  st.text_input(icon=...)                       новые версии      поле без иконки
  st.container(border=True)                     >= 1.29           обычный st.container()
  «на всю ширину»: use_container_width / width="stretch" — зависит от версии, определяется по сигнатуре функции
"""
import inspect

import streamlit as st


def accepts(fn, name):
    """True, если функция принимает именованный параметр name (так проверяем возможности версии без сравнения номеров)."""
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def wide_kwargs(fn):
    """
    kwargs «растянуть на всю ширину» для st.dataframe / st.button / st.plotly_chart.
    Старые версии: use_container_width=True. Новые, где этот параметр удалён: width="stretch". Если нет ни того, ни другого — {}.
    """
    if accepts(fn, "use_container_width"):
        return {"use_container_width": True}
    if accepts(fn, "width"):
        return {"width": "stretch"}
    return {}


def supports_navigation():
    """st.navigation / st.Page — Streamlit >= 1.36."""
    return hasattr(st, "navigation") and hasattr(st, "Page")


def supports_segmented_control():
    """st.segmented_control — Streamlit >= 1.40."""
    return hasattr(st, "segmented_control")


def bordered_container():
    """Контейнер с рамкой (Streamlit >= 1.29); на старых версиях — обычный контейнер."""
    try:
        return st.container(border=True)
    except TypeError:
        return st.container()
