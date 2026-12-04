"""
Изварино Фарма: Радар перспективных молекул (MVP v2). Фокус: рак предстательной железы (РПЖ).

Источники:  США — ClinicalTrials.gov API v2 | Япония — jRCT (шлюз Pipeworx) -> CT.gov (центры в Японии)
            Китай — ручной экспорт ChiCTR (если загружен) -> CT.gov (центры в Китае) -> экспорт ICTRP -> демо (is_demo=True).

Зависимости:  pip install streamlit pandas requests plotly openpyxl
Запуск:       streamlit run app.py
"""
import io
import logging
import os
import re
import sqlite3
import time
from html import escape as _html_escape  # noqa: F401 (зарезервировано под HTML-вывод)
from contextlib import contextmanager
from datetime import date, datetime, timedelta

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from ui.compat import accepts, bordered_container, supports_navigation, supports_segmented_control, wide_kwargs
from ui.components import class_short, empty_state, kpi_card, section_header, status_badge, status_badge_html
from ui.theme import inject_custom_css

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("radar")

# ───────────────────────── Конфигурация (ключи и токены — из переменных окружения) ─────────────────────────
DB_PATH = "radar.db"
CT_URL = "https://clinicaltrials.gov/api/v2/studies"
PIPEWORX_URL = "https://gateway.pipeworx.io/v1/tools"
# Шлюз Pipeworx по описанию инструмента jp_jrct_search работает БЕЗ ключа. Если у вас платный план — ключ берётся на
# https://pipeworx.io. У самого реестра jRCT публичного API-ключа нет; имя JRCT_API_KEY оставлено как заглушка по ТЗ.
PIPEWORX_API_KEY = os.getenv("PIPEWORX_API_KEY") or os.getenv("JRCT_API_KEY", "")
JRCT_MAX_PAGES = int(os.getenv("JRCT_MAX_PAGES", "3"))      # 50 записей на страницу
JRCT_MAX_DETAIL = int(os.getenv("JRCT_MAX_DETAIL", "60"))   # лимит запросов карточек (каждый вызов шлюза платный/квотируемый)
ICTRP_EXPORT_PATH = os.getenv("ICTRP_EXPORT_PATH", "")          # путь к CSV-экспорту ICTRP (резервный канал)

RF_POPULATION = 100_000   # популяция РПЖ в РФ (по ТЗ, условное значение — заменить данными онкорегистра)
RAMP_YEARS = 3            # за сколько лет после выхода доля назначений доходит до целевой (допущение)
MAX_SHARE = 0.50          # верхняя граница доли назначений (слайдер 1–50%)

# ВОРОНКА РФ:  база РПЖ × доля мКРРПЖ × доля целевой когорты × доступ × назначения
# 1) Доля мКРРПЖ среди больных РПЖ на учёте — ЭКСПЕРТНОЕ допущение 5% (слайдер 1–40%). 344 тыс. × 5% ≈ 17,2 тыс. пациентов мКРРПЖ —
#    того же порядка, что ≈12 тыс. новых случаев IV стадии в год (это разные величины: IV стадия при выявлении ≠ пул мКРРПЖ).
#    Прямого опубликованного источника нет: заменить данными онкорегистра. Без этого множителя воронка PARP завышалась в разы (HRR считается от мКРРПЖ, а не от всего РПЖ).
MCRPC_SHARE = 0.05
# 2) PARP-ингибиторы: доля HRR-мутаций среди больных мКРРПЖ в РФ — исследование ADAM (Онкоурология, 2024, т.20 №2, с.87–100,
#    DOI 10.17650/1726-9776-2024-20-2-87-100): 329 больных, 20 центров, NGS по 14 генам HRR; в аннотации «59 (19,28%) из 329».
#    ВНИМАНИЕ: 59/329 арифметически = 17,9% (а 19,28% дало бы 59/306) — расхождение внутри публикации, уточнить по полному тексту.
#    Промежуточный анализ ADAM: 59/300 = 19,7%.
HRR_SHARE = 0.1928
# 3) PSMA-терапия (Lu-177-PSMA-617 и др.): доля больных после 2-й линии — ЭКСПЕРТНОЕ допущение 40%.
POST_2L_SHARE = 0.40
# 4) Прочие молекулы (не PARP и не PSMA): общая экспертная доля целевой когорты 30%.
OTHER_SHARE = 0.30
COHORT_SRC = {
    "PARP-ингибитор": "Доля HRR-мутаций при мКРРПЖ — 19,28% (ADAM, Онкоурология, 2024, 59/329)",
    "Радиофармацевтика": "Доля пациентов после 2-й линии — экспертное допущение (40%): точной открытой статистики по РФ нет",
    "Прочее": "Доля целевой когорты — экспертное допущение (30%): молекула не относится к PARP/PSMA",
    "mcrpc": "Доля мКРРПЖ среди больных РПЖ — экспертное допущение (5%; 344 тыс. × 5% ≈ 17,2 тыс. пациентов): заменить данными онкорегистра",
}
# Сценарии: (множитель цены, множитель доли назначений, сдвиг года выхода). Слайд 8 кейса: цена, доля назначений, год выхода.
SCENARIOS = {"Низкий": (0.8, 0.6, 1), "Базовый": (1.0, 1.0, 0), "Высокий": (1.15, 1.4, -1)}

DEFAULT_DISEASE = "prostate_cancer"
# Конфигурация заболеваний. РАБОТАЕТ ТОЛЬКО РПЖ: справочники SYNONYMS / STANDARD / APPROVED / OWNERS / демо-данные пока РПЖ-специфичны.
# Шаблоны ниже (rf_population=None) блокируются в интерфейсе, пока не заполнены; чужие доли (HRR и др.) в них не подставляются.
DISEASE_CONFIG = {
    "prostate_cancer": {
        "name": "Рак предстательной железы", "query_en": "prostate cancer", "query_jp": "前立腺癌", "query_cn": "前列腺癌", "icd10": "C61",
        # ≈344 тыс. больных РПЖ на учёте и ≈12 тыс. новых случаев IV стадии — данные за 2024 г. Источник: gxpnews.net (авг. 2025,
        # вторичный); первичный — МНИОИ им. Герцена, «Состояние онкологической помощи населению России в 2024 году». Сверить с первоисточником.
        "rf_population": 344_000, "rf_incidence_iv": 12_000,
        "population_src": "Популяция: ≈344 тыс. больных РПЖ на учёте, данные за 2024 г. (вторичный источник; первоисточник — МНИОИ им. Герцена)",
        "target_share": MCRPC_SHARE, "biomarker_share": HRR_SHARE, "post_2l_share": POST_2L_SHARE, "other_share": OTHER_SHARE,
        "stage_label": "Доля мКРРПЖ", "stage_short": "мКРРПЖ", "stage_src": COHORT_SRC["mcrpc"],
        # МНН из ЖНВЛП, закрывающие то же показание — ЛАТИНИЦЕЙ (сравнение идёт с латинским нормализованным ключом молекулы)
        "zh_vnlp_analogs": ["abiraterone", "enzalutamide", "apalutamide", "darolutamide"],
    },
    "breast_cancer": {
        "name": "Рак молочной железы", "query_en": "breast cancer", "query_jp": "乳癌", "query_cn": "乳腺癌", "icd10": "C50",
        # ⚠️ ПОПУЛЯЦИЯ: заполнить по МНИОИ им. Герцена «Состояние онкологической помощи населению России в 2024 г.».
        # Пока None — воронка заблокирована в UI. Для пилота можно временно 80 000, но помечать «требует верификации».
        "rf_population": None, "rf_incidence_iv": None,
        "population_src": "Требует заполнения: МНИОИ им. Герцена, 2024 г.",
        # ⚠️ СЕМАНТИКА НЕ ОДНОЗНАЧНА: в ТЗ target_share и biomarker_share описаны как «HER2+ 20%, экспертное». Движок же использует
        # target_share как долю ЦЕЛЕВОЙ СТАДИИ (слайдер «в базовой популяции»), а biomarker_share для не-РПЖ НЕ применяется.
        # Уточнить до снятия блокировки rf_population.
        "target_share": 0.20, "biomarker_share": 0.20, "post_2l_share": 0.40, "other_share": 0.30,
        "zh_vnlp_analogs": ["trastuzumab", "pertuzumab", "capecitabine", "doxorubicin", "paclitaxel", "docetaxel"],
        "stage_label": "Доля целевой стадии (экспертная)", "stage_short": "целевая стадия",
        "stage_src": "Доля целевой стадии — экспертное допущение (20%), требует верификации",
    },
    "lung_cancer": {"name": "Рак лёгкого", "query_en": "lung cancer", "query_jp": "肺癌", "query_cn": "肺癌", "icd10": "C34",
                    "rf_population": None, "rf_incidence_iv": None, "population_src": "", "target_share": None,
                    "biomarker_share": None, "post_2l_share": None, "other_share": 0.30, "zh_vnlp_analogs": []},
}

COLS = ["Country", "Trial_ID", "Drug_Name", "Sponsor", "Phase_Label", "Phase_Num", "Status",
        "Start_Date", "Posted_Date", "URL", "Source", "is_demo",
        "Enrollment", "Allocation", "InterventionModel", "PrimaryOutcome"]
# Поля Enrollment/Allocation/InterventionModel/PrimaryOutcome заполняются только для США (ClinicalTrials.gov v2).
# Для Японии/Китая остаются пустыми, если источник их не отдаёт.
# Start_Date = дата события, Posted_Date = дата публикации записи, Fetched_At (в БД) = дата загрузки.


# ───────────────────────── 1. SQLite-кэш ─────────────────────────
@contextmanager
def db():
    con = sqlite3.connect(DB_PATH)
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init_db():
    """Создаёт radar.db; мигрирует базу v1 (добавляет is_demo и удаляет старую имитацию Японии/Китая)."""
    with db() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS trials (
            Country TEXT, Trial_ID TEXT, Drug_Name TEXT, Sponsor TEXT, Phase_Label TEXT, Phase_Num INTEGER,
            Status TEXT, Start_Date TEXT, Posted_Date TEXT, URL TEXT, Source TEXT, is_demo INTEGER DEFAULT 0,
            Period_Start TEXT, Period_End TEXT, Fetched_At TEXT)""")
        c.execute("""CREATE TABLE IF NOT EXISTS fetch_log (
            Country TEXT, Period_Start TEXT, Period_End TEXT, Fetched_At TEXT, Source TEXT, Rows INTEGER,
            PRIMARY KEY (Country, Period_Start, Period_End))""")
        if "is_demo" not in [r[1] for r in c.execute("PRAGMA table_info(trials)")]:
            c.execute("ALTER TABLE trials ADD COLUMN is_demo INTEGER DEFAULT 0")
        c.execute("DELETE FROM trials WHERE Source='demo'")      # имитация из v1 не должна выдаваться за реальные данные
        c.execute("DELETE FROM fetch_log WHERE Source='demo'")
        # Миграция v2.1: клинические поля
        existing = [r[1] for r in c.execute("PRAGMA table_info(trials)")]
        if "Enrollment" not in existing:  # старый кэш США не содержит клинических полей — сбрасываем, чтобы перезагрузить
            c.execute("DELETE FROM trials WHERE Country='США'")
            c.execute("DELETE FROM fetch_log WHERE Country='США'")
        for col, typ in [("Enrollment", "INTEGER DEFAULT 0"), ("Allocation", "TEXT"),
                         ("InterventionModel", "TEXT"), ("PrimaryOutcome", "TEXT")]:
            if col not in existing:
                c.execute(f"ALTER TABLE trials ADD COLUMN {col} {typ}")
        # Миграция v3: кэш различает заболевания (ключ fetch_log = «страна|заболевание»), иначе смена болезни отдала бы чужие данные
        if "Disease" not in existing:
            c.execute("ALTER TABLE trials ADD COLUMN Disease TEXT DEFAULT 'prostate_cancer'")
        c.execute("UPDATE fetch_log SET Country = Country || '|prostate_cancer' WHERE Country NOT LIKE '%|%'")
        # Миграция v4: счётчики аудита (QA) в fetch_log и таблицы снимков (срезов) для сравнения «срез 1 vs срез 2»
        for col in ("Seen", "No_Phase", "No_Date", "Out_Period"):
            if col not in [r[1] for r in c.execute("PRAGMA table_info(fetch_log)")]:
                c.execute(f"ALTER TABLE fetch_log ADD COLUMN {col} INTEGER")
        c.execute("""CREATE TABLE IF NOT EXISTS snapshots (
            Snapshot_ID INTEGER PRIMARY KEY AUTOINCREMENT, Created_At TEXT, Disease TEXT, Period_Start TEXT, Period_End TEXT,
            Exclude_Std INTEGER, Raw_Rows INTEGER, Demo_Rows INTEGER, Molecules INTEGER)""")
        c.execute("""CREATE TABLE IF NOT EXISTS snapshot_molecules (
            Snapshot_ID INTEGER, Mol_Key TEXT, Molecule TEXT, Class TEXT, Max_Phase INTEGER, Phase_Label TEXT, Status_Kind TEXT,
            Countries TEXT, Trials_Count INTEGER, Neg_Trials INTEGER, Rating INTEGER, Approved INTEGER, Has_Demo INTEGER)""")


def get_country_data(country, fetch_fn, demo_fn, start, end, ictrp_df=None, use_cache=True, disease_key=DEFAULT_DISEASE):
    """
    Цепочка: кэш SQLite -> источник -> экспорт ICTRP -> демо. Демо и ICTRP-записи в кэш НЕ пишутся.
    Кэш ключуется «страна|заболевание|период». use_cache=False или df.attrs["no_cache"] — данные из файла пользователя:
    кэш по периоду отдал бы старые данные при смене файла.
    """
    s, e, ck = start.isoformat(), end.isoformat(), f"{country}|{disease_key}"
    if use_cache:
        with db() as c:
            hit = c.execute("SELECT Fetched_At, Seen, No_Phase, No_Date, Out_Period FROM fetch_log "
                            "WHERE Country=? AND Period_Start=? AND Period_End=?", (ck, s, e)).fetchone()
            if hit:
                df = pd.read_sql_query("SELECT * FROM trials WHERE Country=? AND Disease=? AND Period_Start=? AND Period_End=?",
                                       c, params=(country, disease_key, s, e))
                df["is_demo"] = df["is_demo"].astype(bool)
                out = df[COLS].copy()
                if hit[1] is not None:   # счётчики аудита сохраняются вместе с кэшем
                    out.attrs["qa"] = dict(seen=hit[1], no_phase=hit[2], no_date=hit[3], out_period=hit[4])
                return out, f"{country}: из кэша radar.db (загружено {hit[0]})", False
    try:
        df = fetch_fn(start, end)
    except Exception as ex:  # fetch_us_data бросает исключения; остальные возвращают пустой df с attrs["error"]
        df = _empty(f"{type(ex).__name__}: {ex}")
    err = df.attrs.get("error")
    if err:
        log.error("%s: источник недоступен: %s", country, err)
        if ictrp_df is not None and (ictrp_df["Country"] == country).any():
            return ictrp_df[ictrp_df["Country"] == country], f"{country}: основной источник недоступен ({err}); взяты записи из экспорта ICTRP", False
        return demo_fn(start, end), f"{country}: источник недоступен ({err}) — используются ДЕМО-данные (is_demo=True), в кэш не сохранены", True
    if not use_cache or df.attrs.get("no_cache"):
        return df, f"{country}: загружено из файла пользователя (записей: {len(df)}), в кэш не сохраняется", False
    now = datetime.now().isoformat(timespec="seconds")
    src = df["Source"].iloc[0] if len(df) else "api"
    with db() as c:
        c.execute("DELETE FROM trials WHERE Country=? AND Disease=? AND Period_Start=? AND Period_End=?", (country, disease_key, s, e))
        df.assign(Period_Start=s, Period_End=e, Fetched_At=now, Disease=disease_key).to_sql("trials", c, if_exists="append", index=False)
        qa = df.attrs.get("qa") or {}
        c.execute("INSERT OR REPLACE INTO fetch_log (Country, Period_Start, Period_End, Fetched_At, Source, Rows, Seen, No_Phase, No_Date, Out_Period) "
                  "VALUES (?,?,?,?,?,?,?,?,?,?)", (ck, s, e, now, src, len(df), qa.get("seen"), qa.get("no_phase"), qa.get("no_date"), qa.get("out_period")))
    return df, f"{country}: загружено (источник: {src}, записей: {len(df)}), сохранено в radar.db", False


# ───────────────────────── 2. Утилиты разбора ответов ─────────────────────────
def _empty(err=None):
    df = pd.DataFrame(columns=COLS)
    if err:
        df.attrs["error"] = err
    return df


ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "1": 1, "2": 2, "3": 3, "4": 4}
ROM_LABEL = {1: "I", 2: "II", 3: "III", 4: "IV"}


def parse_phase_text(text):
    """'Phase 2-3', 'Phase II/III', '第III相', 'Ⅱ期' -> (макс. фаза для скоринга, подпись с совмещёнными фазами)."""
    t = str(text).lower()
    for a, b in (("ⅰ", "i"), ("ⅱ", "ii"), ("ⅲ", "iii"), ("ⅳ", "iv")):
        t = t.replace(a, b)
    nums = sorted({ROMAN[x] for x in re.findall(r"(?<![a-z0-9])(iii|ii|iv|i|[1-4])(?![a-z0-9])", t)})
    if not nums:
        return None, None
    return min(max(nums), 3), "/".join(ROM_LABEL[n] for n in nums)  # IV (пострегистрационная) приравнена к III


def _walk(o):
    if isinstance(o, dict):
        for k, v in o.items():
            yield str(k), v
            yield from _walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v)


def _find(o, *subs):
    """Первое непустое значение, ключ которого содержит одну из подстрок. Нужно, т.к. схемы карточек jRCT/ChiCTR
    не зафиксированы в документации — поиск устойчив к вложенности и смене имён полей."""
    for k, v in _walk(o):
        kk = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "_", k.lower())   # "Date of first enrollment" == "date_of_first_enrollment"
        if any(s in kk for s in subs) and v not in (None, "", [], {}):
            return v
    return None


def _text(v):
    if v is None:
        return ""
    if isinstance(v, dict):
        v = list(v.values())
    if isinstance(v, list):
        return "; ".join(_text(x) for x in v)
    return str(v)


def _to_date(s):
    """Парсит 2023-04-15, 2023/04/15, 2023年4月15日, 2023年4月, 'Apr 15, 2023', '15 Apr 2023'."""
    s = str(s or "").strip()
    if not s:
        return None
    # Китайские разделители: 年/月/日 → дефисы
    s = s.replace("年", "-").replace("月", "-").replace("日", "")
    s = re.sub(r"-+", "-", s).strip("-")
    m = re.search(r"\d{4}[-/.]\d{1,2}(?:[-/.]\d{1,2})?", s)
    if m:
        txt = m.group(0).replace("/", "-").replace(".", "-")
    else:
        m = re.search(r"[A-Za-z]{3,9}\.? \d{1,2}, \d{4}", s) or re.search(r"\d{1,2} [A-Za-z]{3,9} \d{4}", s)
        if not m:
            return None
        txt = m.group(0).replace(".", "")
    try:
        d = pd.to_datetime(txt, errors="coerce")
    except Exception:
        return None
    return None if pd.isna(d) else d.date()


def _split_drugs(text):
    """Разбивает поле «вмешательства» на отдельные препараты (учитывает китайские связки 联合/及/与/和)."""
    out = []
    for part in re.split(r"[\n;；,，、+＋]|联合|加用|合用|及|与|和|\bversus\b|\bplus\b|\bcombined with\b", str(text), flags=re.I):
        part = part.strip()
        if re.match(r"(device|procedure|behavio|radiation|diagnostic|手术|器械)", part, re.I):
            continue
        part = re.sub(r"^(drug|biological|other|experimental|control|treatment|intervention|arm\s*\d*|group\s*\w*|"
                      r"试验组\w*|对照组\w*|实验组\w*|药物)\s*[:：]\s*", "", part, flags=re.I).strip()
        if 2 < len(part) <= 80:
            out.append(part)
    return out


# ───────────────────────── 3. Сбор данных ─────────────────────────
PHASE_NUM = {"EARLY_PHASE1": 1, "PHASE1": 1, "PHASE2": 2, "PHASE3": 3, "PHASE4": 3}
PHASE_ROM = {"EARLY_PHASE1": "I", "PHASE1": "I", "PHASE2": "II", "PHASE3": "III", "PHASE4": "IV"}
DRUG_TYPES = {"DRUG", "BIOLOGICAL", "GENETIC", "COMBINATION_PRODUCT"}


def parse_phases(phases):
    nums = [PHASE_NUM[p] for p in phases if p in PHASE_NUM]
    if not nums:
        return None, None
    return max(nums), "/".join(dict.fromkeys(PHASE_ROM[p] for p in phases if p in PHASE_ROM))


def _get_with_retry(url, params, max_attempts=3, timeout=30):
    """HTTP GET с retry на 429/5xx/сетевые сбои и экспоненциальной паузой. Прочие 4xx (например 400) не повторяются."""
    last_ex = None
    for attempt in range(max_attempts):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 429:
                wait = 2 ** attempt
                log.warning("CT.gov 429, retry %s/%s через %ss", attempt + 1, max_attempts, wait)
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r
        except requests.exceptions.RequestException as ex:
            last_ex = ex
            resp = getattr(ex, "response", None)
            if resp is not None and resp.status_code < 500:
                raise  # клиентская ошибка — повтор бессмысленен
            if attempt < max_attempts - 1:
                time.sleep(2 ** attempt)
    raise last_ex or RuntimeError("max retries exceeded")


# Поля CT.gov v2 (имена подтверждены кроссвалком API): модули не нужно тянуть целиком — это ×10 к размеру ответа.
US_FIELDS = ("NCTId,Phase,OverallStatus,StartDate,LastUpdatePostDate,LeadSponsorName,InterventionName,InterventionType,"
             "EnrollmentCount,DesignAllocation,DesignInterventionModel,PrimaryOutcomeMeasure")


def _ctgov_query(start_date, end_date, disease_key, country, source, location=None, max_pages=5):
    """
    Общий запрос ClinicalTrials.gov v2 (США; Япония и Китай — исследования с центрами в стране: AREA[LocationCountry]).
    Страховки при HTTP 400: сначала без `fields`, затем фильтр страны через query.locn.
    """
    cfg = DISEASE_CONFIG[disease_key]
    adv = f"AREA[StartDate]RANGE[{start_date:%Y-%m-%d},{end_date:%Y-%m-%d}]"
    params = {"query.cond": cfg["query_en"], "filter.advanced": adv + (f" AND AREA[LocationCountry]{location}" if location else ""),
              "fields": US_FIELDS, "pageSize": 200, "format": "json"}
    rows, seen, no_phase = [], 0, 0
    for page in range(max_pages):
        for attempt in range(3):
            try:
                r = _get_with_retry(CT_URL, params)
                break
            except requests.exceptions.HTTPError:
                if page > 0 or attempt == 2:
                    raise
                if "fields" in params:
                    params.pop("fields")
                elif location and "query.locn" not in params:
                    params["filter.advanced"], params["query.locn"] = adv, location
                else:
                    raise
        js = r.json()
        for study in js.get("studies", []):
            seen += 1
            p = study.get("protocolSection", {})
            nct = p.get("identificationModule", {}).get("nctId", "")
            num, label = parse_phases(p.get("designModule", {}).get("phases", []))
            if num is None:
                no_phase += 1   # N/A, наблюдательные и поведенческие исследования — без фазы
                continue
            stt = p.get("statusModule", {})
            sponsor = p.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {}).get("name", "")
            try:
                enrollment = int(p.get("designModule", {}).get("enrollmentInfo", {}).get("count") or 0)
            except (TypeError, ValueError):
                enrollment = 0
            design = p.get("designModule", {}).get("designInfo", {}) or {}
            outcomes = p.get("outcomesModule", {}).get("primaryOutcomes", []) or []
            primary_outcome = "; ".join(str(o.get("measure", "")) for o in outcomes[:2])[:200]
            for iv in p.get("armsInterventionsModule", {}).get("interventions", []) or []:
                if iv.get("type") in DRUG_TYPES and iv.get("name"):
                    rows.append([country, nct, iv["name"], sponsor, label, num, stt.get("overallStatus", ""),
                                 stt.get("startDateStruct", {}).get("date", ""),
                                 stt.get("lastUpdatePostDateStruct", {}).get("date", ""),
                                 f"https://clinicaltrials.gov/study/{nct}", source, False,
                                 enrollment, design.get("allocation", "") or "", design.get("interventionModel", "") or "", primary_outcome])
        if not js.get("nextPageToken"):
            break
        params["pageToken"] = js["nextPageToken"]
    df = pd.DataFrame(rows, columns=COLS)
    df.attrs["qa"] = {"seen": seen, "no_phase": no_phase, "no_date": 0, "out_period": 0}  # период фильтруется на стороне API
    return df


def fetch_us_data(start_date, end_date, disease_key=DEFAULT_DISEASE):
    """США. Реальный API ClinicalTrials.gov v2 + клинические поля (выборка, дизайн, конечные точки)."""
    return _ctgov_query(start_date, end_date, disease_key, "США", "ctgov")


def _fetch_ctgov_country(start_date, end_date, disease_key, country, source, location):
    """Резерв для Японии/Китая: исследования из CT.gov с центрами в стране. Пусто/ошибка -> attrs["error"], чтобы цепочка шла дальше."""
    try:
        df = _ctgov_query(start_date, end_date, disease_key, country, source, location, max_pages=3)
    except Exception as ex:
        return _empty(f"CT.gov ({location}): {type(ex).__name__}: {ex}")
    return df if len(df) else _empty(f"CT.gov ({location}): записей нет")


def _pipeworx(tool, payload):
    h = {"Content-Type": "application/json"}
    if PIPEWORX_API_KEY:
        h["Authorization"] = f"Bearer {PIPEWORX_API_KEY}"
    r = requests.post(f"{PIPEWORX_URL}/{tool}", json=payload, headers=h, timeout=45)
    r.raise_for_status()
    return r.json()


def fetch_japan_data(start_date, end_date, disease_key=DEFAULT_DISEASE):
    """
    Япония. jRCT через шлюз Pipeworx (POST .../v1/tools/jp_jrct_search; тело запроса = аргументы инструмента).
    Схема ответа ПОИСКА проверена по описанию инструмента: trial_id, status, published_on, record_url_en. Но поиск НЕ отдаёт
    фазу, вмешательства и дату начала, поэтому для каждой записи вызывается jp_jrct_get (схема которого мной не проверена —
    разбор устойчивый, имя параметра перебирается). Даты в поиске нет, поэтому период применяется по дате начала из карточки.
    При любой ошибке: логируем и возвращаем ПУСТОЙ DataFrame с attrs["error"] (не падаем).
    """
    try:
        hits = []
        for page in range(1, JRCT_MAX_PAGES + 1):
            js = _pipeworx("jp_jrct_search", {"query": DISEASE_CONFIG[disease_key]["query_en"], "limit": 50, "page": page})
            hits += js.get("trials", [])
            if not js.get("next_page"):
                break
        qa = {"seen": len(hits), "no_phase": 0, "no_date": 0, "out_period": 0}
        lo = start_date - timedelta(days=365)  # эвристика: запись опубликована не сильно раньше начала исследования
        hits = [h for h in hits if (_to_date(h.get("published_on")) or lo) >= lo]
        qa["out_period"] += qa["seen"] - len(hits) + max(0, len(hits) - JRCT_MAX_DETAIL)   # отсев по дате публикации и по лимиту карточек
        hits.sort(key=lambda h: str(h.get("published_on") or ""), reverse=True)
        rows, fails = [], 0
        for h in hits[:JRCT_MAX_DETAIL]:
            tid, rec = h.get("trial_id", ""), None
            for arg in ("trial_id", "id", "jrct_id"):
                try:
                    rec = _pipeworx("jp_jrct_get", {arg: tid})
                    break
                except Exception as ex:
                    log.warning("jp_jrct_get(%s=%s): %s", arg, tid, ex)
            time.sleep(0.3)  # jRCT просит не собирать данные массово — держим щадящий темп
            if rec is None:
                fails += 1
                continue
            sd = _to_date(_text(_find(rec, "first_enrol", "start")))
            num, label = parse_phase_text(_text(_find(rec, "phase")))
            if sd is None:
                qa["no_date"] += 1
                continue
            if num is None:
                qa["no_phase"] += 1
                continue
            if not (start_date <= sd <= end_date):
                qa["out_period"] += 1
                continue
            sponsor = _text(_find(rec, "sponsor", "organi"))[:120]
            for drug in _split_drugs(_text(_find(rec, "intervention"))):
                rows.append(["Япония", tid, drug, sponsor, label, num, h.get("status") or h.get("status_en") or "",
                             sd.isoformat(), str(h.get("published_on") or ""),
                             h.get("record_url_en") or f"https://jrct.mhlw.go.jp/en-latest-detail/{tid}", "jrct", False,
                             0, "", "", ""])
        if hits and fails == len(hits[:JRCT_MAX_DETAIL]):
            return _empty("jp_jrct_get не вернул ни одной карточки")
        qa["out_period"] += fails   # карточки, которые шлюз не отдал
        df = pd.DataFrame(rows, columns=COLS)
        df.attrs["qa"] = qa
        return df
    except Exception as ex:
        log.exception("fetch_japan_data")
        return _empty(f"{type(ex).__name__}: {ex}")


def _read_table(src):
    """CSV или XLSX из пути либо из загрузчика Streamlit; для CSV пробуем UTF-8, затем GB18030 (типично для китайских выгрузок)."""
    if str(getattr(src, "name", src)).lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(src, dtype=str).fillna("")
    for enc in ("utf-8-sig", "gb18030"):
        try:
            if hasattr(src, "seek"):
                src.seek(0)
            return pd.read_csv(src, dtype=str, encoding=enc).fillna("")
        except UnicodeDecodeError:
            continue
    raise ValueError("не удалось определить кодировку файла")


def fetch_chictr_csv(path, start_date=None, end_date=None, disease_key=DEFAULT_DISEASE):
    """
    Китай. РУЧНОЙ экспорт: на chictr.org.cn поиск «前列腺癌» -> Export -> загрузить файл в боковой панели (path — путь или файл).
    У ChiCTR нет публичного API; ручная выгрузка исключает обход защиты сайта. Файл не загружен -> пустой DataFrame с
    attrs["error"], дальше цепочка уходит в ICTRP или демо (is_demo=True). Имена колонок подбираются по подстрокам
    (английские и китайские варианты); реальный формат экспорта мной не сверялся — при несовпадении покажем найденные колонки.
    """
    if path is None or path == "":
        return _empty("файл ChiCTR CSV не загружен (экспорт с chictr.org.cn, поиск «前列腺癌»)")
    try:
        df = _read_table(path)
        low = {c.strip().lower(): c for c in df.columns}
        col = lambda *subs: next((orig for k, orig in low.items() if any(x in k for x in subs)), None)
        c_id, c_ph = col("registration number", "注册号", "regno"), col("phase", "stage", "阶段")
        c_iv, c_dt = col("intervention", "干预"), col("execute time", "study execute", "实施时间", "start")
        c_st, c_cond, c_sp = col("recruit", "征募", "status"), col("condition", "disease", "疾病"), col("applicant", "institution", "sponsor", "单位")
        c_reg = col("registration date", "注册时间", "注册日期")
        miss = [n for n, c in (("номер", c_id), ("фаза", c_ph), ("вмешательства", c_iv), ("дата начала", c_dt)) if c is None]
        if miss:
            return _empty(f"в файле не найдены колонки: {', '.join(miss)}; есть: {', '.join(map(str, df.columns[:10]))}")
        cfg = DISEASE_CONFIG[disease_key]
        cond_re = re.compile(re.escape(cfg["query_cn"][:3]) + "|" + re.escape(cfg["query_en"].split()[0].lower()[:7]))
        rows, qa = [], {"seen": len(df), "no_phase": 0, "no_date": 0, "out_period": 0}
        for _, r in df.iterrows():
            num, label = parse_phase_text(r[c_ph])
            sd = _to_date(r[c_dt])
            if sd is None:
                qa["no_date"] += 1
                continue
            if num is None:
                qa["no_phase"] += 1
                continue
            if start_date and not (start_date <= sd <= end_date):
                qa["out_period"] += 1
                continue
            if c_cond and r[c_cond] and not cond_re.search(r[c_cond].lower()):
                qa["out_period"] += 1   # не по теме (заболевание не совпало)
                continue
            reg = _to_date(r[c_reg]) if c_reg else None
            for drug in _split_drugs(r[c_iv]):
                rows.append(["Китай", r[c_id], drug, r[c_sp][:120] if c_sp else "", label, num,
                             r[c_st][:40] if c_st else "", sd.isoformat(), reg.isoformat() if reg else "", "", "chictr_csv", False,
                             0, "", "", ""])
        out = pd.DataFrame(rows, columns=COLS)
        out.attrs["qa"] = qa
        return out
    except Exception as ex:
        log.exception("fetch_chictr_csv")
        return _empty(f"{type(ex).__name__}: {ex}")


def fetch_ictrp_data(start_date, end_date, source=None, disease_key=DEFAULT_DISEASE):
    """
    РЕЗЕРВ: WHO ICTRP. Публичного API у ICTRP нет: XML Web Service — по договорённости с ВОЗ (может быть платным), crawling-доступ
    требует логина и сейчас недоступен, а портал — форма ASP.NET (ViewState), которую нельзя надёжно опрашивать через requests.
    Поэтому читаем CSV, выгруженный вручную с trialsearch.who.int (поиск «prostate cancer» -> Export). Имена колонок подбираются
    нечувствительно к регистру; формат экспорта мной не сверялся с реальным файлом.
    """
    src = source or ICTRP_EXPORT_PATH
    if not src:
        return None
    try:
        df = _read_table(src)
        low = {c.strip().lower(): c for c in df.columns}
        col = lambda *n: next((low[x] for x in n if x in low), None)
        c_id, c_reg, c_ph, c_iv = col("trialid", "trial id"), col("source register"), col("phase"), col("intervention")
        c_dt, c_st, c_sp, c_url, c_cond = (col("date enrollement", "date enrollment"), col("recruitment status"),
                                           col("primary sponsor"), col("web address"), col("condition"))
        kw = DISEASE_CONFIG[disease_key]["query_en"].split()[0].lower()[:7]
        rows = []
        for _, r in df.iterrows():
            reg = r[c_reg].lower() if c_reg else ""
            country = ("Япония" if re.search(r"jrct|jprn|umin|japic|jma", reg) else
                       "Китай" if re.search(r"chictr|chinese|cde", reg) else
                       "США" if "clinicaltrials" in reg else None)
            num, label = parse_phase_text(r[c_ph]) if c_ph else (None, None)
            sd = pd.to_datetime(r[c_dt], dayfirst=True, errors="coerce") if c_dt else pd.NaT
            if not country or num is None or pd.isna(sd) or not (start_date <= sd.date() <= end_date):
                continue
            if c_cond and kw not in r[c_cond].lower():
                continue
            for drug in _split_drugs(r[c_iv] if c_iv else ""):
                rows.append([country, r[c_id], drug, r[c_sp] if c_sp else "", label, num, r[c_st] if c_st else "",
                             sd.date().isoformat(), "", r[c_url] if c_url else "", "ictrp", False, 0, "", "", ""])
        return pd.DataFrame(rows, columns=COLS)
    except Exception as ex:
        log.exception("fetch_ictrp_data")
        st.warning(f"Не удалось прочитать экспорт ICTRP: {ex}")
        return None


def fetch_japan_with_fallback(start_date, end_date, disease_key=DEFAULT_DISEASE):
    """Япония: jRCT через Pipeworx -> CT.gov (исследования с центрами в Японии). Дальше (в get_country_data): ICTRP -> демо."""
    df = fetch_japan_data(start_date, end_date, disease_key)
    if not df.attrs.get("error"):
        return df
    log.warning("Япония: Pipeworx недоступен (%s), -> CT.gov", df.attrs["error"])
    df2 = _fetch_ctgov_country(start_date, end_date, disease_key, "Япония", "ctgov_jp", "Japan")
    if not df2.attrs.get("error"):
        return df2
    return _empty(f"jRCT/Pipeworx: {df.attrs['error']}; {df2.attrs['error']}")


def fetch_china_with_fallback(start_date, end_date, manual_file=None, disease_key=DEFAULT_DISEASE):
    """Китай: ручной экспорт ChiCTR (если загружен — приоритетен и не кэшируется) -> CT.gov (центры в Китае). Дальше: ICTRP -> демо."""
    errs = []
    if manual_file is not None:
        df = fetch_chictr_csv(manual_file, start_date, end_date, disease_key)
        if not df.attrs.get("error"):
            df.attrs["no_cache"] = True
            return df
        errs.append(f"ChiCTR CSV: {df.attrs['error']}")
    df2 = _fetch_ctgov_country(start_date, end_date, disease_key, "Китай", "ctgov_cn", "China")
    if not df2.attrs.get("error"):
        return df2
    return _empty("; ".join(errs + [df2.attrs["error"]]))


def _demo(country, prefix, items, start, end):
    """ДЕМО-записи (is_demo=True); даты распределены внутри выбранного периода."""
    span, rows = max((end - start).days, 1), []
    for k, (drug, sponsor, phases, status) in enumerate(items):
        num, label = parse_phases(phases)
        d = start + timedelta(days=int(span * (k + 1) / (len(items) + 1)))
        rows.append([country, f"DEMO-{prefix}-{k+1:02d}", drug, sponsor, label, num, status,
                     d.isoformat(), (d + timedelta(days=7)).isoformat(), "", "demo", True,
                     0, "", "", ""])  # 4 пустых клинических поля
    return pd.DataFrame(rows, columns=COLS)


def demo_us_data(start, end):
    return _demo("США", "US", [
        ("Lu-177-PSMA-617", "Demo Pharma A", ["PHASE3"], "RECRUITING"), ("Niraparib", "Demo Pharma B", ["PHASE3"], "RECRUITING"),
        ("Olaparib", "Demo Pharma C", ["PHASE2"], "ACTIVE_NOT_RECRUITING"), ("MK-5684", "Demo Pharma D", ["PHASE3"], "RECRUITING"),
        ("Capivasertib", "Demo Pharma E", ["PHASE1", "PHASE2"], "RECRUITING")], start, end)


def demo_japan_data(start, end):
    return _demo("Япония", "JP", [
        ("177Lu-PSMA-617", "Demo Japan Pharma", ["PHASE2"], "RECRUITING"), ("TAS-115", "Taiho Pharmaceutical", ["PHASE1", "PHASE2"], "RECRUITING"),
        ("NIRAPARIB", "Demo Japan Pharma", ["PHASE3"], "RECRUITING"), ("オラパリブ", "Demo Japan Pharma", ["PHASE2"], "COMPLETED")], start, end)


def demo_china_data(start, end):
    return _demo("Китай", "CN", [
        ("SHR-3680", "Jiangsu Hengrui", ["PHASE3"], "RECRUITING"), ("LNC-1001", "Demo China Pharma", ["PHASE2"], "RECRUITING"),
        ("氟唑帕利", "Jiangsu Hengrui", ["PHASE2"], "RECRUITING"), ("Pamiparib", "BeiGene", ["PHASE1", "PHASE2"], "RECRUITING")], start, end)


def demo_breast_data(start, end, country="США"):
    """ДЕМО РМЖ (is_demo=True, спонсоры условные). Набор зависит от страны, чтобы география демо не выдавалась за реальную."""
    code = {"США": "US", "Япония": "JP", "Китай": "CN"}[country]
    items = {
        "США": [("Trastuzumab deruxtecan", "Demo Sponsor A", ["PHASE3"], "RECRUITING"),
                ("Tucatinib", "Demo Sponsor B", ["PHASE2", "PHASE3"], "RECRUITING"),
                ("Sacituzumab govitecan", "Demo Sponsor C", ["PHASE3"], "ACTIVE_NOT_RECRUITING"),
                ("Pyrotinib", "Demo Sponsor D", ["PHASE3"], "RECRUITING")],
        "Япония": [("Trastuzumab deruxtecan", "Demo Sponsor E", ["PHASE2"], "RECRUITING"), ("Tucatinib", "Demo Sponsor F", ["PHASE2"], "RECRUITING")],
        "Китай": [("Pyrotinib", "Demo Sponsor G", ["PHASE3"], "RECRUITING"), ("Trastuzumab deruxtecan", "Demo Sponsor H", ["PHASE2"], "RECRUITING")],
    }[country]
    return _demo(country, code + "-BR", items, start, end)


# ───────────────────────── 4. Дедупликация ─────────────────────────
# Синонимы (код/название на любом языке -> каноническое имя). Список ДЕМО-уровня: пары «LNC-1001 = Lu-PSMA-617» взята из ТЗ
# заказчика и мной не подтверждена. В продакшене — справочники ВОЗ INN / ChEMBL / UNII / RxNorm.
SYNONYMS = {"lnc1001": "lu177psma617", "pluvicto": "lu177psma617", "lutetiumlu177vipivotidetetraxetan": "lu177psma617",
            "lu177vipivotidetetraxetan": "lu177psma617", "rezvilutamide": "shr3680",
            # РМЖ (HER2, ADC, TKI) — минимум для пилота
            "herceptin": "trastuzumab", "perjeta": "pertuzumab", "kadcyla": "trastuzumabemtansine",
            "enhertu": "trastuzumabderuxtecan", "tukysa": "tucatinib", "nerlynx": "neratinib",
            "tykerb": "lapatinib", "ibrance": "palbociclib", "kisqali": "ribociclib", "verzenio": "abemaciclib",
            "trodelvy": "sacituzumabgovitecan"}
# Японские (катакана) и китайские названия -> каноническое имя. Ищутся как подстрока в исходной строке.
CJK_SYNONYMS = {
    "ビピボチド": "lu177psma617", "オラパリブ": "olaparib", "ニラパリブ": "niraparib", "タラゾパリブ": "talazoparib", "ルカパリブ": "rucaparib",
    "奥拉帕利": "olaparib", "尼拉帕利": "niraparib", "氟唑帕利": "fuzuloparib", "帕米帕利": "pamiparib",
    "他拉唑帕利": "talazoparib", "卢卡帕利": "rucaparib", "瑞维鲁胺": "shr3680",
    # РМЖ
    "トラスツズマブ": "trastuzumab", "ペルツズマブ": "pertuzumab", "カペシタビン": "capecitabine",
    "曲妥珠单抗": "trastuzumab", "帕妥珠单抗": "pertuzumab", "卡培他滨": "capecitabine",
    "吡咯替尼": "pyrotinib",
}
# Стандартная терапия и плацебо — не «новые молекулы»; по умолчанию исключаются.
STANDARD = ["placebo", "standardofcare", "androgendeprivation", "adt", "docetaxel", "cabazitaxel", "abiraterone",
            "enzalutamide", "apalutamide", "darolutamide", "bicalutamide", "prednis", "leuprol", "goserelin",
            "degarelix", "relugolix", "radiotherapy",
            # РМЖ. ОТКЛОНЕНИЕ ОТ ТЗ: «trastuzumab» и «pertuzumab» НЕ добавлены — сопоставление идёт подстрокой по ключу молекулы, и они бы
            # исключили как «стандартную терапию» новые ADC: trastuzumabderuxtecan (Enhertu), trastuzumabemtansine (Kadcyla).
            "doxorubicin", "epirubicin", "cyclophosphamide", "paclitaxel", "capecitabine",
            "tamoxifen", "letrozole", "anastrozole", "exemestane",
            # старые цитостатики (в т.ч. cyclophosphamide и doxorubicin выше): не должны попадать в топ как «новые молекулы»
            "fludarabine", "cisplatin", "carboplatin", "etoposide"]
# Одобрения при РПЖ. ВРУЧНУЮ ведомый справочник (Drugs@FDA, PMDA) — сверять перед использованием; PMDA для олапариба не проверен.
APPROVED = {
    "olaparib": {"FDA": "2020, мКРРПЖ HRRm", "PMDA": "2020, BRCAm КРРПЖ (проверить)"},
    "rucaparib": {"FDA": "2020, мКРРПЖ BRCAm"},
    "niraparib": {"FDA": "2023, Akeega (нирапариб+абиратерон), BRCAm мКРРПЖ"},
    "talazoparib": {"FDA": "2023, +энзалутамид, HRRm мКРРПЖ"},
    "lu177psma617": {"FDA": "2022, Pluvicto, мКРРПЖ после ARPI и таксанов"},
}


def normalize_name(name):
    """Нормализация: CJK-синонимы, нижний регистр, без доз и форм выпуска, единая запись Lu-177, без пробелов и дефисов."""
    s = str(name).lower()
    for k, v in CJK_SYNONYMS.items():
        if k in s:
            return v
    s = s.replace("镥", "lu").replace("ルテチウム", "lu")
    s = re.sub(r"\b\d+(\.\d+)?\s*(mg|mci|gbq|mbq|ug|µg|ml)\b", "", s)
    s = re.sub(r"\b(injection|tablets?|capsules?|oral|infusion|hydrochloride|hcl)\b|注射液|注射剂|片|胶囊", "", s)
    s = re.sub(r"(lutetium|lu)[\s\-]*177|177[\s\-]*(lutetium|lu)", "lu177", s)   # 177Lu / Lu-177 -> lu177
    s = re.sub(r"[^a-z0-9]", "", s).replace("lu177lu", "lu177")                  # [177Lu]Lu-PSMA -> lu177psma
    return SYNONYMS.get(s, s)


def deduplicate_molecules(df):
    """Склейка одной молекулы из разных источников + агрегация клинических полей и флага негативного статуса."""
    d = df.copy()
    d["Mol_Key"] = d["Drug_Name"].map(normalize_name)
    d = d[d["Mol_Key"] != ""].drop_duplicates(["Country", "Trial_ID", "Mol_Key"])
    d["Phase_Num"] = d["Phase_Num"].astype(int)
    d["Enrollment"] = pd.to_numeric(d["Enrollment"], errors="coerce").fillna(0)
    rows = []
    for key, g in d.groupby("Mol_Key", sort=False):
        best = g.loc[g["Phase_Num"].idxmax()]
        names = sorted(dict.fromkeys(g["Drug_Name"]), key=lambda n: not re.search(r"[A-Za-z]", n))
        # Клинические поля берём из исследования с максимальной выборкой, чтобы размер и дизайн относились к одному КИ
        lead = g.loc[g["Enrollment"].idxmax()]

        def pick(col):
            v = lead[col]
            if pd.notna(v) and str(v).strip():
                return str(v)
            return next((str(x) for x in g[col] if pd.notna(x) and str(x).strip()), "")

        # Статусы — по УНИКАЛЬНЫМ исследованиям (один NCT может прийти из США, Японии и Китая одновременно)
        kinds = [status_kind(x) for x in g.drop_duplicates("Trial_ID")["Status"]]
        n_neg = kinds.count("neg")
        rows.append({
            "Mol_Key": key, "Molecule": names[0], "Aliases": names,
            "Countries": list(dict.fromkeys(g["Country"])),
            "Max_Phase": int(best["Phase_Num"]), "Phase_Label": best["Phase_Label"], "Status": best["Status"],
            "Sponsors": [x for x in dict.fromkeys(g["Sponsor"]) if x],
            "Trial_IDs": list(g["Trial_ID"]), "URLs": list(g["URL"]),
            "Trials_Count": g["Trial_ID"].nunique(), "Last_Start": g["Start_Date"].max(),
            "Has_Demo": bool(g["is_demo"].any()), "All_Demo": bool(g["is_demo"].all()),   # All_Demo: реальных записей нет вообще
            "Enrollment_Max": int(g["Enrollment"].max()),
            "Primary_Outcome": pick("PrimaryOutcome"),
            "Allocation": pick("Allocation"),
            "InterventionModel": pick("InterventionModel"),
            "Has_Negative_Status": n_neg > 0, "All_Negative": n_neg == len(kinds), "Neg_Trials": n_neg,
            "Has_Active": "active" in kinds,
        })
    return pd.DataFrame(rows)


# ───────────────────────── 5. Рейтинг ─────────────────────────
# Пик привлекательности на Фазе II (Proof of Concept для лицензирования); Фаза III — дорого и поздно входить
PHASE_PTS = {2: 3, 3: 2, 1: 1}
GEO_PTS = {"США": 2, "Япония": 1, "Китай": 1}
PRIORITY_CLASSES = {"PARP-ингибитор", "Радиофармацевтика", "Клеточная терапия"}
APPROVED_PENALTY = 1  # одобрение за рубежом снижает новизну, но оставляет шанс на лицензию в РФ

# Статусы ищутся подстрокой (CT.gov — enum, jRCT — слова, ChiCTR — китайские слова: 终止=прекращено, 暂停=приостановлено)
NEGATIVE_STATUSES = {"TERMINATED", "WITHDRAWN", "SUSPENDED", "NO_LONGER_AVAILABLE", "终止", "暂停", "撤"}
ACTIVE_STATUSES = {"RECRUITING", "ENROLLING_BY_INVITATION", "ACTIVE_NOT_RECRUITING", "COMPLETED", "正在进行", "已完成"}

# Барьеры входа по модальности (штраф к рейтингу)
MODALITY_ENTRY_PENALTY = {
    "Радиофармацевтика": 2,                     # изотоп, радиофармпроизводство, PET/SPECT; T½ Lu-177 ≈ 6,6 сут.
    "Клеточная терапия": 2,                     # GMP-лаборатория, аферез, криоконсервация
    "ADC (антитело-лекарственный конъюгат)": 1,
    "Моноклональные антитела": 1,
    "PARP-ингибитор": 0,
    "Малые молекулы (прочее)": 0,
}
# Локальное производство в РФ (−1): Lu-177-PSMA в РФ изготавливается по механизму «ядерной аптеки» (ГК «Фарматом»), изотоп Lu-177
# производят НИИАР и ИРМ (Росатом). Источники: Фармвестник 11.06.2026, 29.06.2026, 16.09.2026; перечень ЕЭК по ядерной медицине.
# Какой именно лиганд (PSMA-617 или I&T) в первом препарате — в источниках не уточнено: проверить.
LOCAL_PRODUCTION_RF = {"lu177psma617"}
LOCAL_PRODUCTION_PENALTY = 1
# Оригинаторы — СПРАВОЧНИК, не патентный анализ (кто вероятный правообладатель; сверять с Orange Book, EPO, Роспатентом).
OWNERS = {
    "lu177psma617": "Novartis (Pluvicto)", "olaparib": "AstraZeneca / Merck", "niraparib": "GSK (Zejula) / Janssen (Akeega)",
    "rucaparib": "pharma& (Rubraca)", "talazoparib": "Pfizer (Talzenna)", "shr3680": "Jiangsu Hengrui",
}
ZH_VNLP_COST_THRESHOLD = 500_000   # ₽ за курс — условный порог «фармакоэкономического преимущества» (эвристика)
DEFAULT_COURSE_COST = 40_000 * 6   # базовая цена курса (слайдеры по умолчанию: 40 000 ₽ × 6 мес. × 1 упак.)


def status_kind(status):
    """'neg' — исследование остановлено/отозвано; 'active' — идёт или завершено; 'other' — не начато/неизвестно."""
    st_ = str(status or "").upper().replace(" ", "_")
    if any(n in st_ for n in NEGATIVE_STATUSES):
        return "neg"
    if "NOT_YET" not in st_ and any(a in st_ for a in ACTIVE_STATUSES):
        return "active"
    return "other"


def zhvnlp_potential(m, disease_key=DEFAULT_DISEASE, course_cost=None):
    """
    ЭВРИСТИКА потенциала включения в ЖНВЛП (0–3), не прогноз решения комиссии:
    +1 нет аналога по показанию в ЖНВЛП | +1 клиническое преимущество (фаза II+ и заданы конечные точки) | +1 курс дешевле порога.
    """
    cfg, key = DISEASE_CONFIG[disease_key], m.get("Mol_Key") or normalize_name(m.get("Molecule", ""))
    pts, why = 0, []
    if not any(a in key for a in cfg.get("zh_vnlp_analogs", [])):
        pts += 1
        why.append("нет аналога в ЖНВЛП")
    if m.get("Max_Phase", 1) >= 2 and m.get("Primary_Outcome"):
        pts += 1
        why.append("фаза II+ и есть конечные точки")
    cost = DEFAULT_COURSE_COST if course_cost is None else course_cost
    if 0 < cost < ZH_VNLP_COST_THRESHOLD:
        pts += 1
        why.append(f"курс {fmt(cost)} ₽ < {fmt(ZH_VNLP_COST_THRESHOLD)} ₽")
    return pts, "; ".join(why) if why else "предпосылок нет"


def detect_class(key, aliases):
    """Модальность. Биотех распознаётся по СЫРЫМ названиям: в нормализованном ключе нет границ слов (mab, vedotin, CAR-T…)."""
    text = key + "".join(normalize_name(a) for a in aliases)
    raw = " ".join(map(str, aliases)).lower()
    if "parib" in text or "parp" in text:
        return "PARP-ингибитор"
    if any(w in text for w in ("psma", "lu177", "actinium", "ac225", "ra223", "radium", "i131", "y90", "lutetium")):
        return "Радиофармацевтика"      # внимание: определяется по изотопу, нерелевантные мишени (напр. DOTATATE) тоже попадут сюда
    if re.search(r"vedotin|deruxtecan|\badc\b", raw):
        return "ADC (антитело-лекарственный конъюгат)"
    if re.search(r"\bcar[-_ ]?t\b|\btcr\b|\btil\b|\bcells?\b", raw):
        return "Клеточная терапия"
    if re.search(r"mab\b", raw):
        return "Моноклональные антитела"
    return "Малые молекулы (прочее)"


def calculate_investment_rating(m, disease_key=DEFAULT_DISEASE):
    """Венчурный скоринг (1..10): фаза + статус КИ + география + модальность − одобрение − барьер входа − локальное производство.
    ЖНВЛП-потенциал (zhvnlp_potential) в рейтинг НЕ входит: это информационный индикатор в интерфейсе и Excel."""
    ph = PHASE_PTS.get(m.get("Max_Phase", 1), 0)
    kind = status_kind(m.get("Status"))
    has_neg = bool(m.get("Has_Negative_Status")) or kind == "neg"
    all_neg = has_neg and bool(m.get("All_Negative", True))      # без агрегата (одна запись) остановлено всё, что остановлено
    has_active = bool(m.get("Has_Active", kind == "active"))
    # Остановлены ВСЕ исследования молекулы: −4. Остановлена лишь часть (остальные идут, завершены или не начаты): −1 вместо бонуса +1.
    st_pts = -4 if all_neg else -1 if has_neg else (1 if has_active else 0)
    countries = m.get("Countries", []) or []
    geo = sum(GEO_PTS.get(c, 0) for c in countries) + (1 if len(countries) >= 2 else 0)  # +1 за мультирегиональную валидацию
    fin = 2 if m.get("Class") in PRIORITY_CLASSES else 1
    pen = APPROVED_PENALTY if m.get("Approved") else 0
    entry = MODALITY_ENTRY_PENALTY.get(m.get("Class"), 0)
    local = LOCAL_PRODUCTION_PENALTY if m.get("Mol_Key") in LOCAL_PRODUCTION_RF else 0
    score = max(1, min(10, ph + st_pts + geo + fin - pen - entry - local))
    neg_note = f", остановлено {m.get('Neg_Trials')} из {m.get('Trials_Count')}" if has_neg and "Neg_Trials" in m else ""
    detail = (f"фаза {m.get('Phase_Label', '?')} (+{ph}), статус КИ ({st_pts:+d}{neg_note}), география (+{geo}), класс {m.get('Class', '?')} (+{fin}), "
              f"одобрение (−{pen}), барьер входа (−{entry}), локальное производство РФ (−{local})")
    return score, detail


def rank_molecules(mols, disease_key=DEFAULT_DISEASE):
    if mols.empty:
        return mols
    m = mols.copy()
    m["Class"] = [detect_class(k, a) for k, a in zip(m["Mol_Key"], m["Aliases"])]
    m["Approved"] = m["Mol_Key"].map(lambda k: k in APPROVED)
    m["Approval_Note"] = m["Mol_Key"].map(lambda k: "; ".join(f"{a}: {v}" for a, v in APPROVED.get(k, {}).items()))
    m["Owner"] = m["Mol_Key"].map(lambda k: OWNERS.get(k, ""))
    recs = m.to_dict("records")
    res = [calculate_investment_rating(r, disease_key) for r in recs]
    m["Rating"], m["Rating_Detail"] = [r[0] for r in res], [r[1] for r in res]
    zh = [zhvnlp_potential(r, disease_key) for r in recs]
    m["ZhVnlp_Pts"], m["ZhVnlp_Why"] = [z[0] for z in zh], [z[1] for z in zh]
    m["GRLS"] = "не проверено"           # ручные поля (ГРЛС / патенты) — заполняются в интерфейсе
    m["Patent_Status"] = "не проверено"
    return m.sort_values(["Rating", "Trials_Count", "Molecule"], ascending=[False, False, True]).reset_index(drop=True)


INSUFFICIENT_RATING_CUTOFF = 5   # рейтинг от этого значения и выше — «Недостаточно данных» не применяется


def recommend(m):
    """Действие, основание, риск, условие пересмотра: учитывает остановленные КИ, модальность, локальное производство и одобрение."""
    r, cls, has_neg = m["Rating"], m.get("Class", ""), bool(m.get("Has_Negative_Status"))
    all_neg = has_neg and bool(m.get("All_Negative", True))
    some_neg = has_neg and not all_neg
    local = m.get("Mol_Key") in LOCAL_PRODUCTION_RF
    orig = f"оригинатор: {m['Owner']}" if m.get("Owner") else "оригинатор и патенты: проверить"
    # «Недостаточно данных»: ТОЛЬКО если ВСЕ данные демо (All_Demo) и рейтинг низкий (< INSUFFICIENT_RATING_CUTOFF). Не срабатывает при рейтинге >= 5
    # и при наличии реальных данных хотя бы из одной страны: демо-строки соседних стран не должны обесценивать реальные данные США.
    # Has_Demo («есть хоть одна демо-запись») по-прежнему отвечает за плашки, колонку «Демо» и предупреждения в DOCX/PDF.
    all_demo = bool(m.get("All_Demo", m.get("Has_Demo", False)))   # запись без All_Demo (старый срез/ручной словарь) трактуется по Has_Demo
    insufficient = all_demo and m["Rating"] < INSUFFICIENT_RATING_CUTOFF
    why_insufficient = ["все данные демо"] + (["не более одного исследования"] if m.get("Trials_Count", 0) <= 1 else []) \
        + (["остановки без активных исследований"] if m.get("Neg_Trials", 0) > 0 and not m.get("Has_Active") else [])
    if insufficient and not all_neg:
        act = "Недостаточно данных: наблюдать, пересмотреть после загрузки реальных источников"
    elif all_neg:
        act = "Снизить приоритет (все исследования остановлены/отозваны)"
    elif cls == "Радиофармацевтика":
        act = (f"Партнёрство с действующими производителями (ядерные аптеки, изотоп Росатома; {orig})" if local else
               f"Лицензирование (нужна инфраструктура ядерной медицины; {orig})")
    elif cls == "Клеточная терапия":
        act = f"Лицензирование / партнёрство (GMP-лаборатория, аферез; {orig})" if r >= 5 else "Наблюдать"
    elif m["Approved"]:
        act = f"Лицензирование / Производство (одобрена: {m['Approval_Note']}; {orig})" if r >= 5 else "Снизить приоритет (одобрена, низкий рейтинг)"
    else:
        act = ("Разработка: изучить собственную разработку или партнёрство" if r >= 8 else
               "Наблюдать: следить за результатами и регистрацией" if r >= 5 else "Снизить приоритет")
    reason = f"макс. фаза {m['Phase_Label']}, страны: {', '.join(m['Countries'])}, класс: {cls}"
    if insufficient and not all_neg:
        reason += "; недостаточно данных: " + ", ".join(why_insufficient)
    risk = ("права и патенты не проверены; результаты исследований не оценивались; "
            + ("все исследования остановлены — высокий риск; " if all_neg else "")
            + (f"остановлена часть исследований ({m.get('Neg_Trials', '?')} из {m.get('Trials_Count', '?')}) — выяснить причины; " if some_neg else "")
            + ("в РФ уже есть локальное производство — конкуренция; " if local else "")
            + ("оригинатор владеет патентами — нужна лицензия; " if m["Approved"] else "")
            + ("в досье есть ДЕМО-данные." if m["Has_Demo"] else "данные только из реестров."))
    return act, reason, risk, "новые данные II/III фазы, регистрация или отказ, истечение патента, изменение цены или доли назначений"


# ───────────────────────── 6. Финансовая модель РФ ─────────────────────────
def cohort_spec(m, disease_key=DEFAULT_DISEASE):
    """Фактор «целевой когорты»: HRR (PARP) и 2-я линия (радиофарма) — только для РПЖ, где есть источники; иначе экспертная доля.
    Возвращает (подпись слайдера, по умолчанию %, мин, макс, строка источника)."""
    cfg = DISEASE_CONFIG[disease_key]
    if disease_key == DEFAULT_DISEASE and m["Class"] == "PARP-ингибитор":
        return "Доля HRR-мутаций среди мКРРПЖ, %", round(cfg["biomarker_share"] * 100, 2), 5.0, 40.0, COHORT_SRC["PARP-ингибитор"]
    if disease_key == DEFAULT_DISEASE and m["Class"] == "Радиофармацевтика":
        return "Доля пациентов после 2-й линии, %", round(cfg["post_2l_share"] * 100, 2), 5.0, 80.0, COHORT_SRC["Радиофармацевтика"]
    return "Доля целевой когорты (экспертная), %", round(cfg["other_share"] * 100, 2), 5.0, 50.0, COHORT_SRC["Прочее"]


def revenue_model(p, price_mult=1.0, share_mult=1.0, shift=0):
    """
    Популяция (p["pop"]; по умолчанию RF_POPULATION) -> × доля мКРРПЖ -> × доля HRR (PARP) / после 2-й линии (радиофарма)
    -> × доступ (SAM) -> × доля назначений × фактор вывода (SOM) -> × курс (мес.) × упаковок/мес -> × цена.
    Фактор вывода растёт линейно за RAMP_YEARS лет от года выхода. Те же формулы — в Excel (лист «Модель РФ»).
    """
    pop = p.get("pop") or RF_POPULATION
    launch = p["launch"] + shift
    uptake = 0.0 if p["eval_year"] < launch else min(1.0, (p["eval_year"] - launch + 1) / RAMP_YEARS)
    mcrpc = pop * p["mcrpc"]
    cohort = mcrpc * p["target"]
    sam = cohort * p["access"]
    som = sam * min(MAX_SHARE, p["share"] * share_mult) * uptake
    packs = som * p["months"] * p["packs"]
    return {"TAM": pop, "Mcrpc": mcrpc, "Cohort": cohort, "SAM": sam, "SOM": som, "Packs": packs,
            "Revenue": packs * p["price"] * price_mult, "Launch": launch}


def flat(df):
    out = df.copy()
    for c in out.columns:
        out[c] = out[c].map(lambda v: "; ".join(map(str, v)) if isinstance(v, list) else v)
    return out


ASSUMPTIONS = [
    ("Формула воронки", "популяция × мКРРПЖ × (HRR | после 2-й линии) × доступ × назначения", "Те же формулы — на листе «Модель РФ»"),
    ("Популяция РПЖ в РФ", "344 000", "Больные РПЖ на учёте, данные за 2024 г. Вторичный источник gxpnews.net (авг. 2025); первоисточник — МНИОИ им. Герцена, "
                                      "«Состояние онкологической помощи населению России в 2024 г.» — сверить. Новых случаев IV стадии ≈12 000"),
    ("Доля мКРРПЖ среди больных РПЖ", "5% (1–40%)", "Экспертное допущение: 344 тыс. × 5% ≈ 17,2 тыс. пациентов мКРРПЖ — того же порядка, что ≈12 тыс. новых случаев IV стадии в год "
                                                  "(разные величины: IV стадия при выявлении ≠ пул мКРРПЖ). Уточнить по онкорегистру"),
    ("Доля HRR-мутаций среди мКРРПЖ (PARP)", "19,28%", "ADAM, Онкоурология 2024, т.20 №2, DOI 10.17650/1726-9776-2024-20-2-87-100. В аннотации «59 (19,28%) из 329»; "
                                                    "59/329 = 17,9% — арифметическое расхождение, уточнить по полному тексту (промежуточный анализ: 59/300 = 19,7%)"),
    ("Доля после 2-й линии (радиофармацевтика)", "40%", "Экспертное допущение; открытой статистики по РФ мало"),
    ("Доля целевой когорты (прочие молекулы)", "30%", "Экспертное допущение"),
    ("Доступ 60%, назначения 20%, курс 6 мес., цена 40 000 ₽", "—", "Учебный пример кейса (слайд 8), все значения условные"),
    ("Сценарии", "низкий/базовый/высокий", "Мульт. цены 0.8/1/1.15; мульт. доли 0.6/1/1.4; сдвиг года выхода +1/0/−1"),
    ("Формула рейтинга v3.2", "фаза + статус КИ + география + класс − одобрение − барьер − локальное производство",
     "Фаза II +3, III +2, I +1; статус КИ: остановлены ВСЕ −4, остановлена часть −1, иначе есть активное/завершённое +1; США +2, Япония +1, Китай +1, +1 за ≥2 страны; "
     "приоритетный класс +2, прочий +1; итог обрезается до 1–10. ЖНВЛП в рейтинг не входит"),
    ("Штраф за одобрение FDA/PMDA", f"−{APPROVED_PENALTY}", "Справочник APPROVED ведётся вручную, сверять с Drugs@FDA и PMDA"),
    ("Барьеры входа по модальности", ", ".join(f"{k}: −{v}" for k, v in MODALITY_ENTRY_PENALTY.items() if v), "Радиофарма: изотоп, радиофармпроизводство, PET/SPECT; клеточная терапия: GMP, аферез, криоконсервация"),
    ("Локальное производство в РФ", f"−{LOCAL_PRODUCTION_PENALTY} (Lu-177-PSMA)", "Изготовление по механизму «ядерной аптеки» (ГК «Фарматом»), изотоп Lu-177 — НИИАР/ИРМ (Росатом); Фармвестник 11.06, 29.06, "
                                                                                 "16.09.2026. Лиганд первого препарата в источнике не уточнён (PSMA-617 или I&T) — проверить"),
    ("Оригинаторы (OWNERS)", "справочник", "Кто вероятный правообладатель; это НЕ патентный анализ — сверять с FDA Orange Book, EPO, Роспатентом"),
    ("ЖНВЛП-потенциал", "0..+3 (эвристика)", "Нет аналога в ЖНВЛП +1; фаза II+ и заданы конечные точки +1; курс дешевле 500 000 ₽ +1. Информационный индикатор: в рейтинг не входит, не прогноз решения комиссии"),
    ("Китай и Япония из CT.gov", "резерв", "Исследования CT.gov с центрами в стране: глобальные трёхсторонние КИ попадают во все страны, что завышает географию"),
]
MODEL_HEAD = ["Молекула", "Сценарий", "Популяция РПЖ (TAM)", "Доля мКРРПЖ", "Доля целевой когорты (HRR / после 2-й линии / эксперт.)", "Доступ к терапии",
              "Доля назначений (база)", "Мульт. доли", "Мульт. цены", "Цена упаковки, ₽", "Курс, мес.", "Упаковок в мес.",
              "Год выхода (база)", "Сдвиг года", "Год оценки", "Лет до пика", "Фактор вывода", "Когорта", "SAM", "SOM",
              "Упаковок за год", "Выручка, ₽", "Демо-данные", "Тип когорты"]


def build_excel(models, ranked, raw, qa=None, qa_extras=None):
    """Excel: ТОП-3 | Модель РФ (ЖИВЫЕ ФОРМУЛЫ, 3 сценария на кандидата) | Все молекулы | Исследования (с is_demo) | Допущения."""
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter as L
    top = pd.DataFrame([{"Место": i, "Молекула": m["Molecule"], "Класс": m["Class"], "Рейтинг (1-10)": m["Rating"],
                         "Расшифровка рейтинга": m["Rating_Detail"], "Макс. фаза": m["Phase_Label"],
                         "Страны": "; ".join(m["Countries"]), "Компании": "; ".join(m["Sponsors"]),
                         "Размер выборки (макс.)": m.get("Enrollment_Max", 0),
                         "Дизайн": f"{m.get('Allocation') or '—'} / {m.get('InterventionModel') or '—'}",
                         "Конечные точки": m.get("Primary_Outcome", ""),
                         "ГРЛС (РФ)": m.get("GRLS", "не проверено"),
                         "Патентный статус": m.get("Patent_Status", "не проверено"),
                         "Оригинатор (справочник)": m.get("Owner") or "не проверено",
                         "Локальное производство в РФ": "да" if m.get("Mol_Key") in LOCAL_PRODUCTION_RF else "нет",
                         "ЖНВЛП-потенциал (0-3, эвристика)": m.get("ZhVnlp_Pts", 0),
                         "ЖНВЛП: обоснование": m.get("ZhVnlp_Why", ""),
                         "Одобрена FDA/PMDA": "да" if m["Approved"] else "нет",
                         "Остановленные КИ": ("все" if m.get("All_Negative") and m.get("Has_Negative_Status") else
                                              "часть" if m.get("Has_Negative_Status") else "нет"),
                         "Остановлено / всего КИ": f"{m.get('Neg_Trials', 0)} / {m.get('Trials_Count', 0)}",
                         "Рекомендация": recommend(m)[0],
                         "Демо-данные": m["Has_Demo"]} for i, (m, _) in enumerate(models, 1)])
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        top.to_excel(w, sheet_name="ТОП-3", index=False)
        # ГРЛС/патенты заполняются вручную только для ТОП-3, поэтому в общем списке их нет
        flat(ranked.drop(columns=["Mol_Key", "GRLS", "Patent_Status"], errors="ignore")).to_excel(w, sheet_name="Все молекулы", index=False)
        raw.to_excel(w, sheet_name="Исследования", index=False)
        pd.DataFrame(ASSUMPTIONS, columns=["Параметр", "Значение", "Источник / комментарий"]).to_excel(w, sheet_name="Допущения", index=False)
        if qa is not None:   # аудит качества данных — на том же листе, под таблицей допущений
            ws_a, start = w.sheets["Допущения"], len(ASSUMPTIONS) + 3
            ws_a.cell(row=start, column=1, value="Аудит качества данных (QA)").font = Font(bold=True)
            qa.to_excel(w, sheet_name="Допущения", startrow=start, index=False)
            for j, (k_, v_) in enumerate((qa_extras or {}).items()):
                ws_a.cell(row=start + len(qa) + 3 + j, column=1, value=k_)
                ws_a.cell(row=start + len(qa) + 3 + j, column=2, value=v_)
        ws = w.book.create_sheet("Модель РФ", 1)
        ws.append(MODEL_HEAD)
        for c in ws[1]:
            c.font = Font(bold=True)
        for i, (m, p) in enumerate(models):
            for name, (pm, sm, sh) in SCENARIOS.items():
                r = ws.max_row + 1
                ws.append([m["Molecule"], name, p.get("pop") or RF_POPULATION, p["mcrpc"], p["target"], p["access"], p["share"], sm, pm, p["price"],
                           p["months"], p["packs"], p["launch"], sh, p["eval_year"], RAMP_YEARS,
                           f"=IF(O{r}<M{r}+N{r},0,MIN(1,(O{r}-(M{r}+N{r})+1)/P{r}))",
                           f"=C{r}*D{r}*E{r}", f"=R{r}*F{r}", f"=S{r}*MIN({MAX_SHARE},G{r}*H{r})*Q{r}",
                           f"=T{r}*K{r}*L{r}", f"=U{r}*J{r}*I{r}", "да" if m["Has_Demo"] else "нет", cohort_spec(m)[0]])
                for col in "DEFG":
                    ws[f"{col}{r}"].number_format = "0.00%"
                for col in "QRSTUV":
                    ws[f"{col}{r}"].number_format = "#,##0.00" if col == "Q" else "#,##0"
        # Сводка выручки на листе «ТОП-3» ссылается на формулы модели (3 сценария на молекулу: строки 2+3i, 3+3i, 4+3i)
        t, n0 = w.sheets["ТОП-3"], len(top.columns)
        for j, name in enumerate(SCENARIOS):
            t.cell(1, n0 + 1 + j, f"Выручка РФ ({name.lower()}), ₽").font = Font(bold=True)
            for i in range(len(models)):
                cell = t.cell(2 + i, n0 + 1 + j, f"='Модель РФ'!V{2 + 3 * i + j}")
                cell.number_format = "#,##0"
        for sh in w.book.worksheets:
            for k in range(1, sh.max_column + 1):
                sh.column_dimensions[L(k)].width = 22
    return buf.getvalue()


def build_dossier_docx(m, p, disease_key=DEFAULT_DISEASE):
    """
    DOCX-досье на 5 блоков (слайд 6 кейса) + «Чего мы не знаем» + источники (слайд 16).
    p — параметры модели ИЗ СЛАЙДЕРОВ карточки (а не значения по умолчанию), чтобы документ совпадал с тем, что видит эксперт.
    """
    from docx import Document
    from docx.shared import RGBColor

    doc, cfg = Document(), DISEASE_CONFIG[disease_key]
    stage = cfg.get("stage_label", "Доля целевой стадии")
    doc.add_heading(f"Досье кандидата: {m['Molecule']}", 0)
    if m.get("Has_Demo"):
        run = doc.add_paragraph().add_run("⚠️ ВНИМАНИЕ: в досье есть ДЕМО-ДАННЫЕ. Не для принятия решений.")
        run.bold = True
        run.font.color.rgb = RGBColor(0xC0, 0x00, 0x00)
    doc.add_paragraph(f"Класс: {m['Class']} · Рейтинг: {m['Rating']}/10 · Фаза: {m['Phase_Label']}")
    doc.add_paragraph(f"Дата подготовки: {date.today():%d.%m.%Y}")
    doc.add_paragraph(f"Заболевание: {cfg['name']} (МКБ-10: {cfg['icd10']})")

    doc.add_heading("1. Когорта пациентов", level=1)
    lbl, dflt, lo, hi, src = cohort_spec(m, disease_key)
    doc.add_paragraph(f"Целевая когорта: {lbl.replace(', %', '')} = {p['target'] * 100:.2f}% (по умолчанию {dflt}%)")
    doc.add_paragraph(f"Источник: {src}")
    doc.add_paragraph(f"Популяция РФ: {fmt(p.get('pop') or 0)} (источник: {cfg['population_src'] or 'не указан'})")
    doc.add_paragraph(f"{stage}: {p['mcrpc'] * 100:.1f}% — экспертное допущение (диапазон слайдера 1–40%)")

    doc.add_heading("2. Препарат и схема", level=1)
    doc.add_paragraph(f"Оригинатор (справочник, не патентный анализ): {m.get('Owner') or 'требует проверки'}")
    doc.add_paragraph(f"Страны разработки: {', '.join(m['Countries'])}")
    doc.add_paragraph(f"Компании в реестрах: {', '.join(m['Sponsors']) or '—'}")
    doc.add_paragraph(f"Названия в реестрах: {', '.join(m['Aliases'])}")

    doc.add_heading("3. Клинические доказательства", level=1)
    doc.add_paragraph(f"Максимальная фаза: {m['Phase_Label']}")
    doc.add_paragraph(f"Количество исследований: {m['Trials_Count']}")
    if m.get("Enrollment_Max"):
        doc.add_paragraph(f"Размер выборки (макс.): {m['Enrollment_Max']}")
    if m.get("Allocation") or m.get("InterventionModel"):
        doc.add_paragraph(f"Дизайн: {m.get('Allocation') or '—'} / {m.get('InterventionModel') or '—'}")
    if m.get("Primary_Outcome"):
        doc.add_paragraph(f"Конечные точки: {m['Primary_Outcome']}")
    doc.add_paragraph("Клиническая эффективность (OS/PFS): не извлекается из реестров — требуется чтение публикаций.")

    doc.add_heading("4. Годовая потребность в РФ", level=1)
    f = revenue_model(p)
    doc.add_paragraph(f"Воронка: {fmt(f['TAM'])} (популяция) → {fmt(f['Mcrpc'])} ({cfg.get('stage_short', 'целевая стадия')}) → "
                      f"{fmt(f['Cohort'])} (целевая когорта) → {fmt(f['SAM'])} (SAM) → {fmt(f['SOM'])} (SOM)")
    doc.add_paragraph(f"Упаковок за год: {fmt(f['Packs'])}")
    doc.add_paragraph(f"Выручка (базовый сценарий, оценка на {p['eval_year']} г.): {fmt(f['Revenue'])} ₽")
    doc.add_paragraph("Сценарии:")
    for name, (pm, sm, sh) in SCENARIOS.items():
        fs = revenue_model(p, pm, sm, sh)
        doc.add_paragraph(f"{name}: цена ×{pm}, доля назначений ×{sm}, сдвиг года выхода {sh:+d} → {fmt(fs['Revenue'])} ₽", style="List Bullet")
    doc.add_paragraph(f"Параметры модели (как в карточке): доступ {p['access'] * 100:.0f}%, назначения {p['share'] * 100:.0f}%, курс {p['months']} мес., "
                      f"{p['packs']} упак./мес., цена {fmt(p['price'])} ₽, выход {p['launch']} г. Базовые значения — учебный пример кейса (слайд 8), все условные.")

    doc.add_heading("5. Продуктовая гипотеза", level=1)
    act, reason, risk, revisit = recommend(m)
    for label, text in (("Рекомендация", act), ("Основание", reason), ("Риск", risk), ("Условие пересмотра", revisit)):
        doc.add_paragraph(f"{label}: {text}")
    doc.add_paragraph(f"Патентный статус (ручная проверка): {m.get('Patent_Status', 'не проверено')}")
    doc.add_paragraph(f"ГРЛС (ручная проверка): {m.get('GRLS', 'не проверено')}")

    doc.add_heading("Чего мы не знаем (пробелы данных)", level=1)
    gaps = ["Патентная чистота в РФ: требует ручной проверки (Роспатент, Espacenet).",
            "Клиническая эффективность (OS/PFS): не извлекается из реестров — требуется чтение публикаций.",
            f"{stage}: {p['mcrpc'] * 100:.0f}% — экспертное допущение."]
    if m.get("Has_Demo"):
        gaps.insert(0, "В досье есть ДЕМО-ДАННЫЕ: не отражают реальные исследования.")
    if not m.get("Enrollment_Max"):
        gaps.append("Размер выборки: не указан в источнике.")
    if not m.get("Primary_Outcome"):
        gaps.append("Конечные точки: не указаны в источнике.")
    for g in gaps:
        doc.add_paragraph(g, style="List Bullet")

    doc.add_heading("Источники", level=1)
    for t, u in zip(m["Trial_IDs"][:20], m["URLs"][:20]):
        doc.add_paragraph(f"{t}: {u}" if u else f"{t} (демо)", style="List Bullet")
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _find_cyrillic_font():
    """(обычный, жирный) TTF с кириллицей либо None. Стандартные шрифты reportlab (Helvetica) кириллицу не поддерживают."""
    here = os.path.dirname(os.path.abspath(__file__))
    for reg, bold in [
        (os.path.join(here, "fonts", "DejaVuSans.ttf"), os.path.join(here, "fonts", "DejaVuSans-Bold.ttf")),
        ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
        ("/Library/Fonts/Arial.ttf", "/Library/Fonts/Arial Bold.ttf"),
        ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    ]:
        if os.path.exists(reg):
            return reg, (bold if os.path.exists(bold) else reg)
    return None


def build_executive_summary(models, ranked, disease_key, period):
    """
    PDF на 1 страницу A4 (при переполнении — вторая): ТОП-3, воронка РФ, ограничения. Возвращает bytes либо None, если в системе нет
    шрифта с кириллицей (лучше не отдавать файл, чем отдать нечитаемый). Параметры воронки — из слайдеров первой карточки.
    """
    fonts = _find_cyrillic_font()
    if fonts is None:
        return None
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.lib.utils import simpleSplit
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas

    pdfmetrics.registerFont(TTFont("RadarSans", fonts[0]))
    pdfmetrics.registerFont(TTFont("RadarSans-Bold", fonts[1]))
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    W, H = A4
    y = H - 22 * mm

    def line(text, font="RadarSans", size=9, x=20, color=colors.black, after=1.5):
        nonlocal y
        for part in simpleSplit(text, font, size, W - (x + 18) * mm):
            if y < 20 * mm:
                c.showPage()
                y = H - 22 * mm
            c.setFont(font, size)
            c.setFillColor(color)
            c.drawString(x * mm, y, part)
            y -= size * 1.35
        y -= after

    line("Изварино Фарма: Радар молекул", "RadarSans-Bold", 16, after=3)
    line(f"{DISEASE_CONFIG[disease_key]['name']} · период: {period[0]} – {period[1]} · {date.today():%d.%m.%Y}", size=10, after=6)
    if any(m.get("Has_Demo") for m, _ in models):
        line("ВНИМАНИЕ: в данных есть ДЕМО-записи — результаты по ним не отражают реальные исследования.", "RadarSans-Bold", 10,
             color=colors.HexColor("#C00000"), after=6)
    line("ТОП-3 кандидата", "RadarSans-Bold", 12, after=2)
    for i, (m, p) in enumerate(models, 1):
        line(f"#{i} {m['Molecule']} ({m['Class']}, фаза {m['Phase_Label']}) — рейтинг {m['Rating']}/10", size=9.5, after=0)
        line("→ " + recommend(m)[0], size=8.5, x=25, after=3)
    if models:
        m0, p0 = models[0]
        f = revenue_model(p0)
        line(f"Воронка РФ (базовый сценарий) — {m0['Molecule']}", "RadarSans-Bold", 12, after=2)
        line(f"{fmt(f['TAM'])} → {fmt(f['Mcrpc'])} → {fmt(f['Cohort'])} → {fmt(f['SAM'])} → {fmt(f['SOM'])} пациентов", after=0)
        line(f"Упаковок в год: {fmt(f['Packs'])} · выручка: {fmt(f['Revenue'])} ₽ (условные допущения, оценка на {p0['eval_year']} г.)", after=6)
    line("Ограничения и следующий шаг", "RadarSans-Bold", 12, after=2)
    for t in ["Патентный анализ и ГРЛС — ручная сверка (автоматический поиск по МНН даёт ложные срабатывания).",
              "Клинические результаты (OS/PFS) не извлекаются из реестров — требуется чтение публикаций.",
              "Китай сейчас: ручной экспорт ChiCTR или CT.gov (центры в Китае); автоматический парсер ChiCTR — в планах.",
              "Эпидемиологические доли (мКРРПЖ, после 2-й линии) — экспертные допущения, их нужно заменить данными онкорегистра."]:
        line("• " + t, size=9, after=0)
    line("Документ сформирован автоматически. Не для принятия решений без ручной верификации.", "RadarSans", 7.5, after=0)
    c.save()
    return buf.getvalue()


def fmt(x, d=0):
    return f"{x:,.{d}f}".replace(",", " ")


# ───────────────────────── UI ─────────────────────────
# ───────────────────────── 7a. Аудит качества данных (QA) ─────────────────────────
def compute_qa(frames, notes, exclude_std):
    """
    Аудит по странам (слайд 16): получено записей / отсеяно (без фазы, без даты, вне периода) / принято / склеено дублей /
    уникальных молекул / статус источника. frames — {страна: DataFrame из get_country_data}, notes — [(страна, текст, is_demo)].
    Счётчики «получено/отсеяно» приходят из фетчеров (df.attrs["qa"]); у демо и ICTRP их нет (показываются как пусто).
    """
    note_map = {c: (n, d) for c, n, d in notes}
    rows, parts = [], []
    for country, df in frames.items():
        qa = df.attrs.get("qa") or {}
        d = df[df["Phase_Num"].notna()].copy()
        d["Mol_Key"] = d["Drug_Name"].map(normalize_name)
        empty = int((d["Mol_Key"] == "").sum())     # названия, не распознанные нормализацией (например, неизвестные иероглифы)
        d = d[d["Mol_Key"] != ""]
        dedup = d.drop_duplicates(["Trial_ID", "Mol_Key"])
        keys = dedup["Mol_Key"].unique()
        note, is_demo = note_map.get(country, ("", False))
        parts.append(d)
        rows.append({
            "Страна": country, "Источник": ", ".join(sorted(set(df["Source"]))) or "—",
            "Статус источника": "🟡 демо-данные" if is_demo else ("🔴 нет данных" if df.empty else "🟢 реальные данные"),
            "Получено записей": qa.get("seen"), "Без фазы": qa.get("no_phase"), "Без даты": qa.get("no_date"),
            "Вне периода / не по теме / сбой": qa.get("out_period"),
            "Принято (препарат × КИ)": len(df),
            "Склеено дублей записей": len(d) - len(dedup),
            "Склеено вариантов названий": int(d["Drug_Name"].nunique() - d["Mol_Key"].nunique()),
            "Без распознанного названия": empty, "Уникальных молекул": int(len(keys)),
            "Исключено как стандартная терапия": int(sum(any(w in k for w in STANDARD) for k in keys)) if exclude_std else 0,
            "Демо-записей": int(df["is_demo"].sum()), "Комментарий": note})
    allr = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLS + ["Mol_Key"])
    total = lambda col: (int(sum(r[col] for r in rows if r[col] is not None)) if any(r[col] is not None for r in rows) else None)
    n_demo = sum(1 for r in rows if r["Статус источника"].startswith("🟡"))
    n_none = sum(1 for r in rows if r["Статус источника"].startswith("🔴"))
    all_keys = allr["Mol_Key"].unique() if len(allr) else []
    rows.append({
        "Страна": "ИТОГО", "Источник": "—", "Статус источника": f"реальных {len(rows) - n_demo - n_none} · демо {n_demo} · без данных {n_none}",
        "Получено записей": total("Получено записей"), "Без фазы": total("Без фазы"), "Без даты": total("Без даты"),
        "Вне периода / не по теме / сбой": total("Вне периода / не по теме / сбой"), "Принято (препарат × КИ)": total("Принято (препарат × КИ)"),
        "Склеено дублей записей": total("Склеено дублей записей"),
        "Склеено вариантов названий": int(allr["Drug_Name"].nunique() - allr["Mol_Key"].nunique()) if len(allr) else 0,
        "Без распознанного названия": total("Без распознанного названия"), "Уникальных молекул": int(len(all_keys)),
        "Исключено как стандартная терапия": int(sum(any(w in k for w in STANDARD) for k in all_keys)) if exclude_std else 0,
        "Демо-записей": total("Демо-записей"), "Комментарий": ""})
    multi = int((allr.groupby("Mol_Key")["Country"].nunique() >= 2).sum()) if len(allr) else 0
    real = allr[~allr["is_demo"].astype(bool)] if len(allr) else allr
    contra = 0
    if len(real):
        g = real.groupby("Trial_ID").agg(c=("Country", "nunique"), p=("Phase_Label", "nunique"), s=("Status", "nunique"))
        contra = int(((g["c"] > 1) & ((g["p"] > 1) | (g["s"] > 1))).sum())
    extras = {"Молекул, найденных в ≥2 странах": multi,
              "Противоречий (один ID — разные фаза или статус в разных источниках)": contra,
              "Источников без данных или на демо": n_demo + n_none}
    return pd.DataFrame(rows), extras


# ───────────────────────── 7b. Срезы (снимки) и сравнение «срез 1 vs срез 2» ─────────────────────────
STATUS_ORDER = {"Все остановлены": 0, "Часть остановлена": 1, "Не начата / неизвестно": 2, "Идёт / завершена": 3}


def status_label(rec):
    """Сводный статус КИ молекулы по агрегатам дедупликации."""
    if rec.get("Has_Negative_Status"):
        return "Все остановлены" if rec.get("All_Negative") else "Часть остановлена"
    return "Идёт / завершена" if rec.get("Has_Active") else "Не начата / неизвестно"


def save_snapshot(res, d1, d2, exclude_std):
    """Сохраняет срез (все ранжированные молекулы) в SQLite; вызывается после каждого расчёта радара. Возвращает Snapshot_ID."""
    ranked, raw = res["ranked"], res["raw"]
    recs = []
    if not ranked.empty:
        for r in ranked.to_dict("records"):
            recs.append((r["Mol_Key"], r["Molecule"], r["Class"], int(r["Max_Phase"]), str(r["Phase_Label"]), status_label(r),
                         "; ".join(r["Countries"]), int(r["Trials_Count"]), int(r.get("Neg_Trials", 0)), int(r["Rating"]),
                         int(bool(r["Approved"])), int(bool(r["Has_Demo"]))))
    with db() as c:
        cur = c.execute("INSERT INTO snapshots (Created_At, Disease, Period_Start, Period_End, Exclude_Std, Raw_Rows, Demo_Rows, Molecules) "
                        "VALUES (?,?,?,?,?,?,?,?)",
                        (datetime.now().isoformat(timespec="seconds"), res["disease"], d1.isoformat(), d2.isoformat(), int(exclude_std),
                         len(raw), int(raw["is_demo"].sum()) if len(raw) else 0, len(ranked)))
        sid = cur.lastrowid
        c.executemany("INSERT INTO snapshot_molecules (Snapshot_ID, Mol_Key, Molecule, Class, Max_Phase, Phase_Label, Status_Kind, Countries, "
                      "Trials_Count, Neg_Trials, Rating, Approved, Has_Demo) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", [(sid,) + r for r in recs])
    return sid


def list_snapshots():
    with db() as c:
        return pd.read_sql_query("SELECT * FROM snapshots ORDER BY Snapshot_ID DESC", c)


def load_snapshot(sid):
    with db() as c:
        return pd.read_sql_query("SELECT * FROM snapshot_molecules WHERE Snapshot_ID=?", c, params=(int(sid),))


def diff_slices(a, b):
    """
    Сравнение двух срезов на уровне молекул (a — срез 1, b — срез 2). Возвращает (таблица изменений, сводка).
    События: новая молекула, нет в срезе 2, рост/снижение фазы, остановка КИ, смена статуса, новая страна, Δ рейтинга.
    """
    m = a.merge(b, on="Mol_Key", how="outer", suffixes=("_1", "_2"), indicator=True)
    out, summ = [], dict(new=0, dropped=0, phase_up=0, stopped=0, rating_up=0, rating_down=0, unchanged=0)
    for r in m.to_dict("records"):
        ev, both = [], r["_merge"] == "both"
        name = r["Molecule_2"] if r["_merge"] != "left_only" else r["Molecule_1"]
        cls = r["Class_2"] if r["_merge"] != "left_only" else r["Class_1"]
        if r["_merge"] == "right_only":
            ev.append("🆕 Новая молекула")
            summ["new"] += 1
        elif r["_merge"] == "left_only":
            ev.append("➖ Нет в срезе 2")
            summ["dropped"] += 1
        else:
            if r["Max_Phase_2"] > r["Max_Phase_1"]:
                ev.append(f"⬆️ Рост фазы ({r['Phase_Label_1']} → {r['Phase_Label_2']})")
                summ["phase_up"] += 1
            elif r["Max_Phase_2"] < r["Max_Phase_1"]:
                ev.append(f"⬇️ Фаза ниже ({r['Phase_Label_1']} → {r['Phase_Label_2']})")
            s1, s2 = r["Status_Kind_1"], r["Status_Kind_2"]
            if STATUS_ORDER[s2] < STATUS_ORDER[s1] and STATUS_ORDER[s2] <= 1:
                ev.append(f"⛔ Остановка КИ ({s1} → {s2})")
                summ["stopped"] += 1
            elif s1 != s2:
                ev.append(f"🔄 Смена статуса ({s1} → {s2})")
            elif r["Neg_Trials_2"] > r["Neg_Trials_1"]:
                ev.append(f"⛔ Остановлено больше КИ ({int(r['Neg_Trials_1'])} → {int(r['Neg_Trials_2'])})")
                summ["stopped"] += 1
            c1, c2 = str(r["Countries_1"]).split("; "), str(r["Countries_2"]).split("; ")
            if [c for c in c2 if c not in c1]:
                ev.append("🌍 Новая страна: " + ", ".join(c for c in c2 if c not in c1))
        delta = float(r["Rating_2"] - r["Rating_1"]) if both else None
        if delta:
            summ["rating_up" if delta > 0 else "rating_down"] += 1
            if not ev:
                ev.append("📊 Рейтинг изменился")
        if both and not ev:
            summ["unchanged"] += 1
        out.append({
            "Молекула": name, "Класс": cls, "События": "; ".join(ev) or "без изменений",
            "Фаза (срез 1 → срез 2)": f"{r['Phase_Label_1'] if r['_merge'] != 'right_only' else '—'} → {r['Phase_Label_2'] if r['_merge'] != 'left_only' else '—'}",
            "Статус КИ (срез 1 → срез 2)": f"{r['Status_Kind_1'] if r['_merge'] != 'right_only' else '—'} → {r['Status_Kind_2'] if r['_merge'] != 'left_only' else '—'}",
            "Страны (срез 2)": r["Countries_2"] if r["_merge"] != "left_only" else "—",
            "Рейтинг 1": None if r["_merge"] == "right_only" else int(r["Rating_1"]),
            "Рейтинг 2": None if r["_merge"] == "left_only" else int(r["Rating_2"]),
            "Δ Рейтинга": delta})
    t = pd.DataFrame(out)
    if not t.empty:
        t["_k1"] = (t["События"] == "без изменений").astype(int)
        t["_k2"] = -t["Δ Рейтинга"].abs().fillna(0)
        t = t.sort_values(["_k1", "_k2", "Молекула"]).drop(columns=["_k1", "_k2"]).reset_index(drop=True)
    return t, summ


def render_dynamics():
    """Вкладка «Динамика между срезами»: эксперт выбирает два сохранённых среза (каждый расчёт радара создаёт срез)."""
    st.subheader("Динамика между срезами (Срез 1 vs Срез 2)")
    st.caption("Срез сохраняется автоматически при каждом «Сформировать радар». Рассчитайте радар за два периода, либо повторите расчёт "
               "позже за тот же период: изменения фаз и статусов покажут, что изменилось между загрузками реестров.")
    snaps = list_snapshots()
    if len(snaps) < 2:
        st.info(f"Сохранено срезов: {len(snaps)}. Для сравнения нужно минимум два — выполните расчёт ещё раз (другой период или позже).")
        return
    info = {int(r["Snapshot_ID"]): r for r in snaps.to_dict("records")}
    label = lambda i: (f"#{i} · {info[i]['Period_Start']} – {info[i]['Period_End']} · {DISEASE_CONFIG.get(info[i]['Disease'], {}).get('name', info[i]['Disease'])}"
                       f" · загружен {info[i]['Created_At']} · молекул: {info[i]['Molecules']}")
    ids = list(info)   # от новых к старым
    c1, c2 = st.columns(2)
    id1 = c1.selectbox("Срез 1 (база)", ids, index=1, format_func=label, key="snap1")
    id2 = c2.selectbox("Срез 2 (новый)", ids, index=0, format_func=label, key="snap2")
    if id1 == id2:
        st.warning("Выбран один и тот же срез — выберите два разных.")
        return
    s1, s2 = info[id1], info[id2]
    if s1["Disease"] != s2["Disease"]:
        st.warning("Срезы относятся к разным заболеваниям — сравнение молекул некорректно.")
    if s1["Exclude_Std"] != s2["Exclude_Std"]:
        st.warning("В срезах по-разному применён фильтр «исключить стандартную терапию» — часть различий может быть следствием фильтра.")
    if s1["Demo_Rows"] or s2["Demo_Rows"]:
        st.warning(f"В срезах есть демо-данные (срез 1: {s1['Demo_Rows']}, срез 2: {s2['Demo_Rows']} записей) — различия могут быть искусственными.")
    if (s1["Period_Start"], s1["Period_End"]) == (s2["Period_Start"], s2["Period_End"]):
        st.caption("Период одинаковый: различия — это обновления реестров между двумя загрузками.")
    else:
        st.caption("Периоды разные: сравниваются молекулы разных выпусков (кого радар увидел нового, у кого выросла фаза или изменился статус).")
    st.caption("Δ Рейтинга может быть отрицательной даже при росте фазы: по формуле пик привлекательности приходится на фазу II "
               "(после неё вход для лицензирования дороже), а остановленные КИ и штрафы тоже входят в рейтинг.")
    table, summ = diff_slices(load_snapshot(id1), load_snapshot(id2))
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("🆕 Новых молекул", summ["new"])
    m2.metric("⬆️ Рост фазы", summ["phase_up"])
    m3.metric("⛔ Остановки КИ", summ["stopped"])
    m4.metric("📈 Рейтинг вырос", summ["rating_up"])
    m5.metric("📉 Рейтинг снизился", summ["rating_down"])
    show_all = st.checkbox("Показать молекулы без изменений", False, key="snap_all")
    view = table if show_all else table[table["События"] != "без изменений"]
    if view.empty:
        st.info("Существенных изменений между срезами нет.")
    else:
        st.dataframe(view)


def run_pipeline(d1, d2, exclude_std, ictrp_file, chictr_file, disease_key=DEFAULT_DISEASE):
    ictrp_df = fetch_ictrp_data(d1, d2, ictrp_file, disease_key)  # None, если экспорт не загружен
    DEMO_BY_DISEASE = {
        "prostate_cancer": {"США": demo_us_data, "Япония": demo_japan_data, "Китай": demo_china_data},
        "breast_cancer": {c: (lambda s, e, c=c: demo_breast_data(s, e, c)) for c in ("США", "Япония", "Китай")},
    }
    nodemo = lambda s, e: pd.DataFrame(columns=COLS)   # демо-наборы есть только для РПЖ и РМЖ; для остальных демо не подставляем

    def dm_for(country):
        return DEMO_BY_DISEASE.get(disease_key, {}).get(country, nodemo)
    sources = [("США", lambda s, e: fetch_us_data(s, e, disease_key), dm_for("США"), True),
               ("Япония", lambda s, e: fetch_japan_with_fallback(s, e, disease_key), dm_for("Япония"), True),
               ("Китай", lambda s, e: fetch_china_with_fallback(s, e, chictr_file, disease_key), dm_for("Китай"), chictr_file is None)]  # файл пользователя — без кэша
    parts, notes, frames = [], [], {}
    for country, fn, demo, cache in sources:
        df, note, is_demo = get_country_data(country, fn, demo, d1, d2, ictrp_df, cache, disease_key)
        parts.append(df)
        frames[country] = df
        notes.append((country, note, is_demo))
    raw = pd.concat(parts, ignore_index=True)
    raw = raw[raw["Phase_Num"].notna()]
    mols = deduplicate_molecules(raw) if len(raw) else pd.DataFrame()
    if exclude_std and not mols.empty:
        mols = mols[~mols["Mol_Key"].map(lambda k: any(w in k for w in STANDARD))]
    qa, qa_extras = compute_qa(frames, notes, exclude_std)
    res = {"raw": raw, "ranked": rank_molecules(mols, disease_key), "notes": notes, "disease": disease_key,
           "qa": qa, "qa_extras": qa_extras, "period": (d1, d2)}
    try:
        res["snapshot_id"] = save_snapshot(res, d1, d2, exclude_std)   # срез для вкладки «Динамика»
    except Exception:
        log.exception("save_snapshot")
    return res


def _render_load_status():
    """Бейдж статуса последней загрузки (низ сайдбара): реально/демо, дата, источники."""
    R, ts = st.session_state.get("radar"), st.session_state.get("radar_loaded_at")
    st.markdown('<hr class="rx-hr">', unsafe_allow_html=True)
    if not R:
        status_badge("Данные не загружены", "neutral")
        return
    demo = [c for c, _, is_demo in R["notes"] if is_demo]
    status_badge(("Есть демо: " + ", ".join(demo)) if demo else "Реальные данные", "warning" if demo else "success")
    sources = sorted(set(R["raw"]["Source"])) if len(R["raw"]) else []
    st.caption(f"Загружено: {ts or '—'} · источники: {', '.join(sources) or '—'}")


def _page_radar():
    render_radar()


def _page_dynamics():
    render_dynamics()


def main():
    st.set_page_config(page_title="Изварино Фарма — Радар молекул", page_icon="🧬", layout="wide")
    inject_custom_css()
    init_db()

    with st.sidebar:
        st.markdown('<div class="rx-brand">Изварино Фарма<span>Радар перспективных молекул</span></div><hr class="rx-hr">', unsafe_allow_html=True)
        with bordered_container():   # Streamlit >= 1.29; на старых версиях — обычный контейнер
            st.markdown("**Параметры радара**")
            disease_key = st.selectbox("Заболевание", list(DISEASE_CONFIG),
                                       format_func=lambda k: DISEASE_CONFIG[k]["name"] + ("" if DISEASE_CONFIG[k]["rf_population"] else " (шаблон не заполнен)"))
            today = date.today()
            d1 = st.date_input("Дата начала", today - timedelta(days=365))
            d2 = st.date_input("Дата конца", today)
            excl = st.checkbox("Исключить стандартную терапию и плацебо", True)
            with st.expander("Файлы экспорта (резерв)"):
                ictrp_file = st.file_uploader("Резерв: экспорт WHO ICTRP (CSV)", type=["csv"])
                chictr_file = st.file_uploader("Китай: ручной экспорт ChiCTR (CSV/XLSX, опционально; chictr.org.cn, поиск «前列腺癌» → Export)", type=["csv", "xlsx"])
                st.caption("Япония и Китай берутся автоматически (jRCT/Pipeworx, CT.gov: центры в стране). Загруженный ChiCTR-файл имеет приоритет.")
        run = st.button("Сформировать радар", type="primary", **wide_kwargs(st.button))
        status_slot = st.empty()   # заполняется после расчёта, чтобы бейдж не отставал на один прогон
        with status_slot.container():
            _render_load_status()

    st.title("Радар перспективных молекул")
    st.caption(f"{DISEASE_CONFIG[disease_key]['name']} · США (ClinicalTrials.gov) · Япония (jRCT / CT.gov) · Китай (CT.gov / ручной ChiCTR)")

    if run:
        if d1 > d2:
            st.sidebar.error("Дата начала позже даты конца.")
        elif DISEASE_CONFIG[disease_key]["rf_population"] is None:
            st.sidebar.error(
                "Для этого заболевания не заполнены эпидемиология и справочники. "
                "Шаблон есть (запросы на трёх языках уходят), но финансовая воронка заблокирована, "
                "пока rf_population = None. Заполнить: DISEASE_CONFIG[<disease>]['rf_population'].")
        else:
            with st.spinner("Собираем данные (jRCT и ChiCTR могут отвечать медленно), дедуплицируем, считаем рейтинг…"):
                st.session_state["radar"] = run_pipeline(d1, d2, excl, ictrp_file, chictr_file, disease_key)
                st.session_state["radar_loaded_at"] = datetime.now().strftime("%d.%m.%Y %H:%M")
            with status_slot.container():
                _render_load_status()

    # Навигация: st.navigation + st.Page (Streamlit >= 1.36); иначе вкладки st.tabs, оформленные CSS (ui/theme.py)
    if supports_navigation():
        pages = [st.Page(_page_radar, title="Радар молекул", url_path="radar", default=True),
                 st.Page(_page_dynamics, title="Динамика между срезами", url_path="dynamics")]
        st.navigation(pages).run()
    else:
        tab_radar, tab_dyn = st.tabs(["Радар молекул", "Динамика между срезами"])
        with tab_dyn:
            render_dynamics()
        with tab_radar:
            render_radar()


def _rating_badge(r):
    """Цветной бейдж рейтинга: 8-10 зелёный, 5-7 жёлтый, 1-4 красный."""
    if r >= 8:
        return f"🟢 {r}/10"
    if r >= 5:
        return f"🟡 {r}/10"
    return f"🔴 {r}/10"


def _class_icon(cls):
    return {"PARP-ингибитор": "💊", "Радиофармацевтика": "☢️", "Клеточная терапия": "🧬",
            "ADC (антитело-лекарственный конъюгат)": "🎯", "Моноклональные антитела": "🛡️",
            "Малые молекулы (прочее)": "⚗️"}.get(cls, "•")


def _source_line_html(country, note, is_demo):
    badge = status_badge_html(f"{country}: демо" if is_demo else f"{country}: реальные данные", "warning" if is_demo else "success")
    return f'{badge}<span class="rx-note">{_html_escape(note)}</span>'


def render_radar():
    R = st.session_state.get("radar")
    if not R:
        empty_state("Радар ещё не запускался", "Выберите заболевание и период в боковой панели и нажмите «Сформировать радар».", icon="📡")
        return
    disease_key = R.get("disease", DEFAULT_DISEASE)   # заболевание того прогона, по которому построены результаты
    demo_countries = [c for c, _, is_demo in R["notes"] if is_demo]
    if demo_countries:
        st.warning(f"⚠️ Демо-данные: {', '.join(demo_countries)}. Результаты по этим странам не отражают реальность.")
    for country, note, is_demo in R["notes"]:
        st.markdown(_source_line_html(country, note, is_demo), unsafe_allow_html=True)
    raw, ranked = R["raw"], R["ranked"]
    if ranked.empty:
        st.warning("За выбранный период молекул не найдено. Расширьте период.")
        return

    n_demo = int(raw["is_demo"].sum())
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Записей до дедупликации", fmt(len(raw)))
    with c2:
        kpi_card("Уникальных молекул", fmt(len(ranked)))
    with c3:
        kpi_card("Молекул в ≥2 странах", fmt(int((ranked["Countries"].map(len) >= 2).sum())), color="info")
    with c4:
        kpi_card("Демо-записей", fmt(n_demo), color="warning" if n_demo else "success")
    with st.expander("🧪 Аудит качества данных (QA)"):
        if R.get("qa") is not None:
            st.dataframe(R["qa"].drop(columns=["Комментарий"]))
            st.caption(" · ".join(f"{k}: {v}" for k, v in R.get("qa_extras", {}).items()))

    tab_out, tab_dossier, tab_model = st.tabs(["📊 Выпуск", "📁 Досье", "💰 Модель РФ"])
    with tab_out:
        _render_output_table(ranked, disease_key)
    with tab_dossier:
        _render_dossier_cards(ranked, disease_key)
    with tab_model:
        _render_model_tab(ranked, disease_key)


OUTPUT_FILTERS = ["Все", "Только реальные", "Только демо"]
OUTPUT_MAX_ROWS = 50


def _demo_state(rec):
    """«демо» — реальных записей нет вообще (All_Demo); «частично» — демо-строки рядом с реальными; «—» — демо нет."""
    if rec.get("All_Demo", rec.get("Has_Demo")):
        return "демо"
    return "частично" if rec.get("Has_Demo") else "—"


def _filter_ranked(ranked, mode="Все", query=""):
    """Фильтр выпуска. «Только реальные» — без единой демо-записи; «Только демо» — целиком демо. Смешанные видны в режиме «Все»."""
    df = ranked
    if mode == "Только реальные":
        df = df[~df["Has_Demo"].astype(bool)]
    elif mode == "Только демо":
        df = df[df["All_Demo"].astype(bool)] if "All_Demo" in df.columns else df[df["Has_Demo"].astype(bool)]
    q = (query or "").strip().lower()
    if q and not df.empty:
        mask = [q in (str(name) + " " + " ".join(map(str, aliases))).lower() for name, aliases in zip(df["Molecule"], df["Aliases"])]
        df = df[pd.Series(mask, index=df.index, dtype=bool)]
    return df


def _output_view(df):
    """Таблица для показа: рейтинг — число (для ProgressColumn), без эмодзи."""
    recs = df.to_dict("records")
    return pd.DataFrame({
        "Рейтинг": [int(r["Rating"]) for r in recs],
        "Молекула": [r["Molecule"] for r in recs],
        "Класс": [class_short(r["Class"]) for r in recs],
        "Фаза": [r["Phase_Label"] for r in recs],
        "Страны": [" · ".join(r["Countries"]) if isinstance(r["Countries"], list) else str(r["Countries"]) for r in recs],
        "ЖНВЛП": [f"+{int(r['ZhVnlp_Pts'])}" if r.get("ZhVnlp_Pts") else "—" for r in recs],
        "Рекомендация": [recommend(r)[0] for r in recs],
        "Демо": [_demo_state(r) for r in recs],
    })


def _render_output_table(ranked, disease_key):
    """Таблица-выпуск: фильтр по источнику данных, поиск по названию, колонки через column_config."""
    section_header("Выпуск: молекулы-кандидаты", "Отсортированы по рейтингу. Расшифровка рейтинга — в карточке досье; ЖНВЛП — информационный индикатор, в рейтинг не входит.")
    f1, f2 = st.columns([3, 2])
    with f1:
        if supports_segmented_control():   # Streamlit >= 1.40; иначе st.radio
            mode = st.segmented_control("Данные", OUTPUT_FILTERS, default="Все", key="out_filter", label_visibility="collapsed") or "Все"
        else:
            mode = st.radio("Данные", OUTPUT_FILTERS, horizontal=True, key="out_filter", label_visibility="collapsed")
    with f2:
        icon_kw = {"icon": ":material/search:"} if accepts(st.text_input, "icon") else {}   # иконка поиска — только в новых версиях
        query = st.text_input("Поиск по названию", key="out_query", placeholder="Поиск по названию молекулы", label_visibility="collapsed", **icon_kw)

    df = _filter_ranked(ranked, mode, query)
    if df.empty:
        empty_state("Ничего не найдено", "Измените фильтр или период", icon="🔍")
    else:
        view = _output_view(df.head(OUTPUT_MAX_ROWS))
        st.dataframe(view, hide_index=True, **wide_kwargs(st.dataframe), column_config={
            "Рейтинг": st.column_config.ProgressColumn("Рейтинг", min_value=1, max_value=10, format="%d/10"),
            "Фаза": st.column_config.TextColumn("Фаза", width="small"),
            "Рекомендация": st.column_config.TextColumn("Рекомендация", width="large"),
            "ЖНВЛП": st.column_config.TextColumn("ЖНВЛП", width="small"),
            "Демо": st.column_config.TextColumn("Демо", width="small", help="демо — реальных записей нет; частично — часть данных демо; — демо нет"),
        })
        st.caption(f"Показано {len(view)} из {len(ranked)}. Все молекулы — в раскрывающемся списке ниже и на листе «Все молекулы» в Excel.")
    with st.expander("Все молекулы с рейтингом (после дедупликации)"):
        st.dataframe(flat(ranked[["Molecule", "Aliases", "Countries", "Phase_Label", "Class", "Approved",
                                  "Rating", "Rating_Detail", "Trials_Count", "Has_Demo"]]))
    _render_comparison(ranked, disease_key)


def _default_model_params(m, disease_key):
    """Параметры модели по умолчанию (без слайдеров): для сравнения молекул. Не используются для DOCX/PDF/Excel — там значения слайдеров."""
    cfg = DISEASE_CONFIG[disease_key]
    lbl, dflt, lo, hi, src = cohort_spec(m, disease_key)
    return {"price": 40_000, "share": 0.20, "access": 0.60, "mcrpc": cfg["target_share"] or 0.05, "target": dflt / 100,
            "months": 6, "packs": 1, "launch": 2028, "eval_year": 2030, "pop": cfg["rf_population"]}


BARRIER_NOTE = {   # короткое пояснение к штрафу за модальность (значения штрафов — MODALITY_ENTRY_PENALTY)
    "Радиофармацевтика": "радиофармацевтика: изотоп, ядерная медицина",
    "Клеточная терапия": "клеточная терапия: GMP, аферез",
    "ADC (антитело-лекарственный конъюгат)": "ADC",
    "Моноклональные антитела": "антитела",
    "PARP-ингибитор": "малая молекула",
    "Малые молекулы (прочее)": "малая молекула",
}


def _barrier_label(cls):
    """«−2 (радиофармацевтика: изотоп, ядерная медицина)», «0 (малая молекула)» — штраф с пояснением вместо голого числа."""
    n = MODALITY_ENTRY_PENALTY.get(cls, 0)
    return f"{'−' if n else ''}{n} ({BARRIER_NOTE.get(cls, cls)})"


def _render_comparison(ranked, disease_key):
    """Сравнение 2–4 выбранных молекул side-by-side."""
    st.markdown("##### Сравнить молекулы")
    uniq = ranked.drop_duplicates("Molecule")           # индекс по названию должен быть уникальным
    options = uniq.head(15)["Molecule"].tolist()
    chosen = st.multiselect("Выберите 2–4 молекулы для сравнения", options, default=options[:3], key="cmp_select", max_selections=4)
    if len(chosen) < 2:
        st.caption("Выберите минимум две молекулы.")
        return
    sel = uniq.set_index("Molecule")
    cmp = pd.DataFrame({
        "Рейтинг": [_rating_badge(int(sel.loc[mol, "Rating"])) for mol in chosen],
        "Фаза": [sel.loc[mol, "Phase_Label"] for mol in chosen],
        "Класс": [f"{_class_icon(sel.loc[mol, 'Class'])} {sel.loc[mol, 'Class']}" for mol in chosen],
        "Барьер входа": [_barrier_label(sel.loc[mol, "Class"]) for mol in chosen],
        "Локальное произв. РФ": [-LOCAL_PRODUCTION_PENALTY if sel.loc[mol, "Mol_Key"] in LOCAL_PRODUCTION_RF else 0 for mol in chosen],
        "Одобрение": [f"−{APPROVED_PENALTY}" if sel.loc[mol, "Approved"] else "0" for mol in chosen],
        "ЖНВЛП (инфо)": [f"+{int(sel.loc[mol, 'ZhVnlp_Pts'])}" for mol in chosen],
        "Выручка, млн ₽ (допущения по умолчанию)": [
            round(revenue_model(_default_model_params(sel.loc[mol], disease_key))["Revenue"] / 1e6, 1) for mol in chosen],
    }, index=chosen)
    st.dataframe(cmp)


def _render_transparency_badges(m):
    """Плашки источника, демо, остановленных КИ, барьеров и одобрения — по слайду 16 кейса."""
    if m.get("Has_Demo"):
        st.error("🟡 **В карточке есть ДЕМО-ДАННЫЕ** — не отражают реальные исследования. Не для принятия решений.")
    else:
        st.caption(f"🟢 Источники: {'; '.join(m['Countries'])} · реальные данные из реестров")
    if m.get("Has_Negative_Status"):
        if m.get("All_Negative"):
            st.warning(f"⚠️ Все исследования остановлены/отозваны ({m.get('Neg_Trials')} из {m.get('Trials_Count')}): штраф −4.")
        else:
            st.caption(f"Остановлено или отозвано {m.get('Neg_Trials')} из {m.get('Trials_Count')} исследований: штраф −1.")
    ep = MODALITY_ENTRY_PENALTY.get(m["Class"], 0)
    if m["Class"] == "Радиофармацевтика":
        st.warning(f"☢️ Радиофармацевтика: инфраструктура ядерной медицины (изотоп, PET/SPECT, T½ Lu-177 ≈ 6,6 сут.). Барьер входа −{ep}.")
    elif m["Class"] == "Клеточная терапия":
        st.warning(f"🧬 Клеточная терапия: GMP-лаборатория, аферез, криоконсервация. Барьер входа −{ep}.")
    elif ep:
        st.caption(f"Барьер входа по модальности ({m['Class']}): −{ep}.")
    if m["Mol_Key"] in LOCAL_PRODUCTION_RF:
        st.warning(f"🇷🇺 В РФ уже есть локальное производство (ядерные аптеки, изотоп Lu-177 — Росатом): −{LOCAL_PRODUCTION_PENALTY}.")
    if m["Approved"]:
        st.info(f"✅ Уже одобрена ({m['Approval_Note']}): −{APPROVED_PENALTY}, фокус — лицензирование/производство.")


def _render_funnel_controls(m, disease_key, i):
    """Слайдеры допущений, метрики, воронка и сценарии для одной молекулы. Возвращает p (параметры модели из слайдеров)."""
    cfg = DISEASE_CONFIG[disease_key]
    stage = cfg.get("stage_label", "Доля целевой стадии")
    st.markdown("##### Финансовая воронка (условные допущения, редактируются)")
    k = f"{i}_{m['Mol_Key']}"
    lbl, dflt, lo, hi, src = cohort_spec(m, disease_key)
    s1, s2, s3 = st.columns(3)
    price = s1.slider("Цена за упаковку, ₽", 5_000, 300_000, 40_000, 1_000, key=f"p{k}")
    share = s2.slider("Доля назначений, %", 1, 50, 20, key=f"s{k}") / 100
    access = s3.slider("Доступ к терапии, %", 10, 100, 60, key=f"a{k}") / 100
    s4, s5, s6 = st.columns(3)
    mcrpc = s4.slider(f"{stage} в базовой популяции, %", 1, 40, round(cfg["target_share"] * 100), key=f"b{k}") / 100
    target = s5.slider(lbl, lo, hi, dflt, 0.01, format="%.2f", key=f"c{k}") / 100
    months = s6.slider("Длительность курса, мес.", 1, 24, 6, key=f"m{k}")
    s7, s8, s9 = st.columns(3)
    packs = s7.slider("Упаковок в месяц", 1, 4, 1, key=f"k{k}")
    launch = s8.slider("Год выхода на рынок РФ", 2027, 2035, 2028, key=f"l{k}")
    eval_year = s9.slider("Год оценки выручки", 2027, 2040, 2030, key=f"y{k}")
    p = dict(price=price, share=share, access=access, mcrpc=mcrpc, target=target, months=months,
             packs=packs, launch=launch, eval_year=eval_year, pop=cfg["rf_population"])
    f = revenue_model(p)

    x1, x2, x3 = st.columns(3)
    x1.metric("Пациентов получат препарат (SOM), базовый", fmt(f["SOM"]))
    x2.metric("Упаковок за год", fmt(f["Packs"]))
    x3.metric("Годовая выручка в РФ, млн ₽", fmt(f["Revenue"] / 1e6, 1))
    st.caption(f"Воронка: популяция ({fmt(cfg['rf_population'])}) × {stage.lower()} × {lbl.rsplit(',', 1)[0]} × доступ × назначения")
    st.caption(src)
    st.caption(cfg.get("stage_src", COHORT_SRC["mcrpc"]))
    st.caption(cfg["population_src"])
    zh_pts, zh_why = zhvnlp_potential(m, disease_key, price * months * packs)   # по текущей цене из слайдеров
    m["ZhVnlp_Pts"], m["ZhVnlp_Why"] = zh_pts, zh_why
    (st.success if zh_pts >= 2 else st.info)(
        f"💰 ЖНВЛП-потенциал (эвристика): +{zh_pts} из 3 — {zh_why}. Это не прогноз включения в перечень. "
        f"Показатель информационный, в рейтинг не входит.")

    fig = go.Figure(go.Funnel(
        y=["TAM: популяция в РФ (на учёте)", cfg.get("stage_short", "целевая стадия"), "Целевая когорта", "SAM: есть доступ к терапии",
           "SOM: получат препарат"],
        x=[f["TAM"], f["Mcrpc"], f["Cohort"], f["SAM"], f["SOM"]], textinfo="value+percent initial"))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, key=f"fig{k}")

    rows = []
    for name, (pm, sm, sh) in SCENARIOS.items():
        fs = revenue_model(p, pm, sm, sh)
        rows.append({"Сценарий": name, "Цена, ₽": round(price * pm), "Доля назначений, %": round(min(MAX_SHARE, share * sm) * 100, 1),
                     "Год выхода": fs["Launch"], "Пациентов (SOM)": round(fs["SOM"]), "Выручка, млн ₽": round(fs["Revenue"] / 1e6, 1)})
    st.dataframe(pd.DataFrame(rows))
    return p


def _render_dossier_cards(ranked, disease_key):
    """Карточки ТОП-3: метрики, плашки прозрачности, клиника, ручные данные РФ, рекомендация, воронка, экспорт DOCX/Excel/PDF."""
    R = st.session_state["radar"]
    st.markdown("##### Досье ТОП-3 (с экспортом в DOCX)")
    models = []
    for i, m in enumerate(ranked.head(3).to_dict("records"), 1):
        demo_tag = " · ДЕМО" if m["Has_Demo"] else ""
        with st.expander(f"{_class_icon(m['Class'])} #{i} {m['Molecule']} — {_rating_badge(m['Rating'])}{demo_tag}", expanded=(i == 1)):
            a, b, c = st.columns(3)
            a.metric("Рейтинг", f"{m['Rating']}/10", help=m["Rating_Detail"])
            b.metric("Макс. фаза", m["Phase_Label"])
            c.metric("Исследований", m["Trials_Count"])
            _render_transparency_badges(m)
            st.markdown(f"**Компании:** {', '.join(m['Sponsors']) or '—'}  \n"
                        f"**Страны:** {', '.join(m['Countries'])}  \n"
                        f"**Класс:** {m['Class']}  \n"
                        f"**Оригинатор (справочник):** {m.get('Owner') or 'не проверено'}  \n"
                        f"**Названия в реестрах:** {', '.join(m['Aliases'])}  \n"
                        f"**Расшифровка рейтинга:** {m['Rating_Detail']}")
            if m.get("Enrollment_Max"):
                design = f"{m.get('Allocation') or '—'} / {m.get('InterventionModel') or '—'}"
                st.markdown(f"**Размер выборки (макс.):** {m['Enrollment_Max']:,}  \n**Дизайн:** {design}".replace(",", " "))
            if m.get("Primary_Outcome"):
                st.caption(f"Конечные точки: {m['Primary_Outcome']}")
            siblings = ranked[(ranked["Class"] == m["Class"]) & (ranked["Molecule"] != m["Molecule"])]["Molecule"].tolist()[:5]
            if siblings:
                st.markdown(f"**В той же категории:** {', '.join(siblings)}")
            st.markdown("**Исследования:** " + ", ".join(
                f"[{t}]({u})" if u else (f"{t} (демо)" if str(t).startswith("DEMO-") else str(t))
                for t, u in zip(m["Trial_IDs"][:10], m["URLs"][:10])))
            k = f"d{i}_{m['Mol_Key']}"
            st.markdown("**🇷🇺 Ручные данные по РФ (для досье)**")
            cc1, cc2 = st.columns(2)
            m["GRLS"] = cc1.selectbox("ГРЛС (РФ)", ["не проверено", "зарегистрировано", "не зарегистрировано"], key=f"grls{k}")
            m["Patent_Status"] = cc2.selectbox("Патентный статус", ["не проверено", "свободен", "под защитой", "истекает <3 лет"], key=f"pat{k}")
            st.caption("Проверка вручную по МНН: [ГРЛС](https://grls.rosminzdrav.ru/) · [Роспатент](https://searchplatform.rospatent.gov.ru/) · "
                       "[Espacenet](https://worldwide.espacenet.com/). Автоматическая проверка патентов по МНН ненадёжна: охранные документы описывают соединения формулой.")
            act, reason, risk, revisit = recommend(m)
            st.info(f"**{act}**\n\n*Основание:* {reason}\n\n*Риск:* {risk}\n\n*Пересмотр при:* {revisit}")
            p = _render_funnel_controls(m, disease_key, i)
            models.append((m, p))
            # DOCX строится по значениям слайдеров (p), поэтому кнопка — после блока воронки
            try:
                st.download_button("📄 Скачать досье (DOCX)", build_dossier_docx(m, p, disease_key),
                                   file_name=f"dossier_{m['Mol_Key']}_{date.today():%Y%m%d}.docx",
                                   mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document", key=f"docx{k}")
            except ImportError:
                st.caption("DOCX недоступен: установите python-docx (pip install -r requirements.txt).")

    if models:
        st.download_button("📊 Скачать инвестиционный отчёт (Excel)",
                           build_excel(models, ranked, R["raw"], R.get("qa"), R.get("qa_extras")),
                           file_name=f"investment_report_{date.today():%Y%m%d}.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        try:
            pdf = build_executive_summary(models, ranked, disease_key, R.get("period", ("", "")))
        except ImportError:
            pdf = None
        if pdf:
            st.download_button("📑 Скачать Executive Summary (PDF)", pdf, file_name=f"executive_summary_{date.today():%Y%m%d}.pdf",
                               mime="application/pdf")
        else:
            st.caption("PDF недоступен: нет библиотеки reportlab или шрифта с кириллицей (положите DejaVuSans.ttf в папку fonts/ рядом с app.py).")


def _render_model_tab(ranked, disease_key):
    st.info("Параметры модели РФ задаются слайдерами в карточках подвкладки «Досье» (блок «Финансовая воронка»). "
            "Эта вкладка зарезервирована под сводную модель и пока не содержит расчётов.")


if __name__ == "__main__":
    main()
