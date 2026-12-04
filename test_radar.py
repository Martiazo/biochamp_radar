"""
Автотесты «Радара молекул». Запуск:  python -m unittest -v test_radar     (или: pytest -v test_radar.py)
Тесты не обращаются к сети и не трогают рабочую radar.db: БД создаётся во временной папке.
"""
import io
import logging
import os
import sys
import tempfile
import unittest
from datetime import date
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _m in ("streamlit", "plotly", "plotly.graph_objects"):   # интерфейс для тестов логики не нужен
    try:
        __import__(_m)
    except ImportError:
        sys.modules[_m] = MagicMock()

import pandas as pd  # noqa: E402
import requests  # noqa: E402

import app as A  # noqa: E402


def setUpModule():
    logging.disable(logging.CRITICAL)


D1, D2 = date(2026, 1, 1), date(2026, 11, 26)


def row(country="США", tid="NCT1", drug="Olaparib", status="RECRUITING", phase_num=2, phase_label="II", enrollment=0,
        sponsor="Sp", demo=False, allocation="", model="", outcome=""):
    """Строка исходного DataFrame в формате COLS."""
    return [country, tid, drug, sponsor, phase_label, phase_num, status, "2026-03-01", "", "u", "ctgov", demo,
            enrollment, allocation, model, outcome]


def frame(*rows):
    return pd.DataFrame(list(rows), columns=A.COLS)


def mol(**kw):
    """Минимальная запись молекулы для расчёта рейтинга."""
    base = dict(Mol_Key="x", Molecule="X", Max_Phase=2, Phase_Label="II", Countries=["США"], Class="Малые молекулы (прочее)",
                Approved=False, Status="RECRUITING")
    base.update(kw)
    return base


class TestNormalizeNames(unittest.TestCase):
    def test_lu177_variants_merge(self):
        for name in ["Lu-177-PSMA-617", "177Lu-PSMA-617", "[177Lu]Lu-PSMA-617", "LNC-1001", "Pluvicto",
                     "177镥-PSMA-617注射液", "ルテチウム(177Lu)ビピボチド テトラキセタン"]:
            self.assertEqual(A.normalize_name(name), "lu177psma617", name)

    def test_cjk_drug_names(self):
        cases = {"奥拉帕利": "olaparib", "オラパリブ": "olaparib", "尼拉帕利": "niraparib", "ニラパリブ": "niraparib",
                 "氟唑帕利": "fuzuloparib", "帕米帕利": "pamiparib", "瑞维鲁胺": "shr3680", "SHR-3680": "shr3680",
                 "Rezvilutamide": "shr3680"}
        for name, key in cases.items():
            self.assertEqual(A.normalize_name(name), key, name)

    def test_dose_and_form_stripped(self):
        self.assertEqual(A.normalize_name("Olaparib tablets 300 mg"), "olaparib")
        self.assertEqual(A.normalize_name("Niraparib 100 mg capsules"), "niraparib")
        self.assertEqual(A.normalize_name("Olaparib"), A.normalize_name("OLAPARIB"))

    def test_unknown_cjk_gives_empty_key(self):
        self.assertEqual(A.normalize_name("安慰剂"), "")


class TestParsing(unittest.TestCase):
    def test_phase_text(self):
        cases = {"Phase 2-3": (3, "II/III"), "Phase I/II": (2, "I/II"), "Ⅱ期": (2, "II"), "第III相": (3, "III"),
                 "IV期": (3, "IV"), "Not applicable": (None, None)}
        for text, expected in cases.items():
            self.assertEqual(A.parse_phase_text(text), expected, text)

    def test_ctgov_phases_keep_combined_label(self):
        self.assertEqual(A.parse_phases(["PHASE1", "PHASE2"]), (2, "I/II"))
        self.assertEqual(A.parse_phases(["NA"]), (None, None))

    def test_dates_including_chinese(self):
        self.assertEqual(A._to_date("2023年4月15日"), date(2023, 4, 15))
        self.assertEqual(A._to_date("2023年4月"), date(2023, 4, 1))
        self.assertEqual(A._to_date("15 Apr 2023"), date(2023, 4, 15))
        self.assertEqual(A._to_date("Mar. 01, 2026"), date(2026, 3, 1))
        self.assertEqual(A._to_date("From 2026-03-01 00:00:00 To 2028-03-01"), date(2026, 3, 1))
        self.assertIsNone(A._to_date(""))
        self.assertIsNone(A._to_date("нет даты"))

    def test_split_drugs(self):
        self.assertEqual(A._split_drugs("Experimental: LNC-1001; Control: placebo"), ["LNC-1001", "placebo"])
        self.assertEqual(A._split_drugs("试验组：氟唑帕利；对照组：安慰剂"), ["氟唑帕利", "安慰剂"])
        self.assertEqual(A._split_drugs("Device: scanner"), [])


class TestDeduplicate(unittest.TestCase):
    def test_same_molecule_from_three_countries_merges(self):
        raw = frame(row("США", "NCT1", "Lu-177-PSMA-617", phase_num=3, phase_label="III"),
                    row("Япония", "jRCT1", "177Lu-PSMA-617", phase_num=2, phase_label="II"),
                    row("Китай", "ChiCTR1", "LNC-1001", phase_num=2, phase_label="II"))
        m = A.deduplicate_molecules(raw)
        self.assertEqual(len(m), 1)
        r = m.iloc[0]
        self.assertEqual(r.Mol_Key, "lu177psma617")
        self.assertEqual(r.Countries, ["США", "Япония", "Китай"])
        self.assertEqual(r.Max_Phase, 3)
        self.assertEqual(r.Phase_Label, "III")
        self.assertEqual(r.Trials_Count, 3)
        self.assertIn("LNC-1001", r.Aliases)

    def test_has_demo_and_all_demo_are_separate(self):
        mixed = A.deduplicate_molecules(frame(row("США", "N1", "Olaparib"), row("Китай", "D1", "Olaparib", demo=True))).iloc[0]
        self.assertTrue(mixed.Has_Demo and not mixed.All_Demo)
        demo_only = A.deduplicate_molecules(frame(row("Китай", "D1", "Olaparib", demo=True))).iloc[0]
        self.assertTrue(demo_only.Has_Demo and demo_only.All_Demo)
        real = A.deduplicate_molecules(frame(row("США", "N1", "Olaparib"))).iloc[0]
        self.assertFalse(real.Has_Demo or real.All_Demo)

    def test_name_variants_of_one_trial_are_not_double_counted(self):
        m = A.deduplicate_molecules(frame(row(drug="Olaparib"), row(drug="Olaparib 300 mg")))
        self.assertEqual(len(m), 1)
        self.assertEqual(m.iloc[0].Trials_Count, 1)

    def test_unrecognised_names_are_dropped(self):
        m = A.deduplicate_molecules(frame(row(tid="C1", drug="安慰剂"), row(tid="C2", drug="氟唑帕利")))
        self.assertEqual(m.Mol_Key.tolist(), ["fuzuloparib"])

    def test_latin_name_is_shown_first(self):
        m = A.deduplicate_molecules(frame(row("Китай", "C1", "氟唑帕利"), row("США", "N1", "Fuzuloparib")))
        self.assertEqual(m.iloc[0].Molecule, "Fuzuloparib")

    def test_status_is_counted_per_unique_trial(self):
        raw = frame(row("США", "N1", "Olaparib", "TERMINATED"), row("Япония", "N1", "Olaparib", "TERMINATED"),
                    row("Китай", "N1", "Olaparib", "TERMINATED"), row("США", "N2", "Olaparib", "RECRUITING"))
        r = A.deduplicate_molecules(raw).iloc[0]
        self.assertEqual((r.Neg_Trials, r.Trials_Count), (1, 2))
        self.assertTrue(r.Has_Negative_Status)
        self.assertFalse(r.All_Negative)
        self.assertTrue(r.Has_Active)

    def test_all_trials_stopped(self):
        r = A.deduplicate_molecules(frame(row(tid="N1", status="TERMINATED"), row(tid="N2", status="WITHDRAWN"))).iloc[0]
        self.assertTrue(r.All_Negative)

    def test_clinical_fields_come_from_the_largest_trial(self):
        raw = frame(row(tid="N1", enrollment=50, allocation="NON_RANDOMIZED", outcome="ORR"),
                    row(tid="N2", enrollment=500, allocation="RANDOMIZED", model="PARALLEL", outcome="rPFS"))
        r = A.deduplicate_molecules(raw).iloc[0]
        self.assertEqual((r.Enrollment_Max, r.Allocation, r.InterventionModel, r.Primary_Outcome), (500, "RANDOMIZED", "PARALLEL", "rPFS"))


class TestRating(unittest.TestCase):
    def score(self, **kw):
        return A.calculate_investment_rating(mol(**kw))[0]

    def test_base_score(self):   # фаза II +3, активное +1, США +2, прочий класс +1
        self.assertEqual(self.score(), 7)

    def test_phase_peak_is_phase_two(self):
        self.assertGreater(self.score(Max_Phase=2), self.score(Max_Phase=3))
        self.assertGreater(self.score(Max_Phase=3), self.score(Max_Phase=1))

    def test_geography_and_multiregion_bonus(self):
        self.assertEqual(self.score(Countries=["США", "Япония"]), 7 + 1 + 1)   # +1 Япония, +1 за ≥2 страны

    def test_approved_penalty(self):
        self.assertEqual(self.score(Approved=True), 6)

    def test_modality_barrier_and_local_production(self):
        self.assertEqual(self.score(Class="Радиофармацевтика"), 3 + 1 + 2 + 2 - 2)
        self.assertEqual(self.score(Class="Радиофармацевтика", Mol_Key="lu177psma617"), 3 + 1 + 2 + 2 - 2 - 1)

    def test_status_penalty_all_vs_partial(self):
        self.assertEqual(self.score(Status="TERMINATED", Has_Negative_Status=True, All_Negative=True), 3 - 4 + 2 + 1)
        self.assertEqual(self.score(Status="TERMINATED", Has_Negative_Status=True, All_Negative=False), 3 - 1 + 2 + 1)

    def test_not_yet_recruiting_is_not_active(self):
        self.assertEqual(self.score(Status="NOT_YET_RECRUITING"), 3 + 0 + 2 + 1)

    def test_score_is_clamped(self):
        self.assertEqual(self.score(Max_Phase=2, Countries=["США", "Япония", "Китай"], Class="PARP-ингибитор"), 10)   # сырое 3+1+5+2 = 11
        self.assertEqual(self.score(Max_Phase=1, Status="TERMINATED", Has_Negative_Status=True, All_Negative=True, Approved=True,
                                    Class="Радиофармацевтика"), 1)

    def test_zhvnlp_does_not_change_rating(self):
        a = A.calculate_investment_rating(mol(Primary_Outcome="rPFS"))[0]
        b = A.calculate_investment_rating(mol(Primary_Outcome=""))[0]
        self.assertEqual(a, b)
        self.assertGreater(A.zhvnlp_potential(mol(Primary_Outcome="rPFS"))[0], A.zhvnlp_potential(mol(Primary_Outcome=""))[0])

    def test_detect_class(self):
        cases = {"Olaparib": "PARP-ингибитор", "Fuzuloparib": "PARP-ингибитор", "Lu-177-PSMA-617": "Радиофармацевтика",
                 "Radium-223": "Радиофармацевтика", "Pembrolizumab": "Моноклональные антитела",
                 "Enfortumab vedotin": "ADC (антитело-лекарственный конъюгат)", "CAR-T": "Клеточная терапия",
                 "Carcinoma vaccine": "Малые молекулы (прочее)", "MK-5684": "Малые молекулы (прочее)"}
        for name, cls in cases.items():
            self.assertEqual(A.detect_class(A.normalize_name(name), [name]), cls, name)

    def test_cohort_spec_by_class(self):
        self.assertEqual(A.cohort_spec({"Class": "PARP-ингибитор"})[1], 19.28)
        self.assertEqual(A.cohort_spec({"Class": "Радиофармацевтика"})[1], 40.0)
        self.assertEqual(A.cohort_spec({"Class": "Малые молекулы (прочее)"})[1], 30.0)

    def test_status_penalty_in_recommendation(self):
        r = A.rank_molecules(A.deduplicate_molecules(frame(row(tid="N1", status="TERMINATED"), row(tid="N2", status="WITHDRAWN")))).iloc[0].to_dict()
        self.assertIn("Снизить приоритет", A.recommend(r)[0])


class TestRevenue(unittest.TestCase):
    P = dict(price=40000, share=0.2, access=0.6, mcrpc=0.05, months=6, packs=1, launch=2028, eval_year=2030, pop=344000, target=0.1928)

    def test_parp_base_revenue(self):   # 344 000 × 5% × 19,28% × 60% × 20% × 6 мес × 40 000 ₽
        f = A.revenue_model(self.P)
        self.assertAlmostEqual(f["Revenue"], 95_505_408, delta=1)
        self.assertAlmostEqual(f["SOM"], 397.9392, places=3)

    def test_funnel_is_monotonic(self):
        f = A.revenue_model(self.P)
        self.assertGreaterEqual(f["TAM"], f["Mcrpc"])
        self.assertGreaterEqual(f["Mcrpc"], f["Cohort"])
        self.assertGreaterEqual(f["Cohort"], f["SAM"])
        self.assertGreaterEqual(f["SAM"], f["SOM"])

    def test_scenarios_are_ordered(self):
        low, base, high = (A.revenue_model(self.P, *A.SCENARIOS[n])["Revenue"] for n in ("Низкий", "Базовый", "Высокий"))
        self.assertLess(low, base)
        self.assertLess(base, high)

    def test_launch_year_ramp(self):
        self.assertEqual(A.revenue_model(dict(self.P, eval_year=2027))["Revenue"], 0)
        self.assertAlmostEqual(A.revenue_model(dict(self.P, eval_year=2028))["Revenue"], A.revenue_model(self.P)["Revenue"] / 3, delta=1)

    def test_prescription_share_is_capped(self):
        capped = A.revenue_model(dict(self.P, share=0.5), share_mult=1.4)["SOM"]
        self.assertAlmostEqual(capped, A.revenue_model(dict(self.P, share=0.5))["SOM"], places=6)

    def test_excel_contains_live_formulas_and_qa(self):
        raw = pd.concat([A.demo_us_data(D1, D2), A.demo_japan_data(D1, D2), A.demo_china_data(D1, D2)], ignore_index=True)
        ranked = A.rank_molecules(A.deduplicate_molecules(raw))
        models = [(m, dict(self.P, target=A.cohort_spec(m)[1] / 100)) for m in ranked.head(3).to_dict("records")]
        frames = {c: raw[raw.Country == c] for c in ("США", "Япония", "Китай")}
        qa, extras = A.compute_qa(frames, [(c, "демо", True) for c in frames], True)
        import openpyxl
        wb = openpyxl.load_workbook(io.BytesIO(A.build_excel(models, ranked, raw, qa, extras)))
        ws = wb["Модель РФ"]
        self.assertTrue(ws["Q2"].value.startswith("=IF(O2<M2+N2"))
        self.assertEqual(ws["V2"].value, "=U2*J2*I2")
        self.assertEqual(ws["C2"].value, 344000)
        texts = [str(c.value) for row_ in wb["Допущения"].iter_rows() for c in row_ if c.value]
        self.assertIn("Аудит качества данных (QA)", texts)
        self.assertIn("ИТОГО", texts)


class TestQA(unittest.TestCase):
    def test_counts_and_totals(self):
        us = frame(row("США", "N1", "Olaparib"), row("США", "N1", "Olaparib 300 mg"), row("США", "N2", "Docetaxel"),
                   row("США", "N3", "安慰剂"))
        us.attrs["qa"] = {"seen": 10, "no_phase": 4, "no_date": 1, "out_period": 0}
        cn = frame(row("Китай", "C1", "奥拉帕利", status="TERMINATED"), row("Китай", "N2", "Docetaxel", status="COMPLETED"))
        qa, extras = A.compute_qa({"США": us, "Китай": cn}, [("США", "ok", False), ("Китай", "demo", True)], exclude_std=True)
        u = qa[qa["Страна"] == "США"].iloc[0]
        self.assertEqual((u["Получено записей"], u["Без фазы"], u["Без даты"]), (10, 4, 1))
        self.assertEqual(u["Склеено дублей записей"], 1)           # Olaparib + Olaparib 300 mg в одном КИ
        self.assertEqual(u["Без распознанного названия"], 1)       # 安慰剂
        self.assertEqual(u["Уникальных молекул"], 2)
        self.assertEqual(u["Исключено как стандартная терапия"], 1)  # docetaxel
        self.assertEqual(u["Статус источника"], "🟢 реальные данные")
        self.assertEqual(qa[qa["Страна"] == "Китай"].iloc[0]["Статус источника"], "🟡 демо-данные")
        t = qa[qa["Страна"] == "ИТОГО"].iloc[0]
        self.assertEqual(t["Получено записей"], 10)
        self.assertEqual(t["Уникальных молекул"], 2)               # olaparib (в т.ч. 奥拉帕利) и docetaxel
        self.assertEqual(extras["Молекул, найденных в ≥2 странах"], 2)

    def test_contradiction_between_sources(self):
        a = frame(row("США", "N1", "Olaparib", "RECRUITING"))
        b = frame(row("Китай", "N1", "Olaparib", "TERMINATED"))
        _, extras = A.compute_qa({"США": a, "Китай": b}, [("США", "", False), ("Китай", "", False)], False)
        self.assertEqual(extras["Противоречий (один ID — разные фаза или статус в разных источниках)"], 1)

    def test_empty_source_is_flagged(self):
        qa, _ = A.compute_qa({"США": frame(row())[0:0]}, [("США", "", False)], False)
        self.assertEqual(qa.iloc[0]["Статус источника"], "🔴 нет данных")


class TestFetchers(unittest.TestCase):
    @staticmethod
    def study(nct, phase, drug="Olaparib", n=120):
        return {"protocolSection": {"identificationModule": {"nctId": nct},
                "statusModule": {"overallStatus": "RECRUITING", "startDateStruct": {"date": "2026-03"}},
                "designModule": {"phases": phase, "enrollmentInfo": {"count": n}, "designInfo": {"allocation": "RANDOMIZED", "interventionModel": "PARALLEL"}},
                "outcomesModule": {"primaryOutcomes": [{"measure": "rPFS"}, {"measure": "OS"}, {"measure": "x"}]},
                "sponsorCollaboratorsModule": {"leadSponsor": {"name": "Sp"}},
                "armsInterventionsModule": {"interventions": [{"type": "DRUG", "name": drug}, {"type": "PROCEDURE", "name": "Surgery"}]}}}

    def test_ctgov_parsing_and_counters(self):
        resp = MagicMock(status_code=200)
        resp.json.return_value = {"studies": [self.study("NCT1", ["PHASE2"]), self.study("NCT2", ["NA"])]}
        with patch.object(A.requests, "get", return_value=resp):
            df = A.fetch_us_data(D1, D2)
        self.assertEqual(len(df), 1)
        r = df.iloc[0]
        self.assertEqual((r.Trial_ID, r.Enrollment, r.Allocation, r.InterventionModel, r.PrimaryOutcome), ("NCT1", 120, "RANDOMIZED", "PARALLEL", "rPFS; OS"))
        self.assertEqual(df.attrs["qa"], {"seen": 2, "no_phase": 1, "no_date": 0, "out_period": 0})

    def test_retry_on_429_but_not_on_400(self):
        ok = MagicMock(status_code=200, raise_for_status=lambda: None)
        with patch.object(A.requests, "get", side_effect=[MagicMock(status_code=429), ok]) as g, patch.object(A.time, "sleep"):
            A._get_with_retry("u", {})
            self.assertEqual(g.call_count, 2)
        bad = MagicMock(status_code=400)
        bad.raise_for_status.side_effect = requests.exceptions.HTTPError(response=bad)
        with patch.object(A.requests, "get", return_value=bad) as g, patch.object(A.time, "sleep"):
            with self.assertRaises(requests.exceptions.HTTPError):
                A._get_with_retry("u", {})
            self.assertEqual(g.call_count, 1)

    def test_japan_failure_returns_empty_frame_with_error(self):
        with patch.object(A, "_pipeworx", side_effect=RuntimeError("403")):
            df = A.fetch_japan_data(D1, D2)
        self.assertTrue(df.empty)
        self.assertIn("403", df.attrs["error"])

    def test_chictr_manual_file_counters_and_priority(self):
        csv = ("Registration number,Study stage,Interventions,Study execute time,Recruiting status,Condition,Registration date\n"
               "ChiCTR1,Phase 2,Experimental: LNC-1001,From 2026-03-01 To 2028-03-01,Recruiting,Prostate cancer,2026-02-10\n"
               "ChiCTR2,Phase 3,Niraparib,From 2020-01-01 To 2021-01-01,Completed,Prostate cancer,2019-12-01\n"
               "ChiCTR3,Not applicable,Surgery,From 2026-04-01 To 2027-04-01,Recruiting,Prostate cancer,2026-03-01\n")
        df = A.fetch_chictr_csv(io.StringIO(csv), D1, D2)
        self.assertEqual(df.Drug_Name.tolist(), ["LNC-1001"])
        self.assertEqual(df.attrs["qa"], {"seen": 3, "no_phase": 1, "no_date": 0, "out_period": 1})
        self.assertTrue(A.fetch_chictr_csv(None).attrs["error"])


class TestCacheAndSnapshots(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        p = patch.object(A, "DB_PATH", os.path.join(self.tmp, "t.db"))
        p.start()
        self.addCleanup(p.stop)
        A.init_db()

    def test_cache_hit_and_disease_separation(self):
        calls = []

        def fetch(s, e):
            calls.append(1)
            df = frame(row())
            df.attrs["qa"] = {"seen": 5, "no_phase": 2, "no_date": 0, "out_period": 1}
            return df
        demo = lambda s, e: A.demo_us_data(s, e)
        A.get_country_data("США", fetch, demo, D1, D2)
        df, note, _ = A.get_country_data("США", fetch, demo, D1, D2)
        self.assertEqual(len(calls), 1)
        self.assertIn("из кэша", note)
        self.assertEqual(df.attrs["qa"]["seen"], 5)                  # счётчики QA сохраняются в кэше
        A.get_country_data("США", fetch, demo, D1, D2, None, True, "breast_cancer")
        self.assertEqual(len(calls), 2)                              # другое заболевание не берёт чужой кэш

    def test_demo_and_user_files_are_not_cached(self):
        failing = lambda s, e: A._empty("нет сети")
        df, note, is_demo = A.get_country_data("США", failing, A.demo_us_data, D1, D2)
        self.assertTrue(is_demo and df.is_demo.all())
        with A.db() as c:
            self.assertEqual(c.execute("select count(*) from fetch_log").fetchone()[0], 0)

        def user_file(s, e):
            out = frame(row("Китай", "C1", "LNC-1001"))
            out.attrs["no_cache"] = True
            return out
        A.get_country_data("Китай", user_file, A.demo_china_data, D1, D2)
        with A.db() as c:
            self.assertEqual(c.execute("select count(*) from trials").fetchone()[0], 0)

    def test_old_database_is_migrated(self):
        old = os.path.join(self.tmp, "old.db")
        import sqlite3
        con = sqlite3.connect(old)
        con.execute("CREATE TABLE trials (Country TEXT, Trial_ID TEXT, Drug_Name TEXT, Sponsor TEXT, Phase_Label TEXT, Phase_Num INTEGER, Status TEXT, "
                    "Start_Date TEXT, Posted_Date TEXT, URL TEXT, Source TEXT, is_demo INTEGER DEFAULT 0, Period_Start TEXT, Period_End TEXT, Fetched_At TEXT)")
        con.execute("CREATE TABLE fetch_log (Country TEXT, Period_Start TEXT, Period_End TEXT, Fetched_At TEXT, Source TEXT, Rows INTEGER, "
                    "PRIMARY KEY (Country, Period_Start, Period_End))")
        con.execute("INSERT INTO fetch_log VALUES ('Япония','2026-01-01','2026-11-26','x','jrct',0)")
        con.commit()
        con.close()
        with patch.object(A, "DB_PATH", old):
            A.init_db()
            with A.db() as c:
                cols = [r[1] for r in c.execute("PRAGMA table_info(trials)")]
                self.assertTrue({"Disease", "Enrollment", "PrimaryOutcome"} <= set(cols))
                self.assertEqual(c.execute("select Country from fetch_log").fetchone()[0], "Япония|prostate_cancer")

    def _res(self, raw):
        return {"raw": raw, "ranked": A.rank_molecules(A.deduplicate_molecules(raw)), "disease": "prostate_cancer"}

    def test_snapshot_roundtrip_and_diff(self):
        r1 = self._res(frame(row(tid="N1", drug="Olaparib", status="RECRUITING", phase_num=2, phase_label="II"),
                             row(tid="N2", drug="Niraparib", status="RECRUITING"), row(tid="N3", drug="Capivasertib", phase_num=1, phase_label="I")))
        r2 = self._res(frame(row(tid="N1", drug="Olaparib", status="RECRUITING", phase_num=3, phase_label="III"),
                             row("Китай", "C1", "Olaparib", status="RECRUITING", phase_num=2),
                             row(tid="N2", drug="Niraparib", status="TERMINATED"), row(tid="N9", drug="Pamiparib")))
        s1, s2 = A.save_snapshot(r1, D1, D2, True), A.save_snapshot(r2, D1, D2, True)
        self.assertEqual(len(A.list_snapshots()), 2)
        self.assertEqual(len(A.load_snapshot(s1)), 3)
        table, summ = A.diff_slices(A.load_snapshot(s1), A.load_snapshot(s2))
        self.assertEqual((summ["new"], summ["dropped"], summ["phase_up"], summ["stopped"]), (1, 1, 1, 1))
        by_name = table.set_index("Молекула")
        self.assertIn("Рост фазы (II → III)", by_name.loc["Olaparib", "События"])
        self.assertIn("Новая страна: Китай", by_name.loc["Olaparib", "События"])
        self.assertIn("Остановка КИ", by_name.loc["Niraparib", "События"])
        self.assertIn("Новая молекула", by_name.loc["Pamiparib", "События"])
        self.assertIn("Нет в срезе 2", by_name.loc["Capivasertib", "События"])
        self.assertLess(by_name.loc["Niraparib", "Δ Рейтинга"], 0)    # остановка снижает рейтинг
        self.assertNotEqual(by_name.loc["Olaparib", "Δ Рейтинга"], 0)

    def test_identical_slices_have_no_changes(self):
        r = self._res(frame(row(tid="N1", drug="Olaparib"), row(tid="N2", drug="Niraparib")))
        a, b = A.save_snapshot(r, D1, D2, True), A.save_snapshot(r, D1, D2, True)
        table, summ = A.diff_slices(A.load_snapshot(a), A.load_snapshot(b))
        self.assertEqual(summ["unchanged"], 2)
        self.assertTrue((table["События"] == "без изменений").all())


# ───────────────────────── v3.2: UI-хелперы, DOCX/PDF, РМЖ, правило «Недостаточно данных» ─────────────────────────
def _demo_models(n=3):
    raw = pd.concat([A.demo_us_data(D1, D2), A.demo_japan_data(D1, D2), A.demo_china_data(D1, D2)], ignore_index=True)
    ranked = A.rank_molecules(A.deduplicate_molecules(raw))
    return ranked, [(m, A._default_model_params(m, "prostate_cancer")) for m in ranked.head(n).to_dict("records")]


def _docx_text(data):
    from docx import Document
    return "\n".join(p.text for p in Document(io.BytesIO(data)).paragraphs)


class TestDossierDocx(unittest.TestCase):
    def test_dossier_docx_generates(self):
        _, models = _demo_models(1)
        data = A.build_dossier_docx(*models[0], "prostate_cancer")
        self.assertTrue(data.startswith(b"PK"))                        # docx — это zip
        text = _docx_text(data)
        for block in ("1. Когорта пациентов", "2. Препарат и схема", "3. Клинические доказательства", "4. Годовая потребность в РФ",
                      "5. Продуктовая гипотеза", "Чего мы не знаем", "Источники"):
            self.assertIn(block, text)

    def test_dossier_docx_demo_warning(self):
        m, p = _demo_models(1)[1][0]
        self.assertTrue(m["Has_Demo"])
        self.assertIn("ДЕМО-ДАННЫЕ", _docx_text(A.build_dossier_docx(m, p, "prostate_cancer")))
        real = A.rank_molecules(A.deduplicate_molecules(frame(row(tid="N1", drug="Olaparib"), row(tid="N2", drug="Olaparib")))).iloc[0].to_dict()
        self.assertNotIn("ДЕМО-ДАННЫЕ", _docx_text(A.build_dossier_docx(real, A._default_model_params(real, "prostate_cancer"), "prostate_cancer")))

    def test_dossier_docx_uses_slider_parameters_not_defaults(self):
        m, p = _demo_models(1)[1][0]
        p = dict(p, price=123_456, mcrpc=0.10)
        text = _docx_text(A.build_dossier_docx(m, p, "prostate_cancer"))
        self.assertIn("123 456", text)
        self.assertIn(A.fmt(A.revenue_model(p)["Revenue"]), text)
        self.assertIn("10.0%", text)


class TestExecutiveSummary(unittest.TestCase):
    @unittest.skipIf(A._find_cyrillic_font() is None, "в системе нет шрифта с кириллицей")
    def test_executive_summary_pdf(self):
        ranked, models = _demo_models(3)
        data = A.build_executive_summary(models, ranked, "prostate_cancer", (D1, D2))
        self.assertTrue(data.startswith(b"%PDF"))
        self.assertIn(b"/FontFile2", data)                             # шрифт с кириллицей встроен

    def test_no_cyrillic_font_means_no_pdf_instead_of_garbage(self):
        ranked, models = _demo_models(1)
        with patch.object(A, "_find_cyrillic_font", return_value=None):
            self.assertIsNone(A.build_executive_summary(models, ranked, "prostate_cancer", (D1, D2)))


class TestBreastPilot(unittest.TestCase):
    def test_breast_cancer_queries_and_block(self):
        cfg = A.DISEASE_CONFIG["breast_cancer"]
        self.assertEqual((cfg["query_en"], cfg["query_cn"], cfg["icd10"]), ("breast cancer", "乳腺癌", "C50"))
        self.assertIsNone(cfg["rf_population"])                       # воронка заблокирована, пока не заполнена популяция

    def test_trastuzumab_synonyms(self):
        self.assertEqual(A.normalize_name("Herceptin"), A.normalize_name("Trastuzumab"))
        self.assertEqual(A.normalize_name("Enhertu"), A.normalize_name("Trastuzumab deruxtecan"))
        self.assertEqual(A.normalize_name("曲妥珠单抗"), "trastuzumab")

    def test_novel_adc_is_not_excluded_as_standard_therapy(self):
        std = lambda n: any(w in A.normalize_name(n) for w in A.STANDARD)
        self.assertFalse(std("Trastuzumab deruxtecan"))
        self.assertFalse(std("Kadcyla"))
        self.assertTrue(std("Paclitaxel"))
        self.assertTrue(std("Docetaxel"))

    def test_demo_breast_data_labels_country_and_flags_demo(self):
        for country in ("США", "Япония", "Китай"):
            df = A.demo_breast_data(D1, D2, country)
            self.assertTrue((df.Country == country).all())
            self.assertTrue(df.is_demo.all())
            self.assertTrue(df.Trial_ID.str.startswith("DEMO-").all())

    def test_breast_pipeline_falls_back_to_breast_demo_only(self):
        tmp = tempfile.mkdtemp()
        with patch.object(A, "DB_PATH", os.path.join(tmp, "b.db")), patch.object(A, "_ctgov_query", side_effect=RuntimeError("нет сети")), \
                patch.object(A, "_pipeworx", side_effect=RuntimeError("нет сети")):
            A.init_db()
            res = A.run_pipeline(D1, D2, True, None, None, "breast_cancer")
        self.assertEqual(res["disease"], "breast_cancer")
        names = set(res["ranked"].Molecule)
        self.assertIn("Trastuzumab deruxtecan", names)                # новый ADC не отфильтрован как стандартная терапия
        self.assertNotIn("Olaparib", names)                           # демо РПЖ не просачивается в РМЖ
        self.assertTrue(res["raw"].is_demo.all())


class TestInsufficientData(unittest.TestCase):
    """«Недостаточно данных» — только если ВСЕ данные демо и рейтинг < 5."""
    LOW = dict(country="Китай", status="NOT_YET_RECRUITING", phase_num=1, phase_label="I")   # рейтинг 3: фаза I +1, география +1, класс +1

    def rank(self, raw):
        return A.rank_molecules(A.deduplicate_molecules(raw)).iloc[0].to_dict()

    def test_all_demo_and_low_rating_gives_insufficient(self):
        m = self.rank(frame(row(tid="D1", drug="MK-5684", demo=True, **self.LOW)))
        self.assertLess(m["Rating"], 5)
        self.assertTrue(m["All_Demo"] and m["Has_Demo"])
        act, reason, *_ = A.recommend(m)
        self.assertIn("Недостаточно данных", act)
        self.assertIn("все данные демо", reason)

    def test_rating_5_or_more_suppresses_the_rule(self):
        m = self.rank(frame(row(tid="D1", drug="Olaparib", demo=True), row(tid="D2", drug="Olaparib", demo=True)))
        self.assertGreaterEqual(m["Rating"], 5)
        self.assertTrue(m["All_Demo"])                                 # данные целиком демо, но рейтинг высокий — правило молчит
        self.assertNotIn("Недостаточно данных", A.recommend(m)[0])

    def test_real_us_data_beats_demo_from_other_countries(self):
        m = self.rank(frame(row("США", "N1", "MK-5684", phase_num=1, phase_label="I", status="NOT_YET_RECRUITING"),
                            row(tid="D1", drug="MK-5684", demo=True, **self.LOW)))   # LOW уже задаёт страну (Китай)
        self.assertTrue(m["Has_Demo"])
        self.assertFalse(m["All_Demo"])                                # есть реальная запись из США
        self.assertNotIn("Недостаточно данных", A.recommend(m)[0])

    def test_single_real_trial_is_not_insufficient(self):
        m = self.rank(frame(row(tid="N1", drug="Olaparib")))
        self.assertEqual(m["Trials_Count"], 1)
        self.assertNotIn("Недостаточно данных", A.recommend(m)[0])

    def test_record_without_all_demo_key_falls_back_to_has_demo(self):
        m = self.rank(frame(row(tid="D1", drug="MK-5684", demo=True, **self.LOW)))
        del m["All_Demo"]
        self.assertIn("Недостаточно данных", A.recommend(m)[0])

    def test_all_stopped_is_still_lowered_priority(self):
        m = self.rank(frame(row(tid="N1", status="TERMINATED"), row(tid="N2", status="WITHDRAWN")))
        self.assertIn("Снизить приоритет", A.recommend(m)[0])


class TestStandardTherapyList(unittest.TestCase):
    def test_old_chemotherapies_are_standard(self):
        std = lambda n: any(w in A.normalize_name(n) for w in A.STANDARD)
        for name in ["Fludarabine", "Cyclophosphamide", "Doxorubicin", "Cisplatin", "Carboplatin", "Etoposide",
                     "Pegylated liposomal doxorubicin", "Etoposide phosphate"]:
            self.assertTrue(std(name), name)

    def test_no_duplicates_in_list_and_novel_drugs_not_hit(self):
        self.assertEqual(len(A.STANDARD), len(set(A.STANDARD)))
        for name in ["Olaparib", "Lu-177-PSMA-617", "Trastuzumab deruxtecan", "Sacituzumab govitecan", "MK-5684", "SHR-3680"]:
            self.assertFalse(any(w in A.normalize_name(name) for w in A.STANDARD), name)

    def test_old_chemo_is_filtered_out_of_the_pipeline_by_default(self):
        tmp = tempfile.mkdtemp()
        us = frame(row(tid="N1", drug="Carboplatin"), row(tid="N2", drug="Etoposide"), row(tid="N3", drug="Fludarabine"),
                   row(tid="N4", drug="MK-5684"), row(tid="N5", drug="MK-5684"))
        with patch.object(A, "DB_PATH", os.path.join(tmp, "s.db")), patch.object(A, "_pipeworx", side_effect=RuntimeError("x")), \
                patch.object(A, "_ctgov_query", side_effect=lambda s_, e_, d_, country, *a, **k: us if country == "США" else (_ for _ in ()).throw(RuntimeError("x"))):
            A.init_db()
            kept = set(A.run_pipeline(D1, D2, True, None, None, "prostate_cancer")["ranked"].Molecule)
            self.assertIn("MK-5684", kept)
            self.assertFalse(kept & {"Carboplatin", "Etoposide", "Fludarabine"})
            A_all = set(A.run_pipeline(D1, D2, False, None, None, "prostate_cancer")["ranked"].Molecule)
            self.assertTrue({"Carboplatin", "Etoposide", "Fludarabine"} <= A_all)    # без фильтра они видны


class TestUiHelpers(unittest.TestCase):
    @staticmethod
    def texts(mock_st):
        return " ".join(str(c.args[0]) for n in ("warning", "error", "info", "caption") for c in getattr(mock_st, n).call_args_list)

    def test_rating_badge_colors(self):
        self.assertIn("🟢", A._rating_badge(9))
        self.assertIn("🟡", A._rating_badge(6))
        self.assertIn("🔴", A._rating_badge(3))
        self.assertIn("🟢", A._rating_badge(8))
        self.assertIn("🟡", A._rating_badge(5))

    def test_transparency_badges_for_radiopharm(self):
        ranked, _ = _demo_models(1)
        m = ranked[ranked.Mol_Key == "lu177psma617"].iloc[0].to_dict()
        with patch.object(A, "st") as st:
            A._render_transparency_badges(m)
            t = self.texts(st)
        self.assertIn("Радиофармацевтика", t)
        self.assertIn("локальное производство", t)
        self.assertIn("Уже одобрена", t)
        st.error.assert_called_once()                                  # у демо-молекулы — красная плашка

    def test_transparency_badges_real_molecule_has_source_line(self):
        m = A.rank_molecules(A.deduplicate_molecules(frame(row(tid="N1", drug="MK-5684"), row(tid="N2", drug="MK-5684")))).iloc[0].to_dict()
        with patch.object(A, "st") as st:
            A._render_transparency_badges(m)
            t = self.texts(st)
        self.assertIn("реальные данные из реестров", t)
        st.error.assert_not_called()

    def test_comparison_table(self):
        ranked, _ = _demo_models(1)
        names = ranked.Molecule.tolist()[:3]
        with patch.object(A, "st") as st:
            st.multiselect.return_value = names
            A._render_comparison(ranked, "prostate_cancer")
        table = st.dataframe.call_args.args[0]
        self.assertEqual(table.shape[0], 3)
        self.assertEqual(list(table.index), names)
        self.assertIn("Барьер входа", table.columns)
        for name in names:                                             # колонка — строка с пояснением, а не голое число
            self.assertRegex(table.loc[name, "Барьер входа"], r"^[−0-9]+ \(.+\)$")

    def test_barrier_label_is_explained(self):
        self.assertEqual(A._barrier_label("Малые молекулы (прочее)"), "0 (малая молекула)")
        self.assertEqual(A._barrier_label("PARP-ингибитор"), "0 (малая молекула)")
        self.assertEqual(A._barrier_label("Радиофармацевтика"), "−2 (радиофармацевтика: изотоп, ядерная медицина)")
        self.assertEqual(A._barrier_label("Клеточная терапия"), "−2 (клеточная терапия: GMP, аферез)")
        self.assertEqual(A._barrier_label("Моноклональные антитела"), "−1 (антитела)")
        self.assertEqual(A._barrier_label("ADC (антитело-лекарственный конъюгат)"), "−1 (ADC)")

    def test_comparison_needs_two_molecules(self):
        ranked, _ = _demo_models(1)
        with patch.object(A, "st") as st:
            st.multiselect.return_value = ranked.Molecule.tolist()[:1]
            A._render_comparison(ranked, "prostate_cancer")
        st.dataframe.assert_not_called()

    def test_default_model_params_match_cohort_spec(self):
        m = {"Class": "PARP-ингибитор"}
        p = A._default_model_params(m, "prostate_cancer")
        self.assertAlmostEqual(p["target"], 0.1928)
        self.assertEqual((p["pop"], p["mcrpc"]), (344_000, 0.05))


class TestSourceCompatibility(unittest.TestCase):
    @unittest.skipIf(sys.version_info < (3, 12), "сканер использует токенайзер Python 3.12")
    def test_no_fstring_reuses_its_own_quote_char(self):
        """Такие f-строки — SyntaxError в Python 3.10–3.11 (поддерживаются только с 3.12)."""
        import tokenize
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.py")
        stack, bad = [], []
        with open(path, encoding="utf-8") as fh:
            for t in tokenize.generate_tokens(fh.readline):
                if t.type == tokenize.FSTRING_START:
                    stack.append(t.string[-1])
                elif t.type == tokenize.FSTRING_END:
                    stack.pop()
                elif t.type == tokenize.STRING and stack and t.string.lstrip("rbuRBU")[0] == stack[-1] and not t.string.startswith(('"""', "\'\'\'")):
                    bad.append(t.start[0])
        self.assertEqual(bad, [])


# ───────────────────────── Итерация 1: визуальный слой (ui/), навигация, таблица выпуска ─────────────────────────
from ui import components as C  # noqa: E402
from ui import compat as K  # noqa: E402
from ui import theme as T  # noqa: E402


class TestUiComponents(unittest.TestCase):
    def test_status_badge_kinds_and_unknown_kind(self):
        for kind, fg in (("success", "#2E7D32"), ("danger", "#C62828"), ("info", "#1565C0")):
            self.assertIn(f"color:{fg}", C.status_badge_html("текст", kind))
        self.assertEqual(C.status_badge_html("x", "нет-такого"), C.status_badge_html("x", "neutral"))
        self.assertNotRegex(C.status_badge_html("демо", "warning"), r"[\U0001F300-\U0001FAFF]")   # без эмодзи

    def test_rating_badge_thresholds(self):
        self.assertEqual([C.rating_kind(r) for r in (10, 8, 7, 5, 4, 1)], ["success", "success", "warning", "warning", "danger", "danger"])
        self.assertIn("9/10", C.rating_badge_html(9))
        self.assertEqual(C.rating_kind(None), "neutral")
        self.assertIn("—", C.rating_badge_html("n/a"))

    def test_class_pill_short_names_and_white_text(self):
        for name, short in (("PARP-ингибитор", "PARP"), ("Радиофармацевтика", "Радиофарма"), ("ADC (антитело-лекарственный конъюгат)", "ADC"),
                            ("Клеточная терапия", "Клеточная терапия"), ("Моноклональные антитела", "mAb"), ("Малые молекулы (прочее)", "Малые молекулы")):
            html = C.class_pill_html(name)
            self.assertIn(f">{short}<", html)
            self.assertIn("color:#FFFFFF", html)
            self.assertEqual(C.class_short(name), short)
        self.assertEqual(C.class_short("Новый класс"), "Новый класс")

    def test_kpi_card_delta_colors(self):
        self.assertIn(C.COLORS["success"], C.kpi_card_html("Метрика", "10", delta="+5"))
        self.assertIn(C.COLORS["danger"], C.kpi_card_html("Метрика", "10", delta="−3"))
        self.assertIn(C.COLORS["danger"], C.kpi_card_html("Метрика", "10", delta=-2))
        self.assertIn(C.COLORS["muted"], C.kpi_card_html("Метрика", "10", delta=0))
        self.assertNotIn("rx-kpi-delta", C.kpi_card_html("Метрика", "10"))

    def test_dynamic_text_is_escaped(self):
        evil = "<script>alert(1)</script>"
        for html in (C.kpi_card_html(evil, evil, delta=evil, icon=evil), C.status_badge_html(evil), C.class_pill_html(evil),
                     C.section_header_html(evil, evil), C.empty_state_html(evil, evil, evil)):
            self.assertNotIn("<script>", html)
            self.assertIn("&lt;script&gt;", html)

    def test_html_is_single_line(self):
        for html in (C.kpi_card_html("a", "b", "+1", "i"), C.section_header_html("t", "s"), C.empty_state_html("t", "x")):
            self.assertNotIn("\n", html)       # Markdown может принять отступы/переносы за блок кода

    def test_render_functions_use_unsafe_html(self):
        with patch.object(C, "st") as st:
            C.kpi_card("a", "1")
            C.status_badge("b", "info")
            C.rating_badge(6)
            C.class_pill("PARP-ингибитор")
            C.section_header("t", "s")
            C.empty_state("t", "x")
        self.assertEqual(st.markdown.call_count, 6)
        self.assertTrue(all(c.kwargs.get("unsafe_allow_html") for c in st.markdown.call_args_list))


class TestUiCompat(unittest.TestCase):
    def test_wide_kwargs_by_signature(self):
        old = lambda data, use_container_width=False: None
        new = lambda data, width="content": None
        none = lambda data: None
        self.assertEqual(K.wide_kwargs(old), {"use_container_width": True})
        self.assertEqual(K.wide_kwargs(new), {"width": "stretch"})
        self.assertEqual(K.wide_kwargs(none), {})
        self.assertEqual(K.wide_kwargs(lambda d, use_container_width=False, width=None: None), {"use_container_width": True})

    def test_accepts(self):
        self.assertTrue(K.accepts(lambda a, icon=None: None, "icon"))
        self.assertFalse(K.accepts(lambda a: None, "icon"))
        self.assertFalse(K.accepts(None, "icon"))

    def test_feature_detection(self):
        full, bare = MagicMock(), MagicMock()
        for name in ("navigation", "segmented_control"):
            delattr(bare, name)
        delattr(bare, "Page")
        with patch.object(K, "st", full):
            self.assertTrue(K.supports_navigation() and K.supports_segmented_control())
        with patch.object(K, "st", bare):
            self.assertFalse(K.supports_navigation() or K.supports_segmented_control())

    def test_bordered_container_fallback(self):
        st = MagicMock()
        st.container.side_effect = [TypeError("border"), "plain"]
        with patch.object(K, "st", st):
            self.assertEqual(K.bordered_container(), "plain")


class TestTheme(unittest.TestCase):
    def test_css_has_required_rules(self):
        css = T.CSS
        self.assertTrue(css.lstrip().startswith("@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700"))
        for needle in ("#MainMenu", "footer", "max-width: 1400px", "border-radius: 12px", "box-shadow: 0 1px 3px rgba(0,0,0,0.06)",
                       "padding: 16px", "font-size: 24px", "font-size: 12px", "font-size: 28px", "font-size: 22px", "font-size: 18px",
                       "::-webkit-scrollbar", "height: 3px", "#1A3A6B"):
            self.assertIn(needle, css, needle)

    def test_header_is_kept_so_sidebar_can_be_reopened(self):
        self.assertIn('header[data-testid="stHeader"] { background: transparent; }', T.CSS)
        self.assertNotRegex(T.CSS, r"header\s*\{[^}]*display\s*:\s*none")

    def test_font_not_forced_on_spans_that_carry_icons(self):
        import re
        head = re.sub(r"/\*.*?\*/", "", T.CSS.split("/* ── служебные")[0], flags=re.S)   # без комментариев
        self.assertNotRegex(head, r"\bspan\b")
        self.assertNotIn('[class*="st-"]', head)

    def test_inject_calls_markdown_with_style(self):
        with patch.object(T, "st") as st:
            T.inject_custom_css()
        html = st.markdown.call_args.args[0]
        self.assertTrue(html.startswith("<style>") and html.endswith("</style>"))
        self.assertTrue(st.markdown.call_args.kwargs["unsafe_allow_html"])

    def test_config_toml_matches_spec(self):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".streamlit", "config.toml")
        with open(path, encoding="utf-8") as fh:
            kv = dict((k.strip(), v.strip().strip('"')) for k, v in (ln.split("=", 1) for ln in fh if "=" in ln))
        self.assertEqual(kv, {"base": "light", "primaryColor": "#1A3A6B", "backgroundColor": "#F7F8FA", "secondaryBackgroundColor": "#FFFFFF",
                              "textColor": "#1F2937", "font": "sans serif"})


def _mixed_ranked():
    """Три молекулы: Olaparib — США реально + Япония демо (частично), Niraparib — реально, MK-5684 — только демо."""
    raw = frame(row("США", "N1", "Olaparib"), row("Япония", "D1", "Olaparib", demo=True), row("США", "N2", "Niraparib"),
                row("США", "N3", "Niraparib"), row("Китай", "D2", "MK-5684", demo=True))
    return A.rank_molecules(A.deduplicate_molecules(raw))


class TestOutputTable(unittest.TestCase):
    def test_filter_modes(self):
        r = _mixed_ranked()
        self.assertEqual(sorted(A._filter_ranked(r, "Все").Molecule), ["MK-5684", "Niraparib", "Olaparib"])
        self.assertEqual(list(A._filter_ranked(r, "Только реальные").Molecule), ["Niraparib"])       # без единой демо-записи
        self.assertEqual(list(A._filter_ranked(r, "Только демо").Molecule), ["MK-5684"])            # целиком демо; «частично» — только в «Все»

    def test_search_by_name_and_alias_case_insensitive(self):
        r = A.rank_molecules(A.deduplicate_molecules(frame(row("США", "N1", "Lu-177-PSMA-617"), row("Китай", "C1", "LNC-1001"), row("США", "N2", "Niraparib"))))
        self.assertEqual(list(A._filter_ranked(r, "Все", "lnc").Molecule), ["Lu-177-PSMA-617"])    # поиск и по алиасам
        self.assertEqual(list(A._filter_ranked(r, "Все", "  NIRA ").Molecule), ["Niraparib"])
        self.assertTrue(A._filter_ranked(r, "Все", "нет такого").empty)
        self.assertEqual(len(A._filter_ranked(r, "Все", "")), 2)

    def test_filter_on_empty_frame_does_not_crash(self):
        r = _mixed_ranked()
        self.assertTrue(A._filter_ranked(A._filter_ranked(r, "Только демо"), "Все", "olaparib").empty)

    def test_old_session_without_all_demo_column_still_works(self):
        r = _mixed_ranked().drop(columns=["All_Demo"])
        self.assertEqual(sorted(A._filter_ranked(r, "Только демо").Molecule), ["MK-5684", "Olaparib"])   # без All_Demо = любая демо-строка
        self.assertEqual(len(A._output_view(r)), 3)

    def test_view_columns_have_no_emoji_and_numeric_rating(self):
        view = A._output_view(_mixed_ranked())
        self.assertEqual(list(view.columns), ["Рейтинг", "Молекула", "Класс", "Фаза", "Страны", "ЖНВЛП", "Рекомендация", "Демо"])
        self.assertTrue(pd.api.types.is_integer_dtype(view["Рейтинг"]))
        self.assertEqual(dict(zip(view["Молекула"], view["Демо"])), {"Olaparib": "частично", "Niraparib": "—", "MK-5684": "демо"})
        text = " ".join(map(str, view.values.ravel()))
        self.assertNotRegex(text, r"[\U0001F300-\U0001FAFF]")
        self.assertIn("США · Япония", dict(zip(view["Молекула"], view["Страны"]))["Olaparib"])

    def _render(self, mode="Все", query="", segmented=True):
        st = MagicMock()
        st.columns.side_effect = lambda spec: [MagicMock() for _ in range(spec if isinstance(spec, int) else len(spec))]
        st.segmented_control.return_value = mode
        st.radio.return_value = mode
        st.text_input.return_value = query
        st.column_config.ProgressColumn.side_effect = lambda *a, **k: ("progress", a, k)
        st.column_config.TextColumn.side_effect = lambda *a, **k: ("text", a, k)
        if not segmented:
            del st.segmented_control
        with patch.object(A, "st", st), patch.object(K, "st", st), patch.object(C, "st", st), patch.object(A, "_render_comparison"):
            A._render_output_table(_mixed_ranked(), "prostate_cancer")
        return st

    def test_dataframe_config(self):
        st = self._render()
        main_call = st.dataframe.call_args_list[0]          # первый вызов — основная таблица; следующий — «Все молекулы» в экспандере
        view, kw = main_call.args[0], main_call.kwargs
        self.assertEqual(len(view), 3)
        self.assertTrue(kw["hide_index"])
        cfg = kw["column_config"]
        self.assertEqual(cfg["Рейтинг"], ("progress", ("Рейтинг",), {"min_value": 1, "max_value": 10, "format": "%d/10"}))
        self.assertEqual(cfg["Фаза"][2]["width"], "small")
        self.assertEqual(cfg["Рекомендация"][2]["width"], "large")
        self.assertEqual(cfg["Демо"][2]["width"], "small")

    def test_empty_result_shows_empty_state(self):
        st = self._render(query="нет такой молекулы")
        html = " ".join(str(c.args[0]) for c in st.markdown.call_args_list)
        self.assertIn("Ничего не найдено", html)
        self.assertIn("Измените фильтр или период", html)

    def test_radio_fallback_when_no_segmented_control(self):
        st = self._render(segmented=False)
        st.radio.assert_called_once()
        self.assertTrue(st.radio.call_args.kwargs["horizontal"])
        self.assertEqual(st.radio.call_args.args[1], A.OUTPUT_FILTERS)


class TestMainLayout(unittest.TestCase):
    """main(): навигация st.navigation при поддержке, иначе st.tabs; сайдбар; бейдж статуса загрузки."""

    def setUp(self):
        tmp = tempfile.mkdtemp()
        p = patch.object(A, "DB_PATH", os.path.join(tmp, "m.db"))
        p.start()
        self.addCleanup(p.stop)

    def fake(self, navigation=True, results=None, run=False):
        st = MagicMock()
        st.session_state = dict(results or {})
        st.selectbox.return_value = "prostate_cancer"
        st.date_input.side_effect = lambda label, value=None: value
        st.checkbox.return_value = True
        st.file_uploader.return_value = None
        st.button.return_value = run
        st.tabs.return_value = [MagicMock(), MagicMock()]
        if not navigation:
            for name in ("navigation", "Page"):
                delattr(st, name)
        return st

    def run_main(self, st, **patches):
        stack = [patch.object(m, "st", st) for m in (A, K, C, T)] + [patch.object(A, "render_radar"), patch.object(A, "render_dynamics")]
        for p in stack:
            p.start()
            self.addCleanup(p.stop)
        A.main()

    def test_navigation_when_supported(self):
        st = self.fake(navigation=True)
        self.run_main(st)
        titles = [c.kwargs["title"] for c in st.Page.call_args_list]
        self.assertEqual(titles, ["Радар молекул", "Динамика между срезами"])
        self.assertTrue(st.Page.call_args_list[0].kwargs["default"])
        self.assertEqual([c.args[0] for c in st.Page.call_args_list], [A._page_radar, A._page_dynamics])
        st.navigation.return_value.run.assert_called_once()
        st.tabs.assert_not_called()

    def test_tabs_fallback_when_navigation_missing(self):
        st = self.fake(navigation=False)
        self.run_main(st)
        st.tabs.assert_called_once_with(["Радар молекул", "Динамика между срезами"])
        A.render_radar.assert_called_once()
        A.render_dynamics.assert_called_once()

    def test_css_injected_and_sidebar_layout(self):
        st = self.fake()
        self.run_main(st)
        html = [str(c.args[0]) for c in st.markdown.call_args_list]
        self.assertTrue(any(h.startswith("<style>") and "Inter" in h for h in html))
        self.assertTrue(any("rx-brand" in h and "Изварино Фарма" in h for h in html))
        st.container.assert_called_with(border=True)
        run_btn = [c for c in st.button.call_args_list if c.args and c.args[0] == "Сформировать радар"][0]
        self.assertEqual(run_btn.kwargs["type"], "primary")

    def test_load_status_badge_after_run(self):
        raw = pd.concat([A.demo_us_data(D1, D2)], ignore_index=True)
        res = {"raw": raw, "ranked": A.rank_molecules(A.deduplicate_molecules(raw)), "disease": "prostate_cancer",
               "notes": [("США", "демо", True), ("Япония", "ok", False)]}
        st = self.fake(run=True)
        with patch.object(A, "run_pipeline", return_value=res):
            self.run_main(st)
        self.assertEqual(st.session_state["radar"], res)
        self.assertRegex(st.session_state["radar_loaded_at"], r"^\d\d\.\d\d\.\d{4} \d\d:\d\d$")
        html = " ".join(str(c.args[0]) for c in st.markdown.call_args_list)
        self.assertIn("Есть демо: США", html)

    def test_status_badge_without_data_and_with_real_data(self):
        st = self.fake()
        with patch.object(A, "st", st), patch.object(C, "st", st):
            A._render_load_status()
        self.assertIn("Данные не загружены", " ".join(str(c.args[0]) for c in st.markdown.call_args_list))
        raw = frame(row("США", "N1", "Olaparib"))
        st2 = self.fake(results={"radar": {"raw": raw, "notes": [("США", "ok", False)]}, "radar_loaded_at": "02.12.2026 10:00"})
        with patch.object(A, "st", st2), patch.object(C, "st", st2):
            A._render_load_status()
        self.assertIn("Реальные данные", " ".join(str(c.args[0]) for c in st2.markdown.call_args_list))
        self.assertIn("02.12.2026 10:00", str(st2.caption.call_args.args[0]))
        self.assertIn("ctgov", str(st2.caption.call_args.args[0]))

    def test_empty_state_on_first_open(self):
        st = self.fake()
        with patch.object(A, "st", st), patch.object(C, "st", st):
            A.render_radar()
        self.assertIn("Радар ещё не запускался", " ".join(str(c.args[0]) for c in st.markdown.call_args_list))

    def test_radar_page_shows_kpi_cards_not_raw_metrics(self):
        raw = pd.concat([A.demo_us_data(D1, D2), A.demo_japan_data(D1, D2)], ignore_index=True)
        ranked = A.rank_molecules(A.deduplicate_molecules(raw))
        st = self.fake(results={"radar": {"raw": raw, "ranked": ranked, "disease": "prostate_cancer", "qa": None,
                                          "notes": [("США", "демо", True), ("Япония", "демо", True)]}})
        st.columns.side_effect = lambda spec: [MagicMock() for _ in range(spec if isinstance(spec, int) else len(spec))]
        st.tabs.return_value = [MagicMock(), MagicMock(), MagicMock()]
        stack = [patch.object(m, "st", st) for m in (A, K, C)] + [patch.object(A, f, MagicMock()) for f in ("_render_output_table", "_render_dossier_cards", "_render_model_tab")]
        for p in stack:
            p.start()
            self.addCleanup(p.stop)
        A.render_radar()
        html = " ".join(str(c.args[0]) for c in st.markdown.call_args_list)
        for label in ("Записей до дедупликации", "Уникальных молекул", "Молекул в ≥2 странах", "Демо-записей"):
            self.assertIn(label, html)
        self.assertIn("США: демо", html)
        self.assertNotIn("🟡", html)


class TestUiSourceCompatibility(unittest.TestCase):
    @unittest.skipIf(sys.version_info < (3, 12), "сканер использует токенайзер Python 3.12")
    def test_ui_modules_have_no_py312_only_fstrings(self):
        import tokenize
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui")
        for fn in sorted(os.listdir(base)):
            if not fn.endswith(".py"):
                continue
            stack, bad = [], []
            with open(os.path.join(base, fn), encoding="utf-8") as fh:
                for t in tokenize.generate_tokens(fh.readline):
                    if t.type == tokenize.FSTRING_START:
                        stack.append(t.string[-1])
                    elif t.type == tokenize.FSTRING_END:
                        stack.pop()
                    elif t.type == tokenize.STRING and stack and t.string.lstrip("rbuRBU")[0] == stack[-1] and not t.string.startswith(('"""', "\'\'\'")):
                        bad.append(t.start[0])
            self.assertEqual(bad, [], fn)


if __name__ == "__main__":
    unittest.main(verbosity=2)
