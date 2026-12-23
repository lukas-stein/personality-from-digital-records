"""Shared constants, paths, and variant definitions for the Big5 data preparation pipeline."""

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd
import yaml

# ── Add lib/utils to path for shared imports ─────────────────────────────────

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_LIB_UTILS = str(_REPO_ROOT / "lib" / "utils")
if _LIB_UTILS not in sys.path:
    sys.path.insert(0, _LIB_UTILS)

# ── Paths ────────────────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).resolve().parent

# Generated pipeline artifacts stay inside the repo.
STORE_DIR = BASE_DIR / ".store"
FIGURES_DIR = STORE_DIR / "figures"
RESPONSES_DIR = STORE_DIR / "responses"
EMBEDDINGS_DIR = STORE_DIR / "embeddings"
FEATURES_DIR = STORE_DIR / "features"
COHORTS_DIR = STORE_DIR / "cohorts"

# Source data lives outside the repo, in a sibling folder next to it.
DATA_DIR = _REPO_ROOT.parent / "data"
SURVEY_PATH = DATA_DIR / "big5_survey.parquet"
PROFILES_COMPLETE_PATH = DATA_DIR / "profiles_complete.parquet"

# ── Survey ───────────────────────────────────────────────────────────────────

B5_SURVEY_ID = "e7fac030-eb0c-4e58-a08d-7a030b05c243"
B5_TRANSACTION_ID = 81  # consent transaction of this study

# ── Question sets ────────────────────────────────────────────────────────────
#   b5_15    15 hand-written statements, one per prompt          (default)
#   ipip120  all 120 IPIP NEO items, five per prompt

# ── b5_15 ────────────────────────────────────────────────────────────────────
# The domain is read off the id: b5_q_N2 -> N.

B5_15_QUESTIONS = {
    "b5_q_N":  "In schwierigen oder unsicheren Situationen mache ich mir oft Sorgen und fühle mich schnell gestresst.",
    "b5_q_N2": "Manchmal fühle ich mich grundlos traurig oder niedergeschlagen und es fällt mir schwer, wieder optimistisch zu werden.",
    "b5_q_N3": "In sozialen Situationen mache ich mir oft Gedanken darüber, wie andere mich wahrnehmen und beurteilen.",
    "b5_q_E":  "Ich bin gerne unter Menschen und fühle mich in großen Gruppen wohl.",
    "b5_q_E2": "Ich übernehme gerne die Führung in Gruppen und bringe Dinge aktiv voran.",
    "b5_q_E3": "Ich suche gerne nach aufregenden Erlebnissen und neuen Abenteuern.",
    "b5_q_O":  "Ich interessiere mich für Kunst, neue Ideen und ungewöhnliche Perspektiven.",
    "b5_q_O2": "Ich habe eine lebhafte Fantasie und stelle mir gerne vor, wie die Welt ganz anders sein könnte.",
    "b5_q_O3": "Ich hinterfrage gerne traditionelle Werte und bin offen für alternative Lebensweisen.",
    "b5_q_A":  "Ich glaube, dass die meisten Menschen gute Absichten haben und man ihnen vertrauen kann.",
    "b5_q_A2": "Wenn jemand in meinem Umfeld Hilfe braucht, stelle ich meine eigenen Bedürfnisse gerne zurück.",
    "b5_q_A3": "Bei Meinungsverschiedenheiten versuche ich, einen Kompromiss zu finden, statt auf meinem Standpunkt zu beharren.",
    "b5_q_C":  "Ich plane gerne voraus und halte mich konsequent an meine Pläne und Ziele.",
    "b5_q_C2": "Ich lege großen Wert auf Ordnung und Sauberkeit in meinem Zuhause und an meinem Arbeitsplatz.",
    "b5_q_C3": "Bevor ich eine wichtige Entscheidung treffe, wäge ich sorgfältig alle Vor- und Nachteile ab.",
}

# One question per prompt.
B5_15_BATCH_SIZE = 1

# ── ipip120 ──────────────────────────────────────────────────────────────────
# The full IPIP NEO-120 inventory in German, in inventory order.

# (id, text, domain, facet, keyed, uuid)
IPIP120_ITEMS = [
    ("b5_q1", "Ich mache mir oft Sorgen",
     "N", 1, "plus", "43c98ce8-a07a-4dc2-80f6-c1b2a2485f06"),
    ("b5_q2", "Ich gewinne leicht Freunde",
     "E", 1, "plus", "d50a597f-632b-4f7b-89e6-6d85b50fd1c9"),
    ("b5_q3", "Ich habe eine blühende Fantasie",
     "O", 1, "plus", "888dd864-7449-4e96-8d5c-7a439603ea91"),
    ("b5_q4", "Ich vertraue anderen",
     "A", 1, "plus", "ce2fbbf8-7a97-4199-bda5-117e4ecdf3b6"),
    ("b5_q5", "Ich erledige Aufgaben erfolgreich",
     "C", 1, "plus", "c7f53c3c-2e77-432f-bb71-7470b67d3aa9"),
    ("b5_q6", "Ich bin schnell verärgert",
     "N", 2, "plus", "48ad12ce-470e-4339-90ac-ea8c43a0103e"),
    ("b5_q7", "Ich gehe gern auf große Parties",
     "E", 2, "plus", "458f3957-2359-4077-ade1-34525d633063"),
    ("b5_q8", "Ich glaube, dass Kunst wichtig ist",
     "O", 2, "plus", "58d571e5-d725-4cf8-a438-32c16ee28eb6"),
    ("b5_q9", "Ich benutze und manipuliere andere, um meine Ziele zu erreichen",
     "A", 2, "minus", "0cf79e27-e702-45c2-9471-04ac96b58e0e"),
    ("b5_q10", "Ich mag keine Unordnung - Ich räume gern auf",
     "C", 2, "plus", "cda1ca17-b599-4561-a6cd-ff9d36062d27"),
    ("b5_q11", "Ich bin oft betrübt",
     "N", 3, "plus", "5e8550d7-b8ef-4905-950a-f81d735d39e2"),
    ("b5_q12", "Ich übernehme in Situationen und bei Ereignissen gern die Führung",
     "E", 3, "plus", "8af754f2-68e9-48f3-8c5d-2e6633d4472c"),
    ("b5_q13", "Meine Gefühlswelt ist sehr intensiv",
     "O", 3, "plus", "0727def6-3d18-4221-bf38-86b58f9f3eed"),
    ("b5_q14", "Ich helfe gern anderen",
     "A", 3, "plus", "ccf3a5c8-fb50-4bd4-8e7a-22af3d657279"),
    ("b5_q15", "Ich halte, was ich verspreche",
     "C", 3, "plus", "73d84e5d-cbf5-47f0-b8cb-4d2159a52e32"),
    ("b5_q16", "Es fällt mir schwer, auf andere zuzugehen",
     "N", 4, "plus", "b2d9ef74-73f5-4ea8-b00c-7aaca15937df"),
    ("b5_q17", "Ich bin ständig beschäftigt – bin immer auf dem Sprung",
     "E", 4, "plus", "48a761ef-438e-409b-ae59-ea2ce8f84414"),
    ("b5_q18", "Ich mag Abwechslung lieber als Routine",
     "O", 4, "plus", "cae55842-8957-4e3b-83b3-ceff98fb9dcf"),
    ("b5_q19", "Ich mag lebhafte Diskussionen – gute Streitgespräche",
     "A", 4, "minus", "e2028ad3-b128-4f76-be57-398bfe2aff22"),
    ("b5_q20", "Ich arbeite hart",
     "C", 4, "plus", "b7fc949b-02b6-4cb9-a3e2-dbb3d824b55f"),
    ("b5_q21", "Ich mache gerne einen drauf",
     "N", 5, "plus", "481efd08-c810-43b1-a952-f8ac9052f96b"),
    ("b5_q22", "Ich mag es lebhaft und aufregend",
     "E", 5, "plus", "987efee2-899f-4a65-b9b5-1589ef0460d7"),
    ("b5_q23", "Ich lese gern anspruchsvolle Bücher und Artikel",
     "O", 5, "plus", "e1e804c7-4a1d-498f-8610-f95147af9d1d"),
    ("b5_q24", "Ich glaube, dass ich besser als andere bin",
     "A", 5, "minus", "71029381-3908-4c68-91e1-e41fb45542a2"),
    ("b5_q25", "Ich bin immer vorbereitet",
     "C", 5, "plus", "f6076eea-56ae-4b46-97f1-5f94a7676c96"),
    ("b5_q26", "Ich gerate leicht in Panik",
     "N", 6, "plus", "2f519935-92e8-48ad-9746-4a0f8b38466a"),
    ("b5_q27", "Ich bin ein wirklich fröhlicher Mensch",
     "E", 6, "plus", "899c3f66-51d0-46ea-963a-6fc36d3b3cb9"),
    ("b5_q28", "Ich tendiere dazu, politische Kandidaten zu unterstützen, die Fortschritt und Reformen zum Ziel haben",
     "O", 6, "plus", "79186f48-e7fa-4df4-b74b-b0627ee244e1"),
    ("b5_q29", "Ich habe Mitleid mit Obdachlosen",
     "A", 6, "plus", "fd50e1ca-d9e0-4037-a7a1-a191d4db2d96"),
    ("b5_q30", "Ich handle oft spontan, ohne nachzudenken",
     "C", 6, "minus", "bd9eec0a-b68b-472c-8803-7db29c308cdb"),
    ("b5_q31", "Ich befürchte immer das Schlimmste",
     "N", 1, "plus", "7f92ab2c-265c-4b84-8c74-09f9bb9d41a7"),
    ("b5_q32", "Ich fühle mich wohl, wenn ich unter Menschen bin",
     "E", 1, "plus", "af55f014-788c-4b6e-92c4-b2b59dc8a28d"),
    ("b5_q33", "Ich genieße es, meiner Phantasie freien Lauf zu lassen",
     "O", 1, "plus", "08ff6dca-02a5-4aeb-aaa4-2ecf2526f143"),
    ("b5_q34", "Ich glaube, dass Menschen grundsätzlich gute Absichten haben",
     "A", 1, "plus", "6f66cdc0-9044-457b-b40d-501ecae15ee7"),
    ("b5_q35", "Was ich mache, mache ich immer gut",
     "C", 1, "plus", "f110fc66-2e9e-413c-920b-19f05e63d7ac"),
    ("b5_q36", "Ich bin schnell gereizt",
     "N", 2, "plus", "7dab2a37-8635-4fc7-86b7-0abf13c183c9"),
    ("b5_q37", "Ich unterhalte mich auf Partys immer mit vielen unterschiedlichen Leuten",
     "E", 2, "plus", "28ab59a0-e7cd-4fce-94e3-bba2ecc023b6"),
    ("b5_q38", "Ich sehe die Schönheit in Dingen, die anderen vielleicht gar nicht auffallen",
     "O", 2, "plus", "b5919f2f-cded-4745-a9ce-c02703cee807"),
    ("b5_q39", "Ich scheue mich nicht zu betrügen, um voranzukommen",
     "A", 2, "minus", "5a5fa975-d024-4ac8-8845-2823f957c21b"),
    ("b5_q40", "Ich vergesse oft, Dinge wieder an ihren Platz zurückzustellen",
     "C", 2, "minus", "adf33f9f-45bd-43e3-af25-4c491176d97f"),
    ("b5_q41", "Ich mag mich selbst nicht",
     "N", 3, "plus", "f0a14e16-d726-47e9-a2c1-647fd3d7d52e"),
    ("b5_q42", "Ich übernehme gerne die Führung von anderen",
     "E", 3, "plus", "0b38e3d3-c15c-454c-b034-f4eb7ae1580a"),
    ("b5_q43", "Ich bin ein sehr einfühlsamer Mensch und ich spüre die Gefühle anderer",
     "O", 3, "plus", "5631b856-ff34-4f76-a0cd-edc7104c3bfa"),
    ("b5_q44", "Ich bin besorgt um andere",
     "A", 3, "plus", "ada867af-4db1-4e3d-a604-2b695c1806e5"),
    ("b5_q45", "Ich sage die Wahrheit",
     "C", 3, "plus", "c55e3958-00c4-4fc3-9118-47d8f31bfde1"),
    ("b5_q46", "Ich mag es nicht, Aufmerksamkeit auf mich zu ziehen",
     "N", 4, "plus", "acd8fadc-5399-4a67-b5ff-9d1ada049c01"),
    ("b5_q47", "Ich sitze nie still – Ich bin immer auf dem Sprung",
     "E", 4, "plus", "d07b6c67-0d02-4948-a997-bb84ac234cd8"),
    ("b5_q48", "Ich halte mich gern an das, was ich kenne",
     "O", 4, "minus", "33b81fd0-7e32-4cd8-a13a-d5f5f754f998"),
    ("b5_q49", "Ich schreie andere an",
     "A", 4, "minus", "d9a9a180-29c9-4ec5-8621-2256d411def7"),
    ("b5_q50", "Ich leiste mehr, als man von mir erwartet",
     "C", 4, "plus", "f12c3d9d-1d12-4aa6-ad2e-009cd0651cbb"),
    ("b5_q51", "Ich betreibe selten Völlerei",
     "N", 5, "minus", "9891b7ba-a494-4307-aafe-301d8db506c6"),
    ("b5_q52", "Ich suche das Abenteuer",
     "E", 5, "plus", "f1675af6-88bf-4376-a946-0281e762b39c"),
    ("b5_q53", "Ich vermeide philosophische Diskussionen",
     "O", 5, "minus", "95a3f20c-f933-4d19-a2c1-a7dbdf63c562"),
    ("b5_q54", "Ich halte sehr viel von mir",
     "A", 5, "minus", "7df44711-4cd4-4b05-8830-73fcc3ebdab5"),
    ("b5_q55", "Ich erledige meine Arbeit und führe meine Pläne aus",
     "C", 5, "plus", "9d3cb5c7-955c-43a4-b6c7-b07ed01dcbd9"),
    ("b5_q56", "Ich werde von Ereignissen überwältigt",
     "N", 6, "plus", "13c58810-3864-42ba-aa87-d4166f858756"),
    ("b5_q57", "Ich habe viel Spaß",
     "E", 6, "plus", "961376e0-16a1-4c14-b059-789e63d11b63"),
    ("b5_q58", "Ich glaube, dass es kein „absolut richtig“ oder „absolut falsch“ gibt",
     "O", 6, "plus", "f08e1b27-3673-4898-9cae-896482d0d9f9"),
    ("b5_q59", "Ich habe Mitleid mit Leuten, denen es schlechter geht als mir",
     "A", 6, "plus", "c2038c12-7a37-47a8-9983-831bd6692aab"),
    ("b5_q60", "Ich treffe voreilige Entscheidungen",
     "C", 6, "minus", "956f3e17-ff17-4af5-a52f-9222b8968106"),
    ("b5_q61", "Ich habe vor vielen Dingen Angst",
     "N", 1, "plus", "4d81238b-5407-47d4-88e5-dc0e38aa14f5"),
    ("b5_q62", "Ich vermeide, wenn möglich, bewusst den Kontakt mit anderen Menschen",
     "E", 1, "minus", "9f9166f0-fa94-4c14-a91d-3eecd8395794"),
    ("b5_q63", "Ich mag tagträumen",
     "O", 1, "plus", "23a1034f-fab7-4887-a66e-5ef4eaafb25e"),
    ("b5_q64", "Ich glaube, was Leute sagen",
     "A", 1, "plus", "c63e6121-c3ed-40cc-abc2-c1e6ea1e0858"),
    ("b5_q65", "Ich erledige Aufgaben reibungslos",
     "C", 1, "plus", "02ee1930-36a7-4caa-b10c-c93efb682a44"),
    ("b5_q66", "Ich verliere häufig meine Beherrschung",
     "N", 2, "plus", "da8e6ed1-2296-4c58-8fdb-66f2f591989b"),
    ("b5_q67", "Ich ziehe es vor, allein zu sein",
     "E", 2, "minus", "03c10b30-b88f-4c63-8acc-71251ca24615"),
    ("b5_q68", "Ich mag keine Poesie",
     "O", 2, "minus", "751a04bc-5adf-485a-8ea4-4308406ae85b"),
    ("b5_q69", "Ich nutze andere für meine Zwecke aus",
     "A", 2, "minus", "982e83c2-d34e-48da-9c71-78494ab05c85"),
    ("b5_q70", "Ich lasse immer Unordnung zurück",
     "C", 2, "minus", "f4891687-0ff0-47af-a4f6-d1202c8f6676"),
    ("b5_q71", "Ich bin oft niedergeschlagen",
     "N", 3, "plus", "743d8973-1de1-4485-91b4-8a5cf63e7d44"),
    ("b5_q72", "Ich kontrolliere Situationen",
     "E", 3, "plus", "2452f034-8273-4f71-9122-a40f5ead31ba"),
    ("b5_q73", "Ich nehme meine emotionalen Reaktionen kaum wahr",
     "O", 3, "minus", "2a300001-6e05-4c79-b8b5-2ccae4c3d463"),
    ("b5_q74", "Mich interessieren die Gefühle anderer nicht",
     "A", 3, "minus", "cd54bd76-ca9c-4030-b325-bb8d896bcb3f"),
    ("b5_q75", "Ich verstoße häufig gegen Spielregeln",
     "C", 3, "minus", "4e6e3a34-176f-4e6e-8730-1341611f972b"),
    ("b5_q76", "Ich fühle mich nur unter Freunden wirklich wohl",
     "N", 4, "plus", "20062533-a33d-4c1e-9cd9-bff868015b3f"),
    ("b5_q77", "Ich unternehme viel in meiner Freizeit",
     "E", 4, "plus", "b2a077d5-1fe0-4b06-ab63-35455e001e54"),
    ("b5_q78", "Ich mag keine Veränderungen",
     "O", 4, "minus", "0d2e65ab-95d9-482f-beb4-3239a3a4944a"),
    ("b5_q79", "Ich beleidige Leute",
     "A", 4, "minus", "0de0f900-cede-4538-9c00-5da4f830b028"),
    ("b5_q80", "Ich arbeite nur so viel, wie ich muss",
     "C", 4, "minus", "a9c97d6b-6721-4150-8d84-64ef3082f164"),
    ("b5_q81", "Ich kann Versuchungen leicht widerstehen",
     "N", 5, "minus", "9f2e7f90-0ca5-4ed0-9fe5-e060238a9b5e"),
    ("b5_q82", "Ich bin gerne waghalsig und unbesonnen",
     "E", 5, "plus", "7dd6cf2d-5c14-48c2-8ae5-633a7a596c71"),
    ("b5_q83", "Ich habe Schwierigkeiten, abstrakte Ideen zu verstehen",
     "O", 5, "minus", "fecc35f7-681e-4889-a404-4a973a3dfef0"),
    ("b5_q84", "Ich habe von mir selbst eine hohe Meinung",
     "A", 5, "minus", "1d686958-6fe7-432f-85e6-186b99e4e232"),
    ("b5_q85", "Ich vergeude meine Zeit",
     "C", 5, "minus", "c7db0ed8-df7d-49bf-942f-59e46ef743c4"),
    ("b5_q86", "Ich merke, wenn ich Dingen nicht gewachsen bin",
     "N", 6, "plus", "b7e0e393-9b21-4e0d-adf3-8f28fb5b9d87"),
    ("b5_q87", "Ich liebe das Leben",
     "E", 6, "plus", "79d956e8-1118-402a-a0e2-9380af18243e"),
    ("b5_q88", "Ich tendiere dazu, politische Kandidaten zu unterstützen, die konservative Ansichten vertreten",
     "O", 6, "minus", "96ba77b2-1a44-4dfd-95f9-ae4d1f714460"),
    ("b5_q89", "Ich interessiere mich nicht für die Probleme anderer",
     "A", 6, "minus", "77f54ab4-0fba-4efb-8700-066c7490eb87"),
    ("b5_q90", "Ich handle oft vorschnell",
     "C", 6, "minus", "a354cf7c-8d11-46ac-acc5-da90d2048637"),
    ("b5_q91", "Ich bin ziemlich schnell gestresst",
     "N", 1, "plus", "43b03992-3f32-4ed1-a6f8-5d6d3e7ed246"),
    ("b5_q92", "Ich halte andere auf Abstand",
     "E", 1, "minus", "41702602-08e4-4e2b-9a19-291d9efc581a"),
    ("b5_q93", "Ich mag es, mich in Gedanken zu verlieren",
     "O", 1, "plus", "935a7413-abac-4f54-9169-d1fbd39da752"),
    ("b5_q94", "Ich misstraue Menschen",
     "A", 1, "minus", "432dbde8-8756-4ff0-80d5-f47018235139"),
    ("b5_q95", "Ich weiß, wie ich Dinge geregelt bekomme",
     "C", 1, "plus", "5727c93f-317b-4af1-a686-77fc9fbc5033"),
    ("b5_q96", "Ich bin nicht schnell verägert",
     "N", 2, "minus", "d32bd062-4eb2-401b-99b2-e7afea39ca9b"),
    ("b5_q97", "Ich meide Menschenmengen",
     "E", 2, "minus", "9a47184f-6046-4e68-a61b-3d9b357b86ea"),
    ("b5_q98", "Ich gehe nicht gern zu (Kunst-)Ausstellungen",
     "O", 2, "minus", "87c5b27e-59a8-4c48-8ba8-f5413d735693"),
    ("b5_q99", "Ich bin nicht kooperativ – Ich blockiere Pläne anderer",
     "A", 2, "minus", "11b20adb-abed-4363-894c-3dd823ae0540"),
    ("b5_q100", "Ich lasse meinen Krimskrams herumliegen",
     "C", 2, "minus", "50418d86-712c-45d9-adc4-ea0231c93cf5"),
    ("b5_q101", "Ich komme gut mit mir selbst aus",
     "N", 3, "minus", "f40e421f-6c24-4be2-bd9f-28d33358d8c6"),
    ("b5_q102", "Ich warte darauf, dass andere Verantwortung übernehmen",
     "E", 3, "minus", "8791f37b-686f-47c3-9db7-74c009951321"),
    ("b5_q103", "Ich habe kein Verständnis für Menschen, die emotional werden",
     "O", 3, "minus", "4fd25155-9cc2-4cd6-8852-3e0ca2d5e95d"),
    ("b5_q104", "Für andere nehme ich mir keine Zeit",
     "A", 3, "minus", "b68af20d-24f9-4c27-85cc-fe0858994888"),
    ("b5_q105", "Ich halte meine Versprechen nicht ein",
     "C", 3, "minus", "54423933-0ebb-44a7-bdd9-2a9b100c70f2"),
    ("b5_q106", "Ich gehe schwierigen sozialen Situationen nicht aus dem Weg",
     "N", 4, "minus", "7317848c-3e1b-422f-bb16-02efc504f677"),
    ("b5_q107", "Ich mag es gern relaxed",
     "E", 4, "minus", "7d93e1ca-46e8-4a30-9623-42a80c9b420c"),
    ("b5_q108", "Ich bediene mich gerne konventioneller Methoden",
     "O", 4, "minus", "a7f43928-8982-4ed5-8656-7a80346fe979"),
    ("b5_q109", "Ich zahle es anderen heim",
     "A", 4, "minus", "17910a55-a64a-4ed0-8b46-293e2fa2fe03"),
    ("b5_q110", "Ich stecke wenig Zeit und Aufwand in meine Arbeit",
     "C", 4, "minus", "3890bb43-2695-4b8d-b289-ee10d11cc884"),
    ("b5_q111", "Ich bin in der Lage, heftiges Verlangen und Gelüste gut zu kontrollieren",
     "N", 5, "minus", "49a85680-53aa-4208-86b5-dccc7a6f8e37"),
    ("b5_q112", "Ich verhalte mich ungestüm und unkontrolliert",
     "E", 5, "plus", "10f90fa9-649c-4631-ac4c-3dd3f751597d"),
    ("b5_q113", "Theoretische Diskussionen interessieren mich nicht",
     "O", 5, "minus", "b86de003-c3c4-4cc8-9385-5ac8a0142c34"),
    ("b5_q114", "Ich brüste mich mit meinen Tugenden",
     "A", 5, "minus", "80c1d149-7050-481a-9953-aefb441642e7"),
    ("b5_q115", "Mir fällt es schwer, mit den mir übertragenen Aufgaben zu beginnen",
     "C", 5, "minus", "51403620-968c-42fa-a772-65ba5ad8396f"),
    ("b5_q116", "In Stresssituationen bleibe ich ruhig",
     "N", 6, "minus", "88a3c2fe-3aa4-4f46-9322-da656332268a"),
    ("b5_q117", "Ich betrachte das Leben von seiner Sonnenseite",
     "E", 6, "plus", "e7b31bdc-5f6b-40ec-ba91-f5919b0f170e"),
    ("b5_q118", "Meiner Meinung nach müssen wir sehr hart gegen Verbrechen vorgehen",
     "O", 6, "minus", "580b08d1-3c94-46e9-9d07-d6d80c698127"),
    ("b5_q119", "Ich versuche, mir über Bedürftige keine Gedanken zu machen",
     "A", 6, "minus", "48bee420-60c0-45cd-be43-3893dbc1969a"),
    ("b5_q120", "Ich handle, ohne nachzudenken",
     "C", 6, "minus", "ea3327ea-3529-4be4-8e2d-2174731ae4d7"),
]

# One prompt carries five items, one per Big Five domain.
IPIP120_BATCH_SIZE = 5

# ── Prompts ──────────────────────────────────────────────────────────────────
# One wording, shared by every set, so improving it cannot silently apply to one set and not the
# other.

QUESTION_PROMPT_TEMPLATE = "Bitte erläutern Sie Ihre Ansichten zu folgender Aussage in einem Absatz.\n\n> {question}"

# Batched prompt.
QUESTION_BATCH_TEMPLATE = (
    "Bitte erläutern Sie Ihre Ansichten zu den folgenden {n} Aussagen. "
    "Schreiben Sie zu jeder Aussage genau einen Absatz.\n\n"
    "Antworten Sie ausschließlich in diesem Format, ohne Einleitung und ohne Schluss:\n\n"
    "[1] Ihr Absatz zur ersten Aussage\n"
    "[2] Ihr Absatz zur zweiten Aussage\n\n"
    "Aussagen:\n\n{questions}"
)

QUESTION_BATCH_ITEM_TEMPLATE = "[{index}] {question}"

# ── Direct scoring ───────────────────────────────────────────────────────────
# The same statements, but the model answers as the participant would have on the questionnaire:
# one digit on the survey's own 1-5 scale, nothing else.

SCORE_SCALE = [
    (1, "Sehr unzutreffend"),
    (2, "Unzutreffend"),
    (3, "Weder zutreffend noch unzutreffend"),
    (4, "Zutreffend"),
    (5, "Sehr zutreffend"),
]

_SCORE_SCALE_TEXT = "\n".join(f"{value} = {label}" for value, label in SCORE_SCALE)

# Built for format compliance, in this order on purpose.
SCORE_ANSWER_PLACEHOLDER = "<Ziffer 1-5>"

SCORE_PROMPT_TEMPLATE = (
    "Sie füllen einen Fragebogen zum Ankreuzen aus. Geben Sie an, wie sehr die "
    "folgende Aussage auf Sie zutrifft.\n\n"
    "Antwortskala:\n" + _SCORE_SCALE_TEXT + "\n\n"
    "> {question}\n\n"
    "Ihre Antwort besteht aus genau einem Zeichen: einer Ziffer von 1 bis 5. "
    "Keine Worte, keine Begründung, kein Markdown."
)

SCORE_BATCH_TEMPLATE = (
    "Sie füllen einen Fragebogen zum Ankreuzen aus. Geben Sie zu jeder der "
    "folgenden {n} Aussagen an, wie sehr sie auf Sie zutrifft.\n\n"
    "Antwortskala:\n" + _SCORE_SCALE_TEXT + "\n\n"
    "Aussagen:\n\n{questions}\n\n"
    "Ihre Antwort besteht aus genau {n} Zeilen, eine pro Aussage: die Nummer der "
    "Aussage in eckigen Klammern und dahinter eine einzige Ziffer von 1 bis 5.\n\n"
    "{answer_format}\n\n"
    "Schreiben Sie nichts anderes — keine Worte, keine Begründung, keine "
    "Wiederholung der Aussagen, kein Markdown. Ihre Antwort endet nach Zeile [{n}]."
)

# A bare digit, allowing the decoration models add around it ("3.", "**3**",
# "[3]") but nothing that could be a second number or an explanation.
_SCORE = re.compile(r"\W*([1-5])\W*")


class UnparseableBatch(Exception):
    """A batched answer did not come back as one numbered paragraph per question."""


def render_question_prompt(
    question_set: "QuestionSet", batch: list, mode: "ResponseMode | None" = None
) -> str:
    """The user message for one batch of questions."""
    mode = mode or load_response_mode()
    prompt_template = mode.prompt_template or question_set.prompt_template
    batch_template = mode.batch_template or question_set.batch_template

    if len(batch) == 1:
        return prompt_template.format(question=question_set.questions[batch[0]])

    rendered = "\n".join(
        question_set.batch_item_template.format(index=i, question=question_set.questions[q_id])
        for i, q_id in enumerate(batch, start=1)
    )
    # The expected answer, one line per question, under the same markers as the questions.
    answer_format = "\n".join(
        question_set.batch_item_template.format(index=i, question=SCORE_ANSWER_PLACEHOLDER)
        for i in range(1, len(batch) + 1)
    )
    return batch_template.format(n=len(batch), questions=rendered, answer_format=answer_format)


# `[1]` as instructed, but also `1.` and `1)`, which models fall back to. The
# marker must open a line, so a bracket inside a sentence is not mistaken for one.
_MARKER = re.compile(r"^[ \t]*(?:\[(\d+)\]|(\d+)[.)])[ \t]*", re.MULTILINE)


def parse_score(answer: str) -> int:
    """Read one direct-scoring answer as a digit 1-5."""
    match = _SCORE.fullmatch(answer)
    if not match:
        raise UnparseableBatch(f"not a score 1-5: {answer[:40]!r}")
    return int(match.group(1))


def parse_batch_response(
    text: str | None, batch: list, mode: "ResponseMode | None" = None
) -> dict:
    """Split one batched answer into {question_id: answer}."""
    mode = mode or load_response_mode()
    split = _split_batch_response(text, batch)
    return {q_id: mode.parse_answer(answer) for q_id, answer in split.items()}


def _split_batch_response(text: str | None, batch: list) -> dict:
    """The mode-independent part of parse_batch_response: markers to {q_id: text}."""
    if len(batch) == 1:
        if not text or not text.strip():
            raise UnparseableBatch("empty answer")
        return {batch[0]: text.strip()}

    matches = list(_MARKER.finditer(text or ""))
    if not matches:
        raise UnparseableBatch(f"no numbered answers in {len((text or '').split())} words")

    answers: dict = {}
    for position, match in enumerate(matches):
        index = int(match.group(1) or match.group(2))
        end = matches[position + 1].start() if position + 1 < len(matches) else len(text)
        body = text[match.end():end].strip()
        if index in answers:
            raise UnparseableBatch(f"marker [{index}] appears twice")
        if 1 <= index <= len(batch) and body:
            answers[index] = body

    missing = [i for i in range(1, len(batch) + 1) if i not in answers]
    if missing:
        raise UnparseableBatch(
            f"missing answers for {missing} (got {sorted(answers)} of 1..{len(batch)})"
        )

    return {q_id: answers[i] for i, q_id in enumerate(batch, start=1)}


def missing_answers(existing_df, user_id: str, question_ids) -> set:
    """Questions this user has no usable answer for yet."""
    if existing_df is None or user_id not in existing_df.index:
        return set(question_ids)

    row = existing_df.loc[user_id]
    missing = set()
    for q_id in question_ids:
        value = row.get(f"{q_id}_res")
        if value is None:
            missing.add(q_id)
            continue
        try:
            if pd.isna(value):
                missing.add(q_id)
                continue
        except (TypeError, ValueError):
            pass  # arrays and the like are not blank
        if not str(value).strip():
            missing.add(q_id)
    return missing


@dataclass(frozen=True)
class QuestionSet:
    """One set of statements to put to the LLM, and how to put them."""

    name: str
    ids: list
    questions: dict
    meta: dict
    batch_size: int
    prompt_template: str
    batch_template: str
    batch_item_template: str

    @property
    def slug(self) -> str | None:
        """Suffix distinguishing this set's artefacts, or None for the default."""
        return None if self.name == DEFAULT_QUESTION_SET else self.name

    def domain(self, q_id: str) -> str:
        return self.meta.get(q_id, {}).get("domain", "?")

    def batches(self, size: int | None = None) -> list:
        """Group the questions so that one prompt spans as many domains as possible."""
        size = self.batch_size if size is None else size
        if size <= 1:
            return [[q_id] for q_id in self.ids]

        order: list = []
        remaining: dict = {}
        for q_id in self.ids:
            d = self.domain(q_id)
            if d not in remaining:
                remaining[d] = []
                order.append(d)
            remaining[d].append(q_id)

        sequence: list = []
        while any(remaining.values()):
            for d in order:
                if remaining[d]:
                    sequence.append(remaining[d].pop(0))

        return [sequence[i:i + size] for i in range(0, len(sequence), size)]

    def repeated_domain_batches(self, batches: list) -> list:
        """Indices of batches that ask the same domain twice."""
        return [
            i for i, batch in enumerate(batches)
            if len({self.domain(q) for q in batch}) != len(batch)
        ]

# ── The registry ─────────────────────────────────────────────────────────────

DEFAULT_QUESTION_SET = "b5_15"

QUESTION_SETS = {
    "b5_15": QuestionSet(
        name="b5_15",
        ids=list(B5_15_QUESTIONS),
        questions=dict(B5_15_QUESTIONS),
        # Domain off the id — this set has no facet or keying to record.
        meta={q_id: {"domain": q_id.split("_")[-1][0]} for q_id in B5_15_QUESTIONS},
        batch_size=B5_15_BATCH_SIZE,
        prompt_template=QUESTION_PROMPT_TEMPLATE,
        batch_template=QUESTION_BATCH_TEMPLATE,
        batch_item_template=QUESTION_BATCH_ITEM_TEMPLATE,
    ),
    "ipip120": QuestionSet(
        name="ipip120",
        ids=[item[0] for item in IPIP120_ITEMS],
        questions={item[0]: item[1] for item in IPIP120_ITEMS},
        meta={
            item[0]: {"domain": item[2], "facet": item[3], "keyed": item[4], "uuid": item[5]}
            for item in IPIP120_ITEMS
        },
        batch_size=IPIP120_BATCH_SIZE,
        prompt_template=QUESTION_PROMPT_TEMPLATE,
        batch_template=QUESTION_BATCH_TEMPLATE,
        batch_item_template=QUESTION_BATCH_ITEM_TEMPLATE,
    ),
}


def load_question_set(name: str = DEFAULT_QUESTION_SET) -> QuestionSet:
    """Resolve a question set by name."""
    if name not in QUESTION_SETS:
        raise ValueError(
            f"Unknown question set '{name}'. Available: {sorted(QUESTION_SETS)}"
        )
    return QUESTION_SETS[name]


# ── Response modes ───────────────────────────────────────────────────────────
#   paragraph  one paragraph of prose per statement, later embedded  (default)
#   direct     one digit 1-5 per statement, the questionnaire answered outright

@dataclass(frozen=True)
class ResponseMode:
    """How the model is asked to answer, and how its answer is read back."""

    name: str
    # None means the question set's own wording; a mode overrides it only where
    # it has to say something different.
    prompt_template: str | None
    batch_template: str | None
    # Turns the text after a marker into the stored answer, or raises
    # UnparseableBatch.
    parse_answer: Callable[[str], object]
    # Whether the answers are prose.
    free_text: bool
    # Generated tokens allowed per question; None leaves the step-4 default.
    max_tokens_per_question: int | None
    # Retries per batch after the first attempt; None leaves the step-4 default.
    retries: int | None

    @property
    def slug(self) -> str | None:
        """Suffix distinguishing this mode's artefacts, or None for the default."""
        return None if self.name == DEFAULT_RESPONSE_MODE else self.name


DEFAULT_RESPONSE_MODE = "paragraph"

RESPONSE_MODES = {
    "paragraph": ResponseMode(
        name="paragraph",
        prompt_template=None,
        batch_template=None,
        parse_answer=str,  # the stripped paragraph, as before
        free_text=True,
        max_tokens_per_question=None,
        retries=None,
    ),
    "direct": ResponseMode(
        name="direct",
        prompt_template=SCORE_PROMPT_TEMPLATE,
        batch_template=SCORE_BATCH_TEMPLATE,
        parse_answer=parse_score,
        free_text=False,
        # "[3] 4\n" is about five tokens.
        max_tokens_per_question=16,
        # The model sometimes collapses into a one-word loop ("our our our ...") from the first
        # token.
        retries=1,
    ),
}


def load_response_mode(name: str = DEFAULT_RESPONSE_MODE) -> ResponseMode:
    """Resolve a response mode by name; unknown names fail like question sets do."""
    if name not in RESPONSE_MODES:
        raise ValueError(
            f"Unknown response mode '{name}'. Available: {sorted(RESPONSE_MODES)}"
        )
    return RESPONSE_MODES[name]


# ── Big5 dimensions ──────────────────────────────────────────────────────────

BIG5_DIMS = ["N", "E", "O", "A", "C"]
TARGET_COLS = [f"b5_{d}_avg" for d in BIG5_DIMS]

# ── .env loading ─────────────────────────────────────────────────────────────

_dotenv_path = _REPO_ROOT / ".env"

def load_env():
    """Load .env from common project locations."""
    from dotenv import load_dotenv

    candidate_paths = [
        _dotenv_path,
        BASE_DIR / ".env",
        Path.cwd() / ".env",
    ]
    seen = set()
    for env_path in candidate_paths:
        env_path = env_path.resolve()
        if env_path in seen:
            continue
        seen.add(env_path)
        if env_path.exists():
            # Keep already-exported shell vars unless they are unset.
            load_dotenv(dotenv_path=str(env_path), override=False)

# ── Variant loading ──────────────────────────────────────────────────────────

def load_variants() -> dict:
    """Load variant definitions from variants.yaml."""
    variants_path = BASE_DIR / "variants.yaml"
    with open(variants_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_variant_sections(variant: dict) -> tuple:
    """Return (include, exclude) for a variant. One or both may be None."""
    return variant.get("include"), variant.get("exclude")
