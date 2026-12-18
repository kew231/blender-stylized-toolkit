"""English RNA labels and Korean UI translation. No runtime network or service."""
import bpy
import json
import re
from pathlib import Path

CATALOG = json.loads(Path(__file__).with_name("ko_en.json").read_text(encoding="utf-8"))
# Blender's English locale uses source text; register Korean translations from English.
EN_KO = {}
for ko, en in CATALOG.items():
    EN_KO.setdefault(en, ko)
CONTEXTS = ("*", "Operator")
TRANSLATIONS = {"ko_KR": {(ctx, en): ko for en, ko in EN_KO.items() for ctx in CONTEXTS}}

def english(value):
    return CATALOG.get(value, value)

def items(values):
    if callable(values):
        def localized(self, context):
            return items(values(self, context))
        return localized
    return [None if item is None else (item[0], english(item[1]), english(item[2]), *item[3:]) for item in values]

def korean():
    try:
        return bpy.app.translations.locale.startswith("ko")
    except Exception:
        return False

def display(value):
    if not isinstance(value, str):
        return value
    if korean():
        return EN_KO.get(value, value)
    if value in CATALOG:
        return CATALOG[value]
    # Match only complete known label or a generated label with a side suffix.
    for suffix in (".L", ".R", " L", " R"):
        if value.endswith(suffix) and value[:-len(suffix)] in CATALOG:
            return english(value[:-len(suffix)]) + suffix
    # Translate known dynamic UI templates without touching mesh metadata.
    for old, new in DYNAMIC:
        match = old.fullmatch(value)
        if match:
            return new.format(*(english(x) for x in match.groups()))
    if value.startswith("오류: ") or value.startswith("완료: "):
        return english(value[:4]) + display(value[4:])
    return value

DYNAMIC = [(re.compile(pattern), result) for pattern, result in [
    (r"등록 (\d+) / (\d+)", "Setup {} / {}"),
    (r"확정한 조작점 (\d+)개 · 이어서 등록 가능", "{} confirmed controls; continue setup"),
    (r"조작점 (\d+)개 · (\d+/\d+)", "{} controls · {}"),
    (r"레이어 (\d+) / (\d+)", "Layers {} / {}"),
    (r"팔 체인 미적용 (\d+)개 · 자동 보정 또는 수동 확인", "{} arm chains not applied; repair or inspect"),
    (r"목·하체 체인 미적용 (\d+)개", "{} neck/lower body chains not applied"),
    (r"최근 계산 (.*?) ms", "Last computation {} ms"),
    (r"대폭 체형 평균 (.*?) / 최소 (.*)", "Large morph average {} / minimum {}"),
    (r"전역 제한 배율 (.*)", "Global limit factor {}"),
    (r"장착 파츠 (\d+)개", "{} attached parts"),
    (r"(.*) · 점 (\d+) / 파츠 (\d+)", "{} · points {} / parts {}"),
    (r"(.*) · (좌우|중앙)", "{} · {}"),
]]

def register():
    bpy.app.translations.register(__package__, TRANSLATIONS)

def unregister():
    bpy.app.translations.unregister(__package__)
