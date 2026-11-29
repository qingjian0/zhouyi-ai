"""Selective, provenance-preserving staging of upstream classical texts.

This is an acquisition adapter, not a Gold-label generator. Gujilab CC0-declared
records are staged as candidate text and optionally ingested into the existing
M1 evidence store. Cinaclassics files are quarantined because that repository
does not publish an explicit data license in its usage notice. Ten Wings are
derived into ten separate candidate layers from the pinned Gujilab Zhouyi
source; the Muyen CC BY-NC-SA 4.0 alternative is not used by default.
"""
from __future__ import annotations

import argparse
import hashlib
from collections import Counter
import io
import json
from pathlib import Path
import re
from typing import Callable
from urllib.parse import quote
from urllib.request import urlopen

from prototype.streaming_evidence_ingest import SQLiteEvidenceIngestor


GUJILAB_COMMIT = "09a6873e46760f20027e20bf48814f5c5cc05d66"
CINACLASSICS_COMMIT = "f8e24c00427b3d8b0ea0872734b0ce1d1dedb113"
MUYEN_COMMIT = "8ff4ffc8802ee9afd075da875cc3d39e8706be82"
ECT_KRP_COMMIT = "b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f"

GUJILAB_BASE = (
    "https://raw.githubusercontent.com/gujilab/chinese-classical-corpus/"
    + GUJILAB_COMMIT + "/"
)
CINACLASSICS_BASE = (
    "https://raw.githubusercontent.com/cinagroup/cinaclassics/"
    + CINACLASSICS_COMMIT + "/"
)
MUYEN_BASE = (
    "https://raw.githubusercontent.com/muyen/decoding-iching/"
    + MUYEN_COMMIT + "/"
)
ECT_KRP_BASE = (
    "https://raw.githubusercontent.com/direct-phonology/ect-krp/"
    + ECT_KRP_COMMIT + "/jsonl/"
)

# One source file per work where the upstream corpus already provides it.
# The exact CINA Markdown bytes are quarantined pending a rights assessment.
WORK_SOURCES = {
    "zhouyi_jing": {
        "title": "周易经", "kind": "gujilab_json",
        "path": "output/wujing/zhouyi.json",
        "layer_status": "mixed_base_and_commentarial_layers; merged_and_duplicate_hexagram_records_detected; edition_witness_metadata_missing",
    },
    "zhouyi_shiyi": {
        "title": "周易十翼", "kind": "derived_ten_wings",
        "path": "output/wujing/zhouyi.json",
        "layer_status": "ten wings derived as ten separate candidate layers from the existing Gujilab Zhouyi corpus; marker extraction and source witness require review",
    },
    "shangshu": {
        "title": "尚书", "kind": "gujilab_json",
        "path": "output/wujing/shangshu.json",
        "layer_status": "candidate_requires_edition_and_chapter_review",
    },
    "shijing": {
        "title": "诗经", "kind": "gujilab_json",
        "path": "output/wujing/shijing.json",
        "layer_status": "candidate_requires_edition_and_poem_review",
    },
    "lunyu": {
        "title": "论语", "kind": "gujilab_json",
        "path": "output/sishu/lunyu.json",
        "layer_status": "candidate_requires_edition_review",
    },
    "mengzi": {
        "title": "孟子", "kind": "gujilab_json",
        "path": "output/sishu/mengzi.json",
        "layer_status": "candidate_requires_edition_review",
    },
    "zhongyong": {
        "title": "中庸", "kind": "gujilab_json",
        "path": "output/sishu/zhongyong.json",
        "layer_status": "candidate_requires_edition_and_chapter_review",
    },
    "liji": {
        "title": "礼记", "kind": "gujilab_json",
        "path": "output/wujing/liji.json",
        "layer_status": "candidate_requires_chapter_and_layer_review",
    },
    "zuozhuan": {
        "title": "左传", "kind": "gujilab_json",
        "path": "output/wujing/zuozhuan.json",
        "layer_status": "candidate_requires_edition_and_chapter_review",
    },
    "daxue": {
        "title": "大学", "kind": "gujilab_json",
        "path": "output/sishu/daxue.json",
        "layer_status": "received Four Books text; overlaps the Daxue chapter in Liji, preserve both source records and group them in one source family",
    },
    "er_ya": {
        "title": "尔雅", "kind": "gujilab_json",
        "path": "output/shisanjing/erya.json",
        "layer_status": "received lexicographic text; preserve section boundaries and source record IDs",
    },
    "gongyangzhuan": {
        "title": "春秋公羊传", "kind": "gujilab_json",
        "path": "output/shisanjing/gongyang.json",
        "layer_status": "received Chunqiu commentary; keep distinct from Zuozhuan and Guliangzhuan while sharing a Chunqiu source family",
    },
    "guliangzhuan": {
        "title": "春秋穀梁传", "kind": "gujilab_json",
        "path": "output/shisanjing/guliang.json",
        "layer_status": "received Chunqiu commentary; Gujilab README traces text to Wikisource, so retain CC BY-SA source lineage and exclude from CC0-only seed",
    },
    "xiaojing": {
        "title": "孝经", "kind": "gujilab_json",
        "path": "output/shisanjing/xiaojing.json",
        "layer_status": "received Xiaojing text; preserve chapter IDs and received textual layer",
    },
    "shuowen_jiezi": {
        "title": "说文解字", "kind": "gujilab_json",
        "path": "output/shuowen.json",
        "layer_status": "9,831 lexicographic records; 356 unresolved placeholder glyphs are documented upstream and filtered from provisional clean-text seed",
    },
    "shiji": {
        "title": "史记", "kind": "gujilab_json",
        "path": "output/histories/shiji.json",
        "layer_status": "received Shiji text; preserve chapter and volume IDs; edition review pending",
    },
    "hanshu": {
        "title": "汉书", "kind": "gujilab_json",
        "path": "output/histories/hanshu.json",
        "layer_status": "received Hanshu text; preserve chapter and volume IDs; source lineage review pending",
    },
    "houhanshu": {
        "title": "后汉书", "kind": "gujilab_json",
        "path": "output/histories/houhanshu.json",
        "layer_status": "received Houhanshu text; preserve chapter and volume IDs; source lineage review pending",
    },
    "sanguozhi": {
        "title": "三国志", "kind": "gujilab_json",
        "path": "output/histories/sanguozhi.json",
        "layer_status": "received Sanguozhi text; preserve chapter and volume IDs; edition review pending",
    },
    "jinshu": {
        "title": "晋书", "kind": "gujilab_json",
        "path": "output/histories/jinshu.json",
        "layer_status": "received Jinshu text; source README traces to a cleaned traditional Chinese corpus; preserve lineage and conversion caveat",
    },
    "songshu": {
        "title": "宋书", "kind": "gujilab_json",
        "path": "output/histories/songshu.json",
        "layer_status": "received Songshu text; source README traces to a cleaned traditional Chinese corpus; preserve lineage and conversion caveat",
    },
    "nanqishu": {
        "title": "南齐书", "kind": "gujilab_json",
        "path": "output/histories/nanqishu.json",
        "layer_status": "received Nanqishu text; source README traces to a cleaned traditional Chinese corpus; preserve lineage and conversion caveat",
    },
    "liangshu": {
        "title": "梁书", "kind": "gujilab_json",
        "path": "output/histories/liangshu.json",
        "layer_status": "received Liangshu text; source README traces to a cleaned traditional Chinese corpus; preserve lineage and conversion caveat",
    },
    "chenshu": {
        "title": "陈书", "kind": "gujilab_json",
        "path": "output/histories/chenshu.json",
        "layer_status": "received Chenshu text; source README traces to a cleaned traditional Chinese corpus; preserve lineage and conversion caveat",
    },
    "weishu": {
        "title": "魏书", "kind": "gujilab_json",
        "path": "output/histories/weishu.json",
        "layer_status": "received Weishu text; source README traces to a cleaned traditional Chinese corpus; preserve lineage and conversion caveat",
    },
    "beiqishu": {
        "title": "北齐书", "kind": "gujilab_json",
        "path": "output/histories/beiqishu.json",
        "layer_status": "received Beiqishu text; source README traces to a cleaned traditional Chinese corpus; preserve lineage and conversion caveat",
    },
    "zhoushu": {
        "title": "周书", "kind": "gujilab_json",
        "path": "output/histories/zhoushu.json",
        "layer_status": "received Zhoushu dynastic history; distinguish from the separate Yizhoushu and preserve volume IDs",
    },
    "nanshi": {
        "title": "南史", "kind": "gujilab_json",
        "path": "output/histories/nanshi.json",
        "layer_status": "received Nanshi text; README reports four missing volumes were filled from Wikisource, preserve source-specific lineage and chapter IDs",
    },
    "beishi": {
        "title": "北史", "kind": "gujilab_json",
        "path": "output/histories/beishi.json",
        "layer_status": "received Beishi text; source README traces to a cleaned traditional Chinese corpus; preserve lineage and conversion caveat",
    },
    "suishu": {
        "title": "隋书", "kind": "gujilab_json",
        "path": "output/histories/suishu.json",
        "layer_status": "received Suishu text; source README traces to a cleaned traditional Chinese corpus; preserve lineage and conversion caveat",
    },
    "zizhi_tongjian": {
        "title": "资治通鉴", "kind": "gujilab_json",
        "path": "output/zizhi-tongjian.json",
        "layer_status": "294-volume chronology; upstream documents one known character error in volume 258 (寀 vs 宋), flag it rather than silently correcting the source",
    },
    "xunzi": {
        "title": "荀子", "kind": "ect_krp_jsonl",
        "path": "KR3a0002.jsonl",
        "catalog_work_id": "xunzi",
        "source_family_id": "xunzi",
        "seed_include": True,
        "series_id": "KR3a0002",
        "layer_status": "received Xunzi corpus; source preprocessing removes paratext, but inline Yang Liang annotation traces require review",
    },
    "laozi": {
        "title": "老子（道德经通行本）", "kind": "ect_krp_jsonl",
        "path": "KR5c0057.jsonl",
        "catalog_work_id": "laozi",
        "source_family_id": "laozi",
        "seed_include": True,
        "series_id": "KR5c0057",
        "layer_status": "received Dao De Jing text; keep distinct from the separately available Mawangdui B witness",
    },
    "zhuangzi": {
        "title": "庄子", "kind": "ect_krp_jsonl",
        "path": "KR5c0126.jsonl",
        "catalog_work_id": "zhuangzi",
        "source_family_id": "zhuangzi",
        "seed_include": True,
        "series_id": "KR5c0126",
        "layer_status": "received Zhuangzi text; inner/outer/miscellaneous chapter boundaries represented by upstream records",
    },
    "mozi": {
        "title": "墨子", "kind": "ect_krp_jsonl",
        "path": "KR3j0002.jsonl",
        "catalog_work_id": "mozi",
        "source_family_id": "mozi",
        "seed_include": True,
        "series_id": "KR3j0002",
        "layer_status": "received Mozi text; chapter/juan boundaries represented by upstream records",
    },
    "hanfeizi": {
        "title": "韩非子", "kind": "ect_krp_jsonl",
        "path": "KR3c0005.jsonl",
        "catalog_work_id": "hanfeizi",
        "source_family_id": "hanfeizi",
        "seed_include": True,
        "series_id": "KR3c0005",
        "layer_status": "received Han Feizi text; chapter/juan boundaries represented by upstream records",
    },
    "guan_zi": {
        "title": "管子", "kind": "ect_krp_jsonl",
        "path": "KR3c0001.jsonl",
        "catalog_work_id": "guan_zi",
        "source_family_id": "guan_zi",
        "seed_include": True,
        "series_id": "KR3c0001",
        "layer_status": "received Guanzi text; chapter/juan boundaries represented by upstream records",
    },
    "lvshi_chunqiu": {
        "title": "吕氏春秋", "kind": "ect_krp_jsonl",
        "path": "KR3j0009.jsonl",
        "catalog_work_id": "lvshi_chunqiu",
        "source_family_id": "lvshi_chunqiu",
        "seed_include": True,
        "series_id": "KR3j0009",
        "layer_status": "received Lüshi Chunqiu text; twelve ji and other chapter boundaries represented by upstream records",
    },
    "yuejueshu": {
        "title": "越绝书", "kind": "ect_krp_jsonl",
        "path": "KR2i0002.jsonl",
        "series_id": "KR2i0002",
        "catalog_work_id": "yuejueshu",
        "source_family_id": "yuejueshu",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR2i0002, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "yanzichunqiu": {
        "title": "晏子春秋", "kind": "ect_krp_jsonl",
        "path": "KR2g0003.jsonl",
        "series_id": "KR2g0003",
        "catalog_work_id": "yanzichunqiu",
        "source_family_id": "yanzichunqiu",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR2g0003, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "yantie_lun": {
        "title": "盐铁论", "kind": "ect_krp_jsonl",
        "path": "KR3a0006.jsonl",
        "series_id": "KR3a0006",
        "catalog_work_id": "yantie_lun",
        "source_family_id": "yantie_lun",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR3a0006, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "wuyue_chunqiu": {
        "title": "吴越春秋", "kind": "ect_krp_jsonl",
        "path": "KR2i0001.jsonl",
        "series_id": "KR2i0001",
        "catalog_work_id": "wuyue_chunqiu",
        "source_family_id": "wuyue_chunqiu",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR2i0001, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "dongguan_hanji": {
        "title": "东观汉记", "kind": "ect_krp_jsonl",
        "path": "KR2d0002.jsonl",
        "series_id": "KR2d0002",
        "catalog_work_id": "dongguan_hanji",
        "source_family_id": "dongguan_hanji",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR2d0002, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "duduan": {
        "title": "独断", "kind": "ect_krp_jsonl",
        "path": "KR3j0024.jsonl",
        "series_id": "KR3j0024",
        "catalog_work_id": "duduan",
        "source_family_id": "duduan",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR3j0024, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "taixuanjing": {
        "title": "太玄经", "kind": "ect_krp_jsonl",
        "path": "KR3g0001.jsonl",
        "series_id": "KR3g0001",
        "catalog_work_id": "taixuanjing",
        "source_family_id": "taixuanjing",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR3g0001, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "dadai_liji": {
        "title": "大戴礼记", "kind": "ect_krp_jsonl",
        "path": "KR1d0076.jsonl",
        "series_id": "KR1d0076",
        "catalog_work_id": "dadai_liji",
        "source_family_id": "dadai_liji",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR1d0076, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "sunzi": {
        "title": "孙子兵法", "kind": "ect_krp_jsonl",
        "path": "KR3b0003.jsonl",
        "series_id": "KR3b0003",
        "catalog_work_id": "sunzi",
        "source_family_id": "sunzi",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR3b0003, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "shuoyuan": {
        "title": "说苑", "kind": "ect_krp_jsonl",
        "path": "KR3a0007.jsonl",
        "series_id": "KR3a0007",
        "catalog_work_id": "shuoyuan",
        "source_family_id": "shuoyuan",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR3a0007, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "ect_alt_kr1j0018": {
        "title": "说文解字", "kind": "ect_krp_jsonl",
        "path": "KR1j0018.jsonl",
        "series_id": "KR1j0018",
        "catalog_work_id": "shuowen_jiezi",
        "source_family_id": "shuowen_jiezi",
        "seed_include": False,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR1j0018, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "shiming": {
        "title": "释名", "kind": "ect_krp_jsonl",
        "path": "KR1j0007.jsonl",
        "series_id": "KR1j0007",
        "catalog_work_id": "shiming",
        "source_family_id": "shiming",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR1j0007, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "ect_alt_kr1c0001": {
        "title": "诗经", "kind": "ect_krp_jsonl",
        "path": "KR1c0001.jsonl",
        "series_id": "KR1c0001",
        "catalog_work_id": "shijing",
        "source_family_id": "shijing",
        "seed_include": False,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR1c0001, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "ect_alt_kr2a0001": {
        "title": "史记", "kind": "ect_krp_jsonl",
        "path": "KR2a0001.jsonl",
        "series_id": "KR2a0001",
        "catalog_work_id": "shiji",
        "source_family_id": "shiji",
        "seed_include": False,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR2a0001, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "shen_jian": {
        "title": "申鉴", "kind": "ect_krp_jsonl",
        "path": "KR3a0011.jsonl",
        "series_id": "KR3a0011",
        "catalog_work_id": "shen_jian",
        "source_family_id": "shen_jian",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR3a0011, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "ect_alt_kr1b0001": {
        "title": "尚书", "kind": "ect_krp_jsonl",
        "path": "KR1b0001.jsonl",
        "series_id": "KR1b0001",
        "catalog_work_id": "shangshu",
        "source_family_id": "shangshu",
        "seed_include": False,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR1b0001, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "shangjunshu": {
        "title": "商君书", "kind": "ect_krp_jsonl",
        "path": "KR3c0004.jsonl",
        "series_id": "KR3c0004",
        "catalog_work_id": "shangjunshu",
        "source_family_id": "shangjunshu",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR3c0004, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "shanhaijing": {
        "title": "山海经", "kind": "ect_krp_jsonl",
        "path": "KR3l0090.jsonl",
        "series_id": "KR3l0090",
        "catalog_work_id": "shanhaijing",
        "source_family_id": "shanhaijing",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR3l0090, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "baihutong": {
        "title": "白虎通", "kind": "ect_krp_jsonl",
        "path": "KR3j0023.jsonl",
        "series_id": "KR3j0023",
        "catalog_work_id": "baihutong",
        "source_family_id": "baihutong",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR3j0023, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "mutianzizhuan": {
        "title": "穆天子传", "kind": "ect_krp_jsonl",
        "path": "KR3l0092.jsonl",
        "series_id": "KR3l0092",
        "catalog_work_id": "mutianzizhuan",
        "source_family_id": "mutianzizhuan",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR3l0092, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "ect_alt_kr1h0001": {
        "title": "孟子", "kind": "ect_krp_jsonl",
        "path": "KR1h0001.jsonl",
        "series_id": "KR1h0001",
        "catalog_work_id": "mengzi",
        "source_family_id": "mengzi",
        "seed_include": False,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR1h0001, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "ect_alt_kr1h0004": {
        "title": "论语", "kind": "ect_krp_jsonl",
        "path": "KR1h0004.jsonl",
        "series_id": "KR1h0004",
        "catalog_work_id": "lunyu",
        "source_family_id": "lunyu",
        "seed_include": False,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR1h0004, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "lunheng": {
        "title": "论衡", "kind": "ect_krp_jsonl",
        "path": "KR3j0080.jsonl",
        "series_id": "KR3j0080",
        "catalog_work_id": "lunheng",
        "source_family_id": "lunheng",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR3j0080, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "liezi": {
        "title": "列子", "kind": "ect_krp_jsonl",
        "path": "KR5c0124.jsonl",
        "series_id": "KR5c0124",
        "catalog_work_id": "liezi",
        "source_family_id": "liezi",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR5c0124, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "ect_alt_kr1d0052": {
        "title": "礼记", "kind": "ect_krp_jsonl",
        "path": "KR1d0052.jsonl",
        "series_id": "KR1d0052",
        "catalog_work_id": "liji",
        "source_family_id": "liji",
        "seed_include": False,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR1d0052, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "guoyu": {
        "title": "国语", "kind": "ect_krp_jsonl",
        "path": "KR2e0001.jsonl",
        "series_id": "KR2e0001",
        "catalog_work_id": "guoyu",
        "source_family_id": "guoyu",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR2e0001, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "kongzi_jiayu": {
        "title": "孔子家语", "kind": "ect_krp_jsonl",
        "path": "KR3a0001.jsonl",
        "series_id": "KR3a0001",
        "catalog_work_id": "kongzi_jiayu",
        "source_family_id": "kongzi_jiayu",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR3a0001, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "gongsunlongzi": {
        "title": "公孙龙子", "kind": "ect_krp_jsonl",
        "path": "KR3j0007.jsonl",
        "series_id": "KR3j0007",
        "catalog_work_id": "gongsunlongzi",
        "source_family_id": "gongsunlongzi",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR3j0007, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "yili": {
        "title": "仪礼", "kind": "ect_krp_jsonl",
        "path": "KR1d0026.jsonl",
        "series_id": "KR1d0026",
        "catalog_work_id": "yili",
        "source_family_id": "yili",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR1d0026, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "yizhoushu": {
        "title": "逸周书", "kind": "ect_krp_jsonl",
        "path": "KR2d0001.jsonl",
        "series_id": "KR2d0001",
        "catalog_work_id": "yizhoushu",
        "source_family_id": "yizhoushu",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR2d0001, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "ect_alt_kr1a0001": {
        "title": "易经", "kind": "ect_krp_jsonl",
        "path": "KR1a0001.jsonl",
        "series_id": "KR1a0001",
        "catalog_work_id": "zhouyi_jing",
        "source_family_id": "zhouyi_jing",
        "seed_include": False,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR1a0001, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "huangdi_neijing": {
        "title": "黄帝内经", "kind": "ect_krp_jsonl",
        "path": "KR3e0001.jsonl",
        "series_id": "KR3e0001",
        "catalog_work_id": "huangdi_neijing",
        "source_family_id": "huangdi_neijing",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR3e0001, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "huainanzi": {
        "title": "淮南子", "kind": "ect_krp_jsonl",
        "path": "KR3j0010.jsonl",
        "series_id": "KR3j0010",
        "catalog_work_id": "huainanzi",
        "source_family_id": "huainanzi",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR3j0010, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "xinyu": {
        "title": "新语", "kind": "ect_krp_jsonl",
        "path": "KR3a0004.jsonl",
        "series_id": "KR3a0004",
        "catalog_work_id": "xinyu",
        "source_family_id": "xinyu",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR3a0004, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "xinjing": {
        "title": "新书", "kind": "ect_krp_jsonl",
        "path": "KR3a0005.jsonl",
        "series_id": "KR3a0005",
        "catalog_work_id": "xinjing",
        "source_family_id": "xinjing",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR3a0005, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "xinlun": {
        "title": "新论", "kind": "ect_krp_jsonl",
        "path": "KR3j0192.jsonl",
        "series_id": "KR3j0192",
        "catalog_work_id": "xinlun",
        "source_family_id": "xinlun",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR3j0192, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "xinxu": {
        "title": "新序", "kind": "ect_krp_jsonl",
        "path": "KR3a0008.jsonl",
        "series_id": "KR3a0008",
        "catalog_work_id": "xinxu",
        "source_family_id": "xinxu",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR3a0008, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "ect_alt_kr1f0001": {
        "title": "孝经", "kind": "ect_krp_jsonl",
        "path": "KR1f0001.jsonl",
        "series_id": "KR1f0001",
        "catalog_work_id": "xiaojing",
        "source_family_id": "xiaojing",
        "seed_include": False,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR1f0001, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "heguanzi": {
        "title": "鹖冠子", "kind": "ect_krp_jsonl",
        "path": "KR3j0006.jsonl",
        "series_id": "KR3j0006",
        "catalog_work_id": "heguanzi",
        "source_family_id": "heguanzi",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR3j0006, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "ect_alt_kr2a0007": {
        "title": "汉书", "kind": "ect_krp_jsonl",
        "path": "KR2a0007.jsonl",
        "series_id": "KR2a0007",
        "catalog_work_id": "hanshu",
        "source_family_id": "hanshu",
        "seed_include": False,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR2a0007, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "han_shi_waizhuan": {
        "title": "韩诗外传", "kind": "ect_krp_jsonl",
        "path": "KR1c0066.jsonl",
        "series_id": "KR1c0066",
        "catalog_work_id": "han_shi_waizhuan",
        "source_family_id": "han_shi_waizhuan",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR1c0066, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "hanji": {
        "title": "汉记", "kind": "ect_krp_jsonl",
        "path": "KR2b0003.jsonl",
        "series_id": "KR2b0003",
        "catalog_work_id": "hanji",
        "source_family_id": "hanji",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR2b0003, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "fengsu_tongyi": {
        "title": "风俗通义", "kind": "ect_krp_jsonl",
        "path": "KR3j0081.jsonl",
        "series_id": "KR3j0081",
        "catalog_work_id": "fengsu_tongyi",
        "source_family_id": "fengsu_tongyi",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR3j0081, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "yangzi_fayan": {
        "title": "法言", "kind": "ect_krp_jsonl",
        "path": "KR3a0009.jsonl",
        "series_id": "KR3a0009",
        "catalog_work_id": "yangzi_fayan",
        "source_family_id": "yangzi_fayan",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR3a0009, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "ect_alt_kr1j0002": {
        "title": "尔雅", "kind": "ect_krp_jsonl",
        "path": "KR1j0002.jsonl",
        "series_id": "KR1j0002",
        "catalog_work_id": "er_ya",
        "source_family_id": "er_ya",
        "seed_include": False,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR1j0002, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "zhonglun": {
        "title": "中论", "kind": "ect_krp_jsonl",
        "path": "KR3a0012.jsonl",
        "series_id": "KR3a0012",
        "catalog_work_id": "zhonglun",
        "source_family_id": "zhonglun",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR3a0012, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "chunqiufanlu": {
        "title": "春秋繁露", "kind": "ect_krp_jsonl",
        "path": "KR1e0122.jsonl",
        "series_id": "KR1e0122",
        "catalog_work_id": "chunqiufanlu",
        "source_family_id": "chunqiufanlu",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR1e0122, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "ect_alt_kr1e0001": {
        "title": "春秋左传", "kind": "ect_krp_jsonl",
        "path": "KR1e0001.jsonl",
        "series_id": "KR1e0001",
        "catalog_work_id": "zuozhuan",
        "source_family_id": "zuozhuan",
        "seed_include": False,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR1e0001, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "ect_alt_kr1e0008": {
        "title": "春秋穀梁传", "kind": "ect_krp_jsonl",
        "path": "KR1e0008.jsonl",
        "series_id": "KR1e0008",
        "catalog_work_id": "guliangzhuan",
        "source_family_id": "guliangzhuan",
        "seed_include": False,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR1e0008, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "ect_alt_kr1e0007": {
        "title": "春秋公羊传", "kind": "ect_krp_jsonl",
        "path": "KR1e0007.jsonl",
        "series_id": "KR1e0007",
        "catalog_work_id": "gongyangzhuan",
        "source_family_id": "gongyangzhuan",
        "seed_include": False,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR1e0007, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "chuci": {
        "title": "楚辞", "kind": "ect_krp_jsonl",
        "path": "KR4a0002.jsonl",
        "series_id": "KR4a0002",
        "catalog_work_id": "chuci",
        "source_family_id": "chuci",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR4a0002, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "zhushu_jinian": {
        "title": "竹书纪年", "kind": "ect_krp_jsonl",
        "path": "KR2b0001.jsonl",
        "series_id": "KR2b0001",
        "catalog_work_id": "zhushu_jinian",
        "source_family_id": "zhushu_jinian",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR2b0001, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "zhoubi_suanjing": {
        "title": "周髀算经", "kind": "ect_krp_jsonl",
        "path": "KR3f0001.jsonl",
        "series_id": "KR3f0001",
        "catalog_work_id": "zhoubi_suanjing",
        "source_family_id": "zhoubi_suanjing",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR3f0001, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "zhouli": {
        "title": "周礼", "kind": "ect_krp_jsonl",
        "path": "KR1d0002.jsonl",
        "series_id": "KR1d0002",
        "catalog_work_id": "zhouli",
        "source_family_id": "zhouli",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR1d0002, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "jiuzhang_suanshu": {
        "title": "九章算术", "kind": "ect_krp_jsonl",
        "path": "KR3f0032.jsonl",
        "series_id": "KR3f0032",
        "catalog_work_id": "jiuzhang_suanshu",
        "source_family_id": "jiuzhang_suanshu",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR3f0032, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "qianfulun": {
        "title": "潜夫论", "kind": "ect_krp_jsonl",
        "path": "KR3a0010.jsonl",
        "series_id": "KR3a0010",
        "catalog_work_id": "qianfulun",
        "source_family_id": "qianfulun",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR3a0010, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
    "zhanguoce": {
        "title": "战国策", "kind": "ect_krp_jsonl",
        "path": "KR2e0003.jsonl",
        "series_id": "KR2e0003",
        "catalog_work_id": "zhanguoce",
        "source_family_id": "zhanguoce",
        "seed_include": True,
        "layer_status": "ECT-KRP Kanseki transcription candidate; CC BY-SA 4.0; keep series ID KR2e0003, attribution and preprocessing lineage; upstream removes paratext/punctuation/whitespace/non-Chinese characters; not a diplomatically verified transcription",
    },
}


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _safe_component(value: str) -> str:
    value = re.sub(r"[^0-9A-Za-z._-]+", "_", value).strip("._")
    return value[:100] or "record"


def _download(url: str) -> bytes:
    with urlopen(url, timeout=60) as response:
        return response.read()


def _gujilab_url(path: str) -> str:
    return GUJILAB_BASE + quote(path, safe="/")


def _cinaclassics_url(path: str) -> str:
    return CINACLASSICS_BASE + quote(path, safe="/")


def _muyen_url(path: str) -> str:
    return MUYEN_BASE + quote(path, safe="/")


def parse_ect_krp_jsonl(raw: bytes, expected_series: str) -> list[dict]:
    """Validate pinned Early Chinese Text Corpus JSONL without rewriting text."""
    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("ECT-KRP source must be valid UTF-8 JSONL") from exc
    checked = []
    seen_ids = set()
    for line_number, line in enumerate(decoded.splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"ECT-KRP line {line_number} is invalid JSON") from exc
        if not isinstance(record, dict):
            raise ValueError(f"ECT-KRP line {line_number} must be an object")
        record_id, series, content = record.get("id"), record.get("series"), record.get("text")
        if not isinstance(record_id, str) or not record_id.strip():
            raise ValueError(f"ECT-KRP line {line_number} has no stable id")
        if record_id in seen_ids:
            raise ValueError(f"duplicate ECT-KRP record id: {record_id}")
        if series != expected_series or not record_id.startswith(expected_series + "_"):
            raise ValueError(f"ECT-KRP record {record_id} belongs to an unexpected series")
        if not isinstance(content, str):
            raise ValueError(f"ECT-KRP record {record_id} has a non-string source text")
        # ECT-KRP contains a small number of explicit empty placeholder records.
        # Keep their stable IDs in the raw source, but do not fabricate M1 text.
        seen_ids.add(record_id)
        checked.append(record)
    if not checked:
        raise ValueError("ECT-KRP source contains no records")
    return checked


def parse_gujilab_records(raw: bytes) -> list[dict]:
    """Decode upstream JSON without altering the content strings."""
    try:
        records = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Gujilab source must be valid UTF-8 JSON") from exc
    if not isinstance(records, list):
        raise ValueError("Gujilab source must contain a JSON array")
    checked = []
    seen_ids = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"record {index} must be an object")
        record_id = record.get("id")
        source = record.get("source")
        content = record.get("content")
        if not isinstance(record_id, str) or not record_id.strip():
            raise ValueError(f"record {index} has no stable upstream id")
        if record_id in seen_ids:
            raise ValueError(f"duplicate upstream record id: {record_id}")
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"record {record_id} has no source title")
        if not isinstance(content, str) or not content:
            raise ValueError(f"record {record_id} has no source content")
        seen_ids.add(record_id)
        checked.append(record)
    return checked


HEXAGRAM_NAMES = (
    "乾", "坤", "屯", "蒙", "需", "讼", "师", "比", "小畜", "履", "泰", "否",
    "同人", "大有", "谦", "豫", "随", "蛊", "临", "观", "噬嗑", "贲", "剥", "复",
    "无妄", "大畜", "颐", "大过", "坎", "离", "咸", "恒", "遁", "大壮", "晋", "明夷",
    "家人", "睽", "蹇", "解", "损", "益", "夬", "姤", "萃", "升", "困", "井",
    "革", "鼎", "震", "艮", "渐", "归妹", "丰", "旅", "巽", "兑", "涣", "节",
    "中孚", "小过", "既济", "未济",
)
TEN_WING_TITLES = (
    "彖传上", "彖传下", "象传上", "象传下", "文言",
    "系辞上", "系辞下", "说卦", "序卦", "杂卦",
)
_BRACKETED_HEXAGRAM = re.compile(r"^\s*《([^》]{1,3})》\s*[：:]")
_PLAIN_HEXAGRAM = re.compile(
    r"^\s*(乾|坤|屯|蒙|需|讼|师|比|小畜|履|泰|否|同人|大有|谦|豫|随|蛊|临|观|"
    r"噬嗑|贲|剥|复|无妄|大畜|颐|大过|坎|离|咸|恒|遁|大壮|晋|明夷|家人|睽|"
    r"蹇|解|损|益|夬|姤|萃|升|困|井|革|鼎|震|艮|渐|归妹|丰|旅|巽|兑|涣|"
    r"节|中孚|小过|既济|未济|遯)\s*[：:]"
)
_CHAPTER_TITLE = re.compile(r"^\s*\d+[.．、]\s*([^\s（(]+)")




_HEXAGRAM_HEADER = re.compile(
    r"《(" + "|".join(
        re.escape(name) for name in sorted(
            (*HEXAGRAM_NAMES, "遯", "习坎"), key=len, reverse=True
        )
    ) + r")》\s*[：:]"
)
_PLAIN_HEXAGRAM_HEADER = re.compile(
    r"(?m)^\s*(" + "|".join(
        re.escape(name) for name in sorted(HEXAGRAM_NAMES, key=len, reverse=True)
    ) + r")\s*[：:]"
)
_WING_MARKER = re.compile(r"《(彖|象|文言)》\s*曰\s*[：:]?")


def extract_ten_wings_records(records: list[dict]) -> dict[str, dict]:
    """Derive ten separately keyed Ten-Wing candidate layers from Gujilab Zhouyi records.

    The source corpus stores 64 hexagrams (with 彖/象 and 文言 fragments embedded)
    plus five separately keyed commentarial records. This routine preserves the
    original source bytes elsewhere and emits ten traceable candidate layers.
    """
    hexagrams: dict[str, dict] = {}
    for record in records:
        content = record.get("content", "")
        matches = [
            (match.start(), match.end(), match.group(1))
            for match in _HEXAGRAM_HEADER.finditer(content)
        ]
        matches.extend(
            (match.start(), match.end(), match.group(1))
            for match in _PLAIN_HEXAGRAM_HEADER.finditer(content)
        )
        matches.sort(key=lambda item: item[0])
        for index, (start, marker_end, raw_title) in enumerate(matches):
            title = {"遯": "遁", "习坎": "坎"}.get(raw_title, raw_title)
            end = matches[index + 1][0] if index + 1 < len(matches) else len(content)
            section = content[start:end].strip()
            marker_matches = list(_WING_MARKER.finditer(section))
            blocks = []
            for marker_index, marker in enumerate(marker_matches):
                block_end = (
                    marker_matches[marker_index + 1].start()
                    if marker_index + 1 < len(marker_matches) else len(section)
                )
                body = section[marker.end():block_end].strip()
                if body:
                    blocks.append({
                        "kind": marker.group(1),
                        "text": f"《{marker.group(1)}》曰：{body}",
                    })
            existing = hexagrams.get(title)
            if existing is None or len(blocks) > len(existing["blocks"]):
                hexagrams[title] = {
                    "record_id": record.get("id"),
                    "blocks": blocks,
                }

    missing_hexagrams = [name for name in HEXAGRAM_NAMES if name not in hexagrams]
    if missing_hexagrams:
        raise ValueError(
            "Ten Wings extraction is missing hexagram sections: "
            + ", ".join(missing_hexagrams)
        )

    wing_parts: dict[str, list[dict]] = {
        "tuan_upper": [], "tuan_lower": [],
        "xiang_upper": [], "xiang_lower": [],
        "wenyan": [],
    }
    tuan_counts = Counter()
    xiang_counts = Counter()
    for index, title in enumerate(HEXAGRAM_NAMES):
        item = hexagrams[title]
        side = "upper" if index < 30 else "lower"
        tuan = [block for block in item["blocks"] if block["kind"] == "彖"]
        xiang = [block for block in item["blocks"] if block["kind"] == "象"]
        wenyan = [block for block in item["blocks"] if block["kind"] == "文言"]
        if not tuan:
            raise ValueError(f"Ten Wings extraction has no 彖传 block for {title}")
        if not xiang:
            raise ValueError(f"Ten Wings extraction has no 象传 block for {title}")
        tuan_counts[side] += len(tuan)
        xiang_counts[side] += len(xiang)
        for block in tuan:
            wing_parts[f"tuan_{side}"].append({
                "hexagram": title,
                "record_id": item["record_id"],
                "text": block["text"],
            })
        for block in xiang:
            wing_parts[f"xiang_{side}"].append({
                "hexagram": title,
                "record_id": item["record_id"],
                "text": block["text"],
            })
        for block in wenyan:
            wing_parts["wenyan"].append({
                "hexagram": title,
                "record_id": item["record_id"],
                "text": block["text"],
            })

    standalone = {
        "系辞上": "xici_upper",
        "系辞下": "xici_lower",
        "说卦": "shuogua",
        "序卦": "xugua",
        "杂卦": "zagua",
    }
    standalone_found = {}
    for record in records:
        chapter = str(record.get("chapter", "")).strip()
        if chapter in standalone:
            key = standalone[chapter]
            if key in standalone_found:
                raise ValueError(f"duplicate standalone Ten Wings chapter: {chapter}")
            content = record.get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError(f"empty standalone Ten Wings chapter: {chapter}")
            standalone_found[key] = {
                "title": chapter,
                "parts": [{
                    "hexagram": None,
                    "record_id": record.get("id"),
                    "text": content.strip(),
                }],
            }

    missing_standalone = set(standalone.values()) - set(standalone_found)
    if missing_standalone:
        raise ValueError(
            "Ten Wings extraction is missing standalone chapters: "
            + ", ".join(sorted(missing_standalone))
        )
    if len(wing_parts["wenyan"]) < 2:
        raise ValueError("Ten Wings extraction must include both 乾 and 坤 文言 fragments")

    specs = {
        "tuan_upper": "彖传上", "tuan_lower": "彖传下",
        "xiang_upper": "象传上", "xiang_lower": "象传下",
        "wenyan": "文言", "xici_upper": "系辞上",
        "xici_lower": "系辞下", "shuogua": "说卦",
        "xugua": "序卦", "zagua": "杂卦",
    }
    output = {}
    for key, title in specs.items():
        parts = wing_parts.get(key)
        if parts is None:
            parts = standalone_found[key]["parts"]
        if not parts:
            raise ValueError(f"Ten Wings extraction produced an empty wing: {title}")
        text_parts = []
        parent_ids = []
        for part in parts:
            prefix = f"《{part['hexagram']}》\n" if part["hexagram"] else ""
            text_parts.append(prefix + part["text"])
            if part["record_id"] and part["record_id"] not in parent_ids:
                parent_ids.append(part["record_id"])
        output[key] = {
            "title": title,
            "content": "\n\n".join(text_parts),
            "parent_record_ids": parent_ids,
            "part_count": len(parts),
        }
    output["_audit"] = {
        "unique_hexagrams": len(hexagrams),
        "tuan_upper_blocks": tuan_counts["upper"],
        "tuan_lower_blocks": tuan_counts["lower"],
        "xiang_upper_blocks": xiang_counts["upper"],
        "xiang_lower_blocks": xiang_counts["lower"],
        "wenyan_fragments": len(wing_parts["wenyan"]),
        "separately_keyed_wings": 5,
        "total_wings": 10,
        "gold_admitted": False,
        "training_eligible": False,
    }
    return output


def audit_zhouyi_source_records(records: list[dict]) -> dict:
    """Audit record boundaries, hexagram coverage, Ten-Wing layering and witness metadata."""
    occurrences: list[tuple[str, str]] = []
    merged_records = []
    metadata_mismatches = []
    explicit_wings = set()
    markers = {"彖": 0, "象": 0, "文言": 0}
    edition_fields = {
        "edition", "edition_id", "witness", "witness_id",
        "page_locator", "page", "source_url", "imprint",
    }
    present_fields = set()
    for record in records:
        record_id = record.get("id", "")
        content = record.get("content", "")
        chapter = str(record.get("chapter", ""))
        chapter_match = _CHAPTER_TITLE.match(chapter)
        metadata_title = chapter_match.group(1) if chapter_match else chapter.strip() or None
        if metadata_title in TEN_WING_TITLES:
            explicit_wings.add(metadata_title)
        titles = []
        for line in content.splitlines():
            match = _BRACKETED_HEXAGRAM.match(line)
            if match:
                title = match.group(1)
                if title == "习坎":
                    title = "坎"
                elif title == "遯":
                    title = "遁"
                if title in HEXAGRAM_NAMES:
                    titles.append(title)
                continue
            match = _PLAIN_HEXAGRAM.match(line)
            if match:
                title = match.group(1)
                titles.append("遁" if title == "遯" else title)
        occurrences.extend((title, record_id) for title in titles)
        if len(titles) > 1:
            merged_records.append({
                "record_id": record_id,
                "metadata_chapter": metadata_title,
                "embedded_hexagrams": titles,
            })
        if metadata_title in HEXAGRAM_NAMES and titles and titles[0] != metadata_title:
            metadata_mismatches.append({
                "record_id": record_id,
                "metadata_chapter": metadata_title,
                "first_embedded_hexagram": titles[0],
            })
        for key in edition_fields:
            if record.get(key) not in (None, ""):
                present_fields.add(key)
        for marker in markers:
            markers[marker] += len(re.findall(rf"《{marker}》曰", content))
    counts = Counter(title for title, _ in occurrences)
    duplicates = {
        title: [record_id for found, record_id in occurrences if found == title]
        for title, count in counts.items() if count > 1
    }
    found = set(counts)
    missing = [title for title in HEXAGRAM_NAMES if title not in found]
    missing_wings = [title for title in TEN_WING_TITLES if title not in explicit_wings]
    return {
        "status": (
            "requires_record_repair_and_witness_review"
            if duplicates or merged_records or metadata_mismatches or missing
            or edition_fields - present_fields
            else "candidate_requires_independent_human_review"
        ),
        "record_count": len(records),
        "hexagram_title_occurrences": len(occurrences),
        "unique_hexagrams": len(found),
        "missing_hexagrams": missing,
        "duplicate_hexagrams": duplicates,
        "merged_records": merged_records,
        "metadata_mismatches": metadata_mismatches,
        "explicit_ten_wing_chapters": sorted(explicit_wings),
        "ten_wing_titles_not_separate": missing_wings,
        "embedded_wing_markers": markers,
        "missing_edition_witness_fields": sorted(edition_fields - present_fields),
        "gold_admitted": False,
        "training_eligible": False,
    }


def stage_gujilab_work(
    work_id: str,
    spec: dict,
    output_dir: Path,
    ingestor: SQLiteEvidenceIngestor | None,
    fetcher: Callable[[str], bytes] = _download,
) -> dict:
    """Stage every exact record and ingest one offset-addressable M1 document per work."""
    url = _gujilab_url(spec["path"])
    raw = fetcher(url)
    raw_digest = sha256_bytes(raw)
    records = parse_gujilab_records(raw)
    raw_dir = output_dir / "upstream_raw" / "gujilab"
    text_dir = output_dir / "candidate_text" / "gujilab" / work_id
    raw_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / _safe_component(Path(spec["path"]).name)
    raw_path.write_bytes(raw)

    artifacts = []
    m1_parts: list[bytes] = []
    m1_document_id = f"upstream-candidate:gujilab:{work_id}:{raw_digest[:16]}"
    m1_offset = 0
    for record in records:
        text_bytes = record["content"].encode("utf-8")
        text_digest = sha256_bytes(text_bytes)
        record_key = _safe_component(record["id"])
        text_path = text_dir / f"{record_key}-{text_digest[:12]}.txt"
        text_path.write_bytes(text_bytes)
        separator = b"\n" if m1_parts else b""
        m1_offset += len(separator)
        m1_byte_start = m1_offset
        m1_byte_end = m1_byte_start + len(text_bytes)
        m1_parts.extend(([separator] if separator else []) + [text_bytes])
        m1_offset = m1_byte_end
        artifacts.append({
            "upstream_record_id": record["id"],
            "source_title": record["source"],
            "chapter": record.get("chapter"),
            "subchapter": record.get("subchapter"),
            "section": record.get("section"),
            "upstream_metadata": {
                key: value
                for key, value in record.items()
                if key not in {"id", "source", "content"}
            },
            "text_path": str(text_path),
            "text_sha256": text_digest,
            "utf8_bytes": len(text_bytes),
            "m1_document_id": m1_document_id if ingestor is not None else None,
            "m1_byte_start": m1_byte_start,
            "m1_byte_end": m1_byte_end,
            "m1_span_sha256": text_digest,
            "gold_admitted": False,
        })
    if ingestor is not None and m1_parts:
        ingestor.ingest(
            m1_document_id,
            f"{url}#work={work_id}&records={len(records)}",
            io.BytesIO(b"".join(m1_parts)),
        )
    result = {
        "work_id": work_id,
        "catalog_work_id": spec.get("catalog_work_id", work_id),
        "title": spec["title"],
        "source_family": "gujilab",
        "source_family_id": spec.get("source_family_id", work_id),
        "seed_include": spec.get("seed_include", True),
        "status": "upstream_candidate_requires_review",
        "layer_status": spec["layer_status"],
        "upstream_url": url,
        "upstream_commit": GUJILAB_COMMIT,
        "upstream_raw_path": str(raw_path),
        "upstream_raw_sha256": raw_digest,
        "upstream_license_declaration": "CC0-1.0 (upstream dataset declaration; source-level lineage remains recorded per work)",
        "m1_document_id": m1_document_id if ingestor is not None else None,
        "m1_document_bytes": m1_offset,
        "records": artifacts,
        "gold_admitted": False,
        "training_eligible": False,
    }
    if work_id == "zhouyi_jing":
        result["source_quality_audit"] = audit_zhouyi_source_records(records)
    if work_id == "shuowen_jiezi":
        result["source_quality_audit"] = {
            "record_count": len(records),
            "placeholder_records": sum("□" in item["content"] for item in records),
            "placeholder_policy": "preserve all raw source records in M1; exclude placeholder-bearing records from the provisional source-text seed",
            "gold_admitted": False,
            "training_eligible": False,
        }
    return result

def stage_derived_ten_wings_work(
    work_id: str,
    spec: dict,
    output_dir: Path,
    ingestor: SQLiteEvidenceIngestor | None,
    fetcher: Callable[[str], bytes] = _download,
) -> dict:
    """Extract ten separate Ten-Wing candidate layers from the pinned Gujilab Zhouyi corpus."""
    url = _gujilab_url(spec["path"])
    raw = fetcher(url)
    records = parse_gujilab_records(raw)
    wings = extract_ten_wings_records(records)
    raw_digest = sha256_bytes(raw)
    raw_dir = output_dir / "upstream_raw" / "gujilab"
    text_dir = output_dir / "candidate_text" / "gujilab_ten_wings" / work_id
    raw_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / _safe_component(Path(spec["path"]).name)
    raw_path.write_bytes(raw)
    artifacts = []
    for wing_key in (
        "tuan_upper", "tuan_lower", "xiang_upper", "xiang_lower",
        "wenyan", "xici_upper", "xici_lower", "shuogua", "xugua", "zagua",
    ):
        wing = wings[wing_key]
        text_bytes = wing["content"].encode("utf-8")
        digest = sha256_bytes(text_bytes)
        text_path = text_dir / f"{wing_key}-{digest[:12]}.txt"
        text_path.write_bytes(text_bytes)
        document_id = (
            f"upstream-candidate:gujilab-ten-wings:{work_id}:"
            f"{wing_key}:{digest[:16]}"
        )
        if ingestor is not None:
            ingestor.ingest(
                document_id,
                f"{url}#derived-wing={wing_key}",
                io.BytesIO(text_bytes),
            )
        artifacts.append({
            "wing_key": wing_key,
            "title": wing["title"],
            "parent_record_ids": wing["parent_record_ids"],
            "source_part_count": wing["part_count"],
            "text_path": str(text_path),
            "text_sha256": digest,
            "utf8_bytes": len(text_bytes),
            "m1_document_id": document_id if ingestor is not None else None,
            "gold_admitted": False,
        })
    return {
        "work_id": work_id,
        "title": spec["title"],
        "source_family": "gujilab_ten_wings",
        "status": "upstream_candidate_requires_review",
        "layer_status": spec["layer_status"],
        "upstream_url": url,
        "upstream_commit": GUJILAB_COMMIT,
        "upstream_raw_path": str(raw_path),
        "upstream_raw_sha256": raw_digest,
        "upstream_license_declaration": "CC0-1.0 (derived candidate layers from the Gujilab declared output source; textual-layer review required)",
        "derived_from_work_id": "zhouyi_jing",
        "derived_from_source_records": len(records),
        "upstream_processing_note": (
            "Ten Wings are extracted into ten separate candidate layers from the pinned "
            "Gujilab Zhouyi records: 64 hexagram sections supply 彖传/象传/文言 fragments; "
            "five separately keyed records supply 系辞上下、说卦、序卦、杂卦. "
            "Original source bytes and parent record IDs are retained."
        ),
        "source_quality_audit": wings["_audit"],
        "records": artifacts,
        "gold_admitted": False,
        "training_eligible": False,
    }


def _ect_krp_url(path: str) -> str:
    return ECT_KRP_BASE + quote(path, safe="/")


def stage_ect_krp_work(
    work_id: str,
    spec: dict,
    output_dir: Path,
    ingestor: SQLiteEvidenceIngestor | None,
    fetcher: Callable[[str], bytes] = _download,
) -> dict:
    """Stage CC BY-SA 4.0 text with attribution as one offset-addressable M1 document."""
    url = _ect_krp_url(spec["path"])
    raw = fetcher(url)
    records = parse_ect_krp_jsonl(raw, spec["series_id"])
    raw_digest = sha256_bytes(raw)
    raw_dir = output_dir / "upstream_raw" / "ect_krp"
    text_dir = output_dir / "candidate_text" / "ect_krp" / work_id
    raw_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / Path(spec["path"]).name
    raw_path.write_bytes(raw)
    artifacts = []
    m1_parts: list[bytes] = []
    m1_document_id = f"upstream-candidate:ect-krp:{work_id}:{raw_digest[:16]}"
    m1_offset = 0
    empty_record_ids = []
    for record in records:
        if not record["text"].strip():
            empty_record_ids.append(record["id"])
            continue
        text_bytes = record["text"].encode("utf-8")
        text_digest = sha256_bytes(text_bytes)
        record_key = _safe_component(record["id"])
        text_path = text_dir / f"{record_key}-{text_digest[:12]}.txt"
        text_path.write_bytes(text_bytes)
        separator = b"\n" if m1_parts else b""
        m1_offset += len(separator)
        m1_byte_start = m1_offset
        m1_byte_end = m1_byte_start + len(text_bytes)
        m1_parts.extend(([separator] if separator else []) + [text_bytes])
        m1_offset = m1_byte_end
        artifacts.append({
            "upstream_record_id": record["id"],
            "upstream_series_id": record["series"],
            "text_path": str(text_path),
            "text_sha256": text_digest,
            "utf8_bytes": len(text_bytes),
            "m1_document_id": m1_document_id if ingestor is not None else None,
            "m1_byte_start": m1_byte_start,
            "m1_byte_end": m1_byte_end,
            "m1_span_sha256": text_digest,
            "gold_admitted": False,
        })
    if ingestor is not None and m1_parts:
        ingestor.ingest(
            m1_document_id,
            f"{url}#work={work_id}&series={spec['series_id']}&records={len(records)}",
            io.BytesIO(b"".join(m1_parts)),
        )
    return {
        "work_id": work_id,
        "catalog_work_id": spec.get("catalog_work_id", work_id),
        "title": spec["title"],
        "source_family": "ect_krp",
        "source_family_id": spec.get("source_family_id", work_id),
        "seed_include": spec.get("seed_include", True),
        "status": "upstream_candidate_requires_review",
        "layer_status": spec["layer_status"],
        "upstream_url": url,
        "upstream_commit": ECT_KRP_COMMIT,
        "upstream_raw_path": str(raw_path),
        "upstream_raw_sha256": raw_digest,
        "upstream_license_declaration": "CC BY-SA 4.0 (ECT-KRP README and LICENSE)",
        "upstream_attribution": [
            "Early Chinese Texts from the Kanseki Repository (direct-phonology/ect-krp)",
            "Kanseki Repository (kanripo)",
        ],
        "upstream_processing_note": (
            "Upstream says it removes paratext, punctuation, whitespace and non-Chinese "
            "characters. This is a candidate transcription, not proof that every inline "
            "annotation or textual-layer issue has been resolved."
        ),
        "m1_document_id": m1_document_id if ingestor is not None else None,
        "m1_document_bytes": m1_offset,
        "source_record_count": len(records),
        "empty_record_count": len(empty_record_ids),
        "empty_record_ids": empty_record_ids,
        "records": artifacts,
        "gold_admitted": False,
        "training_eligible": False,
    }

def stage_cinaclassics_work(
    work_id: str,
    spec: dict,
    output_dir: Path,
    fetcher: Callable[[str], bytes] = _download,
) -> dict:
    url = _cinaclassics_url(spec["path"])
    raw = fetcher(url)
    try:
        raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Cinaclassics file is not valid UTF-8: {spec['path']}") from exc
    digest = sha256_bytes(raw)
    target_dir = output_dir / "rights_pending" / "cinaclassics" / work_id
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / Path(spec["path"]).name
    target.write_bytes(raw)
    return {
        "work_id": work_id,
        "title": spec["title"],
        "status": "quarantined_rights_pending",
        "layer_status": spec["layer_status"],
        "upstream_url": url,
        "upstream_commit": CINACLASSICS_COMMIT,
        "upstream_raw_path": str(target),
        "upstream_raw_sha256": digest,
        "upstream_license_declaration": "not_found_in_repository_usage_notice",
        "rights_action": "quarantined_only_not_ingested_not_training_eligible",
        "gold_admitted": False,
        "training_eligible": False,
    }


def stage_restricted_json_work(
    work_id: str,
    spec: dict,
    output_dir: Path,
    fetcher: Callable[[str], bytes] = _download,
) -> dict:
    """Quarantine a separately structured source whose license is restrictive."""
    url = _muyen_url(spec["path"])
    raw = fetcher(url)
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Ten Wings source must be valid UTF-8 JSON") from exc
    expected_wings = {
        "tuan_upper", "tuan_lower", "xiang_upper", "xiang_lower",
        "xici_upper", "xici_lower", "wenyan", "shuogua", "xugua", "zagua",
    }
    wings = payload.get("wings") if isinstance(payload, dict) else None
    if (
        not isinstance(wings, dict)
        or set(wings) != expected_wings
        or payload.get("total_wings") != 10
    ):
        raise ValueError("Ten Wings source must contain the ten separately keyed wings")
    if any(
        not isinstance(item, dict)
        or not isinstance(item.get("content"), str)
        or not item["content"].strip()
        for item in wings.values()
    ):
        raise ValueError("each Ten Wings entry must contain non-empty source content")
    digest = sha256_bytes(raw)
    target_dir = output_dir / "rights_pending" / "muyen-decoding-iching" / work_id
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / Path(spec["path"]).name
    target.write_bytes(raw)
    return {
        "work_id": work_id,
        "title": spec["title"],
        "status": "quarantined_license_restricted",
        "layer_status": spec["layer_status"],
        "upstream_url": url,
        "upstream_commit": MUYEN_COMMIT,
        "upstream_raw_path": str(target),
        "upstream_raw_sha256": digest,
        "upstream_license_declaration": "CC BY-NC-SA 4.0",
        "source_attribution_declared_by_upstream": payload.get("source"),
        "separately_keyed_wings": sorted(wings),
        "rights_action": "quarantined_only_not_m1_ingested_not_training_eligible",
        "gold_admitted": False,
        "training_eligible": False,
    }


def build_candidate_manifest(
    output_dir: Path,
    *,
    include_work_ids: set[str] | None = None,
    ingestor: SQLiteEvidenceIngestor | None = None,
    fetcher: Callable[[str], bytes] = _download,
) -> dict:
    selected = include_work_ids or set(WORK_SOURCES)
    unknown = selected - set(WORK_SOURCES)
    if unknown:
        raise ValueError(f"unknown work IDs: {', '.join(sorted(unknown))}")
    works = []
    for work_id, spec in WORK_SOURCES.items():
        if work_id not in selected:
            continue
        if spec["kind"] == "blocked":
            works.append({
                "work_id": work_id,
                "title": spec["title"],
                "status": "blocked_upstream_layer_separation",
                "reason": spec["reason"],
                "related_upstream_url": _gujilab_url(spec["path"]),
                "gold_admitted": False,
                "training_eligible": False,
            })
        elif spec["kind"] == "gujilab_json":
            works.append(stage_gujilab_work(
                work_id, spec, output_dir, ingestor, fetcher
            ))
        elif spec["kind"] == "derived_ten_wings":
            works.append(stage_derived_ten_wings_work(
                work_id, spec, output_dir, ingestor, fetcher
            ))
        elif spec["kind"] == "ect_krp_jsonl":
            works.append(stage_ect_krp_work(
                work_id, spec, output_dir, ingestor, fetcher
            ))
        elif spec["kind"] == "cinaclassics_markdown":
            works.append(stage_cinaclassics_work(
                work_id, spec, output_dir, fetcher
            ))
        elif spec["kind"] == "restricted_json":
            works.append(stage_restricted_json_work(
                work_id, spec, output_dir, fetcher
            ))
        else:
            raise ValueError(f"unsupported source kind for {work_id}")
    return {
        "schema_version": "1.0",
        "dataset_id": "zhouyi-ai.upstream-classical-gold-candidates-v1",
        "status": "candidate_acquisition_only",
        "policy": {
            "upstream_text_is_gold": False,
            "gold_admitted": False,
            "training_eligible": False,
            "m1_ingest_for_cc0_or_cc_by_sa_declared_candidate_text": True,
            "ect_krp_cc_by_sa_requires_attribution_and_share_alike": True,
            "cinaclassics_rights_pending_is_quarantined_and_not_m1_ingested": True,
            "muyen_cc_by_nc_sa_is_quarantined_and_not_m1_ingested": True,
            "require_edition_textual_layer_and_rights_review": True,
            "require_existing_m1_m2_m19_m62_admission_path": True,
            "never_promote_without_independent_review_and_adjudication": True,
        },
        "upstream_revisions": {
            "gujilab_chinese_classical_corpus": GUJILAB_COMMIT,
            "cinagroup_cinaclassics": CINACLASSICS_COMMIT,
            "muyen_decoding_iching": MUYEN_COMMIT,
            "ect_krp": ECT_KRP_COMMIT,
        },
        "works": works,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path(".cache/upstream-classical-gold"),
    )
    parser.add_argument(
        "--m1-db", type=Path,
        default=Path(".cache/upstream-classical-gold/m1-evidence.sqlite3"),
    )
    parser.add_argument(
        "--skip-m1", action="store_true",
        help="Stage source files only; do not write candidate text into M1.",
    )
    parser.add_argument(
        "--only", nargs="*", choices=sorted(WORK_SOURCES),
        help="Optional subset of work IDs; defaults to all 95 candidates.",
    )
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ingestor = None
    if not args.skip_m1:
        args.m1_db.parent.mkdir(parents=True, exist_ok=True)
        ingestor = SQLiteEvidenceIngestor(args.m1_db)
    manifest = build_candidate_manifest(
        args.output_dir,
        include_work_ids=set(args.only) if args.only else None,
        ingestor=ingestor,
    )
    manifest_path = args.output_dir / "candidate_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    counts = {}
    for work in manifest["works"]:
        counts[work["status"]] = counts.get(work["status"], 0) + 1
    print(json.dumps({
        "manifest": str(manifest_path),
        "works": len(manifest["works"]),
        "statuses": counts,
        "gold_admitted": 0,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
