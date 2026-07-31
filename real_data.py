"""
팀원(euna) 브랜치에서 가져온 실 데이터 로더.

- customer_persona.csv: 마이데이터 연동을 가정한 100명 페르소나 -> FinanceInfo
  (실 서비스 UI의 페르소나 선택 기능은 이미 제거됨. 여기서는 스모크테스트/QA 용도로만 사용)
- data/raw/*_jongno_sample.csv: 종로구 실거래가 샘플(filter_jongno.py 산출물) -> Listing
  (data.py의 더미 매물과 병행해서 실제 서비스 데이터로 사용)
"""
from __future__ import annotations

import csv
import os
from typing import List, Optional, TypedDict

from models import FinanceInfo, Listing

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_PERSONA_CSV = os.path.join(_BASE_DIR, "data", "mock", "customer_persona.csv")
_RAW_DIR = os.path.join(_BASE_DIR, "data", "raw")

_JONGNO_FILES = [
    ("apt_rent_jongno_sample.csv", "JONGNO_APT"),
    ("offi_rent_jongno_sample.csv", "JONGNO_OFFI"),
    ("rh_rent_jongno_sample.csv", "JONGNO_RH"),
    ("sh_rent_jongno_sample.csv", "JONGNO_SH"),
]

# 페르소나의 자산군별 보유 비율 중 가장 큰 항목을 그 사람의 투자 성향으로 간주해
# INVESTMENT_RETURN_RATE_BY_PRODUCT 카테고리 평균을 그대로 재사용한다.
# (개인별 1회성 실현 수익률(투자수익률_퍼센트)은 확률적 노이즈라 기대수익률로 쓰지 않기로 한 결정 유지 -
#  대신 "무엇에 얼마나 배분했는지"라는 사실 정보만 개인화 재료로 사용)
_INVESTMENT_CATEGORY_COLUMNS = [
    ("투자_예금비율", "예금/적금"),
    ("투자_채권비율", "채권형"),
    ("투자_국내주식비율", "국내주식형"),
    ("투자_해외주식비율", "해외주식형(S&P500 등)"),
]


class PersonaRecord(TypedDict):
    customer_id: str
    finance_info: FinanceInfo


def _to_int(s: Optional[str], default: int = 0) -> int:
    s = (s or "").strip()
    if not s:
        return default
    try:
        return int(float(s))
    except ValueError:
        return default


def _to_float(s: Optional[str], default: float = 0.0) -> float:
    s = (s or "").strip()
    if not s:
        return default
    try:
        return float(s)
    except ValueError:
        return default


def _dominant_investment_category(row: dict) -> Optional[str]:
    best_label, best_ratio = None, 0.0
    for col, label in _INVESTMENT_CATEGORY_COLUMNS:
        ratio = _to_float(row.get(col))
        if ratio > best_ratio:
            best_label, best_ratio = label, ratio
    return best_label


def load_persona_finance_infos() -> List[PersonaRecord]:
    """customer_persona.csv의 100명을 FinanceInfo로 변환 (스모크테스트용)."""
    records: List[PersonaRecord] = []
    with open(_PERSONA_CSV, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            annual_income = _to_int(row["연소득_부부합산_만원"])
            finance_info = FinanceInfo(
                age=_to_int(row["연령"]),
                monthly_income=round(annual_income / 12),
                monthly_expense=_to_int(row["월고정지출_만원"]),
                liquid_assets=_to_int(row["보유자산_목돈_만원"]),
                # CB사 신용등급 데이터가 CSV에 없어 임시 기본값 사용 (알려진 한계, TECHNICAL_SPEC 참고)
                credit_score_band="보통",
                # 총투자금액_만원은 누적 목돈이지 매달 적립하는 흐름이 아니라 월 단위로 환산할 근거가 없음
                # -> 0으로 두어 대출 vs 기회비용 비교(compare_loan_vs_opportunity_cost) 대상에서 자연히 제외됨
                monthly_recurring_investment=0,
                investment_product_type=_dominant_investment_category(row),
                existing_debt_monthly_payment=0,
            )
            records.append({"customer_id": row["고객ID"], "finance_info": finance_info})
    return records


def load_jongno_listings() -> List[Listing]:
    """data/raw/*_jongno_sample.csv (filter_jongno.py 산출물) -> Listing 리스트 (종로구 실거래가 60건)."""
    listings: List[Listing] = []
    for filename, id_prefix in _JONGNO_FILES:
        path = os.path.join(_RAW_DIR, filename)
        with open(path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader, start=1):
                house_type = row["house_type"]
                name = (row.get("name") or "").strip()
                umd = (row.get("umd") or "").strip()
                deposit = _to_int(row["deposit"])
                monthly_rent = _to_int(row["monthly_rent"])
                size_m2 = _to_float(row["size_m2"])
                built_year = _to_int(row.get("built_year"))
                floor = _to_int(row.get("floor"))

                desc_parts = [house_type]
                if name:
                    desc_parts.append(f"'{name}'")
                desc_parts.append(f"{size_m2}㎡")
                if built_year:
                    desc_parts.append(f"{built_year}년 건축")
                if floor:
                    desc_parts.append(f"{floor}층")
                desc_parts.append("(국토부 실거래가 기준)")

                listings.append(Listing(
                    id=f"{id_prefix}_{i:02d}",
                    region=f"서울 종로구 {umd}".strip(),
                    deposit=deposit,
                    monthly_rent=monthly_rent,
                    size_m2=size_m2,
                    admin_fee=0,  # 실거래가 데이터엔 관리비 정보가 없음 (공공데이터 한계, 기본값 0 = 필터에서 항상 통과)
                    lease_type="전세" if monthly_rent == 0 else "월세",
                    description=" ".join(desc_parts),
                    built_year=built_year,
                    floor=floor,
                ))
    return listings
