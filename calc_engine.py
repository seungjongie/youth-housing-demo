"""
청년 주거 금융 도우미 - 계산 엔진
문서 섹션 2 (단계별 상세 계산 및 판정 로직)의 모든 수식/판정을 순수 파이썬으로 구현.
LLM은 이 모듈의 함수를 절대 대체하지 않는다 (할루시네이션 방지 원칙).
"""
from __future__ import annotations
import re
from functools import lru_cache
from typing import List, Optional, Set, Tuple
from models import (
    FinanceInfo, HousingPreference, Listing,
    BUTTIMOK_RATE_BANDS, BUTTIMOK_MAX_INCOME, BUTTIMOK_LIMIT_RATIO, BUTTIMOK_LIMIT_MAX,
    BUTTIMOK_PREFER_CAP,
    KB_JEONSE_RATE, KB_JEONSE_LIMIT_RATIO, KB_JEONSE_LIMIT_MAX,
    BOJEUNGBU_DEPOSIT_LIMIT, BOJEUNGBU_DEPOSIT_RATE, BOJEUNGBU_RENT_LIMIT_MONTHLY,
    BOJEUNGBU_RENT_FREE_LIMIT, BOJEUNGBU_RENT_RATE_OVER, BOJEUNGBU_HOUSE_SIZE_MAX,
    BOJEUNGBU_HOUSE_DEPOSIT_MAX, BOJEUNGBU_HOUSE_RENT_MAX,
    KB_WOLSE_LIMIT, KB_WOLSE_BASE_RATE, KB_WOLSE_INTEREST_SUPPORT, KB_WOLSE_RATE_BY_CREDIT,
    MAX_UPSELL_DEPOSIT_RATIO, MAX_UPSELL_RENT_RATIO,
    DSR_WARNING_RATIO, SEMANTIC_MATCH_THRESHOLD, CLAUSE_MATCH_THRESHOLD, YOUTH_AGE_MIN, YOUTH_AGE_MAX,
    EMBEDDING_MODEL_NAME, INVESTMENT_RETURN_RATE_BY_PRODUCT,
)
from regions import SEOUL_DISTRICTS, SEOUL_DISTRICT_ADJACENCY


# ---------------------------------------------------------------------------
# 2-1. 적정 예산 산출
# ---------------------------------------------------------------------------

def calculate_affordable_budget(finance_info: FinanceInfo) -> dict:
    income = finance_info.get("monthly_income", 0) or 0
    expense = finance_info.get("monthly_expense", 0) or 0
    liquid_assets = finance_info.get("liquid_assets", 0) or 0

    free_cash = income - expense
    recommended_monthly_rent = round(free_cash * 0.3) if free_cash > 0 else 0
    affordable_deposit_max = liquid_assets + (income * 12 * 3.0)

    return {
        "free_cash": free_cash,
        "recommended_monthly_rent": recommended_monthly_rent,
        "affordable_deposit_max": round(affordable_deposit_max),
    }


# ---------------------------------------------------------------------------
# 2-2. 정형 조건 필터 (Hard Filter)
# 조건별로 함수를 분리해두면, "이 조건 하나만 없다면 통과했을까?"를 그대로 재사용할 수 있다
# (suggest_relaxation의 "정확히 N만원만 부족합니다" 계산에 사용).
# ---------------------------------------------------------------------------

def _check_region(listing: Listing, preference: HousingPreference) -> bool:
    regions = preference.get("region")
    return not regions or any(gu in listing.get("region", "") for gu in regions)


def _check_min_size(listing: Listing, preference: HousingPreference) -> bool:
    return not preference.get("min_size") or listing.get("size_m2", 0) >= preference["min_size"]


def _check_max_admin_fee(listing: Listing, preference: HousingPreference) -> bool:
    return preference.get("max_admin_fee") is None or listing.get("admin_fee", 0) <= preference["max_admin_fee"]


def _check_deposit(listing: Listing, preference: HousingPreference) -> bool:
    return preference.get("deposit") is None or listing.get("deposit", 0) <= preference["deposit"]


def _check_monthly_rent(listing: Listing, preference: HousingPreference) -> bool:
    if preference.get("lease_type") != "월세":
        return True
    return preference.get("monthly_rent") is None or listing.get("monthly_rent", 0) <= preference["monthly_rent"]


_HARD_FILTER_CHECKS = {
    "region": _check_region,
    "min_size": _check_min_size,
    "max_admin_fee": _check_max_admin_fee,
    "deposit": _check_deposit,
    "monthly_rent": _check_monthly_rent,
}


def passes_hard_filter(listing: Listing, preference: HousingPreference) -> bool:
    return all(check(listing, preference) for check in _HARD_FILTER_CHECKS.values())


def _passes_all_except(listing: Listing, preference: HousingPreference, exclude: str) -> bool:
    """exclude로 지정한 조건 하나만 빼고 나머지 Hard Filter를 통과하는지 확인"""
    return all(check(listing, preference) for field, check in _HARD_FILTER_CHECKS.items() if field != exclude)


# ---------------------------------------------------------------------------
# 2-3. 비정형 조건 매칭 (Semantic Search)
# 하이브리드 방식: "OO 제외/빼고/말고"류 부정 조건은 키워드로 먼저 하드 제외하고,
# 남은 긍정적 취향 문구만 임베딩 코사인 유사도로 비교한다.
# (bi-encoder 코사인 유사도는 부정문을 잘 구분하지 못해 부정 조건은 임베딩에 맡기지 않는다.)
# ---------------------------------------------------------------------------

_embedding_model = None  # 지연 로딩 (첫 호출 시에만 모델 다운로드/로드)

_NEGATION_TRIGGERS = ["제외", "빼고", "말고", "아닌", "없이", "안되는", "안 되는", "불가"]
_NEGATION_PATTERN = re.compile(r"([가-힣A-Za-z0-9]+)\s*(?:" + "|".join(_NEGATION_TRIGGERS) + r")")


def _get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedding_model


@lru_cache(maxsize=512)
def _embed_text(text: str) -> Tuple[float, ...]:
    """텍스트 -> 정규화된(unit-norm) 임베딩 벡터. 동일 텍스트 재계산 방지를 위해 캐싱."""
    model = _get_embedding_model()
    vector = model.encode(text, normalize_embeddings=True)
    return tuple(float(x) for x in vector)


def _split_conditions(text: str) -> Tuple[List[str], List[str]]:
    """자유 텍스트를 (긍정 조건 문구 리스트, 하드 제외 키워드 리스트)로 분리 (규칙 기반)"""
    excluded_terms: List[str] = []
    positive_clauses: List[str] = []

    for raw_clause in re.split(r"[,\n]", text):
        clause = raw_clause.strip()
        if not clause:
            continue
        match = _NEGATION_PATTERN.search(clause)
        if match:
            excluded_terms.append(match.group(1))
            remainder = _NEGATION_PATTERN.sub("", clause).strip()
            if remainder:
                positive_clauses.append(remainder)
        else:
            positive_clauses.append(clause)

    return positive_clauses, excluded_terms


def compute_semantic_match_detail(listing: Listing, preference: HousingPreference) -> dict:
    """
    compute_semantic_match_score()의 근거(왜 이 점수가 나왔는지)까지 함께 반환하는 버전.
    UI에서 "매칭 근거"를 보여주기 위해 추가 — 점수 계산 로직 자체는 기존과 동일하다.

    반환: {"score": 0~1, "excluded_by": 하드 제외를 유발한 부정 키워드(없으면 None),
           "positive_text": 긍정 취향으로 실제 비교에 쓰인 문구(없으면 None)}
    """
    text = (preference.get("unstructured_conditions") or "").strip()
    description = listing.get("description", "")

    if not text:
        return {"score": 1.0, "excluded_by": None, "positive_text": None}

    positive_clauses, excluded_terms = _split_conditions(text)

    for term in excluded_terms:
        if term and term in description:
            return {"score": 0.0, "excluded_by": term, "positive_text": None}

    if not positive_clauses:
        return {"score": 1.0, "excluded_by": None, "positive_text": None}

    positive_text = " ".join(positive_clauses)
    vec_a = _embed_text(positive_text)
    vec_b = _embed_text(description)
    score = sum(a * b for a, b in zip(vec_a, vec_b))  # 두 벡터 모두 unit-norm -> 내적 = 코사인 유사도
    return {"score": max(0.0, min(1.0, score)), "excluded_by": None, "positive_text": positive_text}


def compute_semantic_match_score(listing: Listing, preference: HousingPreference) -> float:
    """
    listing.description과 preference.unstructured_conditions의 임베딩 코사인 유사도(0~1).
    - unstructured_conditions가 비어 있으면 조건 없음으로 간주해 항상 1.0.
    - "OO 제외"류 표현에서 OO가 description에 실제로 포함되면 유사도와 무관하게 0.0 (하드 제외).
    """
    return compute_semantic_match_detail(listing, preference)["score"]


def is_semantic_match(listing: Listing, preference: HousingPreference) -> bool:
    return compute_semantic_match_score(listing, preference) >= SEMANTIC_MATCH_THRESHOLD


def compute_matched_listings_with_scores(
    candidates: List[Listing], preference: HousingPreference
) -> Tuple[List[Listing], dict]:
    """
    filter_text_cond_node 전용 헬퍼. Hard Filter를 통과한 candidates를 시맨틱 매칭까지 적용해서:
    - 매칭된 매물 리스트 (기존 is_semantic_match와 동일한 매물 원본, 필드 추가 없음)
    - 부정 조건(예: "반지하 제외")으로 하드 제외된 매물의 집계 {제외 키워드: 건수}
    를 함께 반환한다. 판정 로직/임계값은 기존 is_semantic_match()와 완전히 동일하다.
    """
    matched: List[Listing] = []
    excluded_counts: dict = {}
    for listing in candidates:
        detail = compute_semantic_match_detail(listing, preference)
        if detail["excluded_by"]:
            excluded_counts[detail["excluded_by"]] = excluded_counts.get(detail["excluded_by"], 0) + 1
            continue
        if detail["score"] >= SEMANTIC_MATCH_THRESHOLD:
            matched.append(listing)
    return matched, excluded_counts


def compute_condition_match_breakdown(listing: Listing, preference: HousingPreference) -> dict:
    """
    자유 텍스트 조건을 절(clause) 단위로 쪼개서, 이 매물이 어떤 절과 맞는지 개별 판정한다.
    UI에서 "어떤 조건이 매칭됐는지"를 칩(chip)으로 보여주기 위한 표시용 분석이며,
    매칭 여부 자체를 결정하는 기준(compute_semantic_match_score/is_semantic_match)은 건드리지 않는다
    (그쪽은 절을 합친 전체 문구로 판정하고, 여기는 절 하나하나를 따로 비교해서 "근거"만 보여준다).

    반환: {
        "matched_clauses": [절 문구, ...],        # 개별 유사도가 임계값 이상인 긍정 조건
        "unmatched_clauses": [절 문구, ...],       # 언급은 했지만 이 매물 설명과 유사도가 낮았던 긍정 조건
        "respected_exclusions": [제외 키워드, ...], # "OO 제외"인데 이 매물엔 OO가 없어서 통과된 것
    }
    """
    text = (preference.get("unstructured_conditions") or "").strip()
    description = listing.get("description", "")
    if not text:
        return {"matched_clauses": [], "unmatched_clauses": [], "respected_exclusions": []}

    positive_clauses, excluded_terms = _split_conditions(text)
    respected_exclusions = [term for term in excluded_terms if term and term not in description]

    matched_clauses: List[str] = []
    unmatched_clauses: List[str] = []
    if description:
        vec_desc = _embed_text(description)
        for clause in positive_clauses:
            # 문구가 매물 설명에 문자 그대로 있으면 임베딩 계산 없이 바로 매칭 처리.
            # 짧은 절끼리는 코사인 유사도가 문장 대 문장 비교보다 낮게 나오는 경향이 있어
            # (예: '원룸' vs '대학가 원룸, 소음 있음' -> 0.65), 완전 일치까지 임베딩에만 맡기면
            # 오히려 "그대로 들어있는데 매칭 실패"로 보일 수 있다. CLAUSE_MATCH_THRESHOLD는 이걸
            # 보완하기 위한, SEMANTIC_MATCH_THRESHOLD보다 완화된 절 단위 전용 임계값이다.
            if clause and clause in description:
                matched_clauses.append(clause)
                continue
            vec_clause = _embed_text(clause)
            score = sum(a * b for a, b in zip(vec_clause, vec_desc))
            (matched_clauses if score >= CLAUSE_MATCH_THRESHOLD else unmatched_clauses).append(clause)

    return {
        "matched_clauses": matched_clauses,
        "unmatched_clauses": unmatched_clauses,
        "respected_exclusions": respected_exclusions,
    }


# ---------------------------------------------------------------------------
# 2-4. 업셀 후보 탐색 분리 로직
# ---------------------------------------------------------------------------

def find_deposit_upsell_candidate(
    all_listings: List[Listing], preference: HousingPreference
) -> Optional[Listing]:
    """보증금만 예산 초과, 월세는 예산 이내인 매물 중 초과분이 가장 작은 것"""
    budget_deposit = preference.get("deposit", 0) or 0
    budget_rent = preference.get("monthly_rent", 0) or 0

    candidates = []
    for listing in all_listings:
        deposit_over = listing.get("deposit", 0) > budget_deposit
        rent_within = listing.get("monthly_rent", 0) <= budget_rent
        if not (deposit_over and rent_within):
            continue

        # 안전 가드: 원 예산의 2배 초과 시 즉시 제외
        if budget_deposit > 0 and listing["deposit"] > budget_deposit * MAX_UPSELL_DEPOSIT_RATIO:
            continue

        if not passes_region_size_admin(listing, preference):
            continue

        over_amount = listing["deposit"] - budget_deposit
        candidates.append((over_amount, listing))

    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[0][1]


def find_wolse_upsell_candidate(
    all_listings: List[Listing], preference: HousingPreference
) -> Optional[Listing]:
    """월세가 예산 초과인 매물 중 초과분이 가장 작은 것"""
    budget_deposit = preference.get("deposit", 0) or 0
    budget_rent = preference.get("monthly_rent", 0) or 0

    candidates = []
    for listing in all_listings:
        deposit_within = listing.get("deposit", 0) <= budget_deposit
        rent_over = listing.get("monthly_rent", 0) > budget_rent
        if not (deposit_within and rent_over):
            continue

        if budget_rent > 0 and listing["monthly_rent"] > budget_rent * MAX_UPSELL_RENT_RATIO:
            continue

        if not passes_region_size_admin(listing, preference):
            continue

        over_amount = listing["monthly_rent"] - budget_rent
        candidates.append((over_amount, listing))

    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[0][1]


def passes_region_size_admin(listing: Listing, preference: HousingPreference) -> bool:
    """업셀 후보 탐색 시 지역/평수/관리비는 여전히 hard 조건으로 유지"""
    return (
        _check_region(listing, preference)
        and _check_min_size(listing, preference)
        and _check_max_admin_fee(listing, preference)
    )


# ---------------------------------------------------------------------------
# 2-4b. 지역 커버리지 확인 + 조건 완화 제안 (no_match 리포트 개선용)
# ---------------------------------------------------------------------------

def get_available_regions(all_listings: List[Listing]) -> Set[str]:
    """all_listings에 실제 매물이 1건이라도 있는 자치구 집합 (매물 커버리지 확인용)"""
    available: Set[str] = set()
    for listing in all_listings:
        region_str = listing.get("region", "")
        for gu in SEOUL_DISTRICTS:
            if gu in region_str:
                available.add(gu)
    return available


def _min_shortfall(preference: HousingPreference, all_listings: List[Listing], field: str) -> Optional[int]:
    """
    field(deposit 또는 monthly_rent) 조건 하나만 빼고 나머지 Hard Filter를 통과하는 매물들 중,
    field 값이 예산을 초과하는 최소 초과분(정확히 몇 만원이 부족한지)을 반환.
    해당하는 매물이 없으면 None.
    """
    budget = preference.get(field, 0) or 0
    shortfalls = [
        listing[field] - budget
        for listing in all_listings
        if _passes_all_except(listing, preference, field)
        and listing.get(field, 0) > budget
        and is_semantic_match(listing, preference)
    ]
    return min(shortfalls) if shortfalls else None


def suggest_relaxation(preference: HousingPreference, all_listings: List[Listing]) -> List[dict]:
    """
    조건 미매칭(no_match) 시, 조건을 하나씩 완화해보며 각각 몇 건이 나오는지 계산해서
    사용자가 바로 판단할 수 있는 완화 후보 리스트를 반환한다.
    각 후보는 원래 preference에서 정확히 한 가지 조건만 바꾼 가상 preference로 Hard Filter를 재적용해서
    나온 것이며, "patch" 키에 그 변경값을 그대로 담아둬서 호출부(UI)가 원클릭으로 적용할 수 있게 한다.
    """
    suggestions: List[dict] = []

    # 1) 관리비 조건 제거
    if preference.get("max_admin_fee") is not None:
        relaxed = dict(preference)
        relaxed["max_admin_fee"] = None
        count = sum(1 for l in all_listings if passes_hard_filter(l, relaxed) and is_semantic_match(l, relaxed))
        if count > 0:
            suggestions.append({
                "field": "max_admin_fee",
                "label": "관리비 조건을 제거하면",
                "count": count,
                "patch": {"max_admin_fee": None},
            })

    # 2) 지역을 인접 자치구까지 확대
    current_regions = preference.get("region") or []
    if current_regions:
        expanded = set(current_regions)
        for gu in current_regions:
            expanded.update(SEOUL_DISTRICT_ADJACENCY.get(gu, []))
        added = sorted(expanded - set(current_regions))
        if added:
            relaxed = dict(preference)
            relaxed["region"] = list(expanded)
            count = sum(1 for l in all_listings if passes_hard_filter(l, relaxed) and is_semantic_match(l, relaxed))
            if count > 0:
                suggestions.append({
                    "field": "region",
                    "label": "지역을 인접 자치구까지 넓히면",
                    "count": count,
                    "expanded_regions": added,
                    "patch": {"region": list(expanded)},
                })

    # 3) 최소 평수 5㎡ 완화
    if preference.get("min_size"):
        new_min_size = max(0, preference["min_size"] - 5)
        relaxed = dict(preference)
        relaxed["min_size"] = new_min_size
        count = sum(1 for l in all_listings if passes_hard_filter(l, relaxed) and is_semantic_match(l, relaxed))
        if count > 0:
            suggestions.append({
                "field": "min_size",
                "label": "최소 평수를 5㎡ 낮추면",
                "count": count,
                "patch": {"min_size": new_min_size},
            })

    # 4) 보증금이 정확히 얼마나 부족한지 (막연한 "%증가"가 아니라 실제 최소 초과분)
    deposit_shortfall = _min_shortfall(preference, all_listings, "deposit")
    if deposit_shortfall:
        new_deposit = (preference.get("deposit", 0) or 0) + deposit_shortfall
        relaxed = dict(preference)
        relaxed["deposit"] = new_deposit
        count = sum(1 for l in all_listings if passes_hard_filter(l, relaxed) and is_semantic_match(l, relaxed))
        if count > 0:
            suggestions.append({
                "field": "deposit",
                "label": f"보증금을 {deposit_shortfall:,}만원만 늘리면",
                "count": count,
                "patch": {"deposit": new_deposit},
            })

    # 5) 월세가 정확히 얼마나 부족한지 (월세 선호일 때만 의미 있음)
    rent_shortfall = _min_shortfall(preference, all_listings, "monthly_rent")
    if rent_shortfall:
        new_rent = (preference.get("monthly_rent", 0) or 0) + rent_shortfall
        relaxed = dict(preference)
        relaxed["monthly_rent"] = new_rent
        count = sum(1 for l in all_listings if passes_hard_filter(l, relaxed) and is_semantic_match(l, relaxed))
        if count > 0:
            suggestions.append({
                "field": "monthly_rent",
                "label": f"월세를 {rent_shortfall:,}만원만 늘리면",
                "count": count,
                "patch": {"monthly_rent": new_rent},
            })

    # 6) 자유 텍스트(비정형) 조건 제거 - 정형 조건은 다 맞는데 자유 텍스트 취향 때문에
    # 안 나오는 경우, 위 1~5번은 전부 Hard Filter만 건드려서 이 경우를 못 잡는다.
    if (preference.get("unstructured_conditions") or "").strip():
        relaxed = dict(preference)
        relaxed["unstructured_conditions"] = ""
        count = sum(1 for l in all_listings if passes_hard_filter(l, relaxed))
        if count > 0:
            suggestions.append({
                "field": "unstructured_conditions",
                "label": "자유롭게 적으신 취향 조건을 빼면",
                "count": count,
                "patch": {"unstructured_conditions": ""},
            })

    suggestions.sort(key=lambda s: -s["count"])
    return suggestions


# ---------------------------------------------------------------------------
# 2-5. KB 및 정책 전세자금대출 심사
# ---------------------------------------------------------------------------

def _buttimok_base_rate(monthly_income: int) -> Optional[float]:
    annual_income = monthly_income * 12
    for band in BUTTIMOK_RATE_BANDS:
        if annual_income <= band["income_max"]:
            return band["base_rate"]
    return None  # 소득 초과 -> 자격 미달


def _credit_prefer_discount(credit_band: str) -> float:
    """신용등급별 우대금리 (임의 규칙: 우수 100%, 양호 50%, 보통 0% 적용, 상한 0.5%p)"""
    mapping = {"우수": 1.0, "양호": 0.5, "보통": 0.0}
    ratio = mapping.get(credit_band, 0.0)
    return round(BUTTIMOK_PREFER_CAP * ratio, 3)


def select_best_loan_product(finance_info: FinanceInfo, deposit_needed: int) -> Optional[dict]:
    """
    자격이 충족되는 상품 중 effective_rate가 가장 낮은 상품을 자동 선택.
    모든 상품 탈락 시 None 반환 (근거 없는 대출 제안 차단).
    """
    age = finance_info.get("age", 0)
    monthly_income = finance_info.get("monthly_income", 0) or 0
    annual_income = monthly_income * 12
    credit_band = finance_info.get("credit_score_band", "보통")

    candidates = []

    # 청년전용 버팀목 전세자금대출
    if YOUTH_AGE_MIN <= age <= YOUTH_AGE_MAX and annual_income <= BUTTIMOK_MAX_INCOME:
        base_rate = _buttimok_base_rate(monthly_income)
        if base_rate is not None:
            discount = _credit_prefer_discount(credit_band)
            effective_rate = round(base_rate - discount, 3)
            limit = min(deposit_needed * BUTTIMOK_LIMIT_RATIO, BUTTIMOK_LIMIT_MAX)
            candidates.append({
                "product_name": "청년전용 버팀목 전세자금대출",
                "base_rate": base_rate,
                "prefer_discount": discount,
                "effective_rate": effective_rate,
                "limit": round(limit),
                "eligible": True,
            })

    # KB 청년 맞춤형 전세자금대출 (소득 제한 없음)
    if YOUTH_AGE_MIN <= age <= YOUTH_AGE_MAX:
        limit = min(deposit_needed * KB_JEONSE_LIMIT_RATIO, KB_JEONSE_LIMIT_MAX)
        candidates.append({
            "product_name": "KB 청년 맞춤형 전세자금대출",
            "base_rate": KB_JEONSE_RATE,
            "prefer_discount": 0.0,
            "effective_rate": KB_JEONSE_RATE,
            "limit": round(limit),
            "eligible": True,
        })

    if not candidates:
        return None

    candidates.sort(key=lambda c: c["effective_rate"])
    return candidates[0]


def calculate_kb_loan_advantage(listing: Listing, preference: HousingPreference, finance_info: FinanceInfo) -> Optional[dict]:
    """보증금 초과 매물에 대한 전세자금대출 업셀 시뮬레이션"""
    deposit_needed = listing.get("deposit", 0)
    best_product = select_best_loan_product(finance_info, deposit_needed)
    if best_product is None:
        return None

    loan_amount = min(deposit_needed, best_product["limit"])
    monthly_interest = round(loan_amount * (best_product["effective_rate"] / 100) / 12, 1)

    monthly_income = finance_info.get("monthly_income", 0) or 0
    existing_debt = finance_info.get("existing_debt_monthly_payment", 0) or 0
    total_monthly_debt_service = round(monthly_interest + existing_debt, 1)
    dsr_ratio = (total_monthly_debt_service / monthly_income) if monthly_income > 0 else None
    dsr_warning = dsr_ratio is not None and dsr_ratio > DSR_WARNING_RATIO

    return {
        "listing_id": listing.get("id"),
        "selected_product": best_product["product_name"],
        "effective_rate": best_product["effective_rate"],
        "loan_amount": round(loan_amount),
        "monthly_interest_10k": monthly_interest,
        "existing_debt_monthly_payment": existing_debt,
        "total_monthly_debt_service_10k": total_monthly_debt_service,
        "dsr_ratio": round(dsr_ratio, 3) if dsr_ratio is not None else None,
        "dsr_warning": dsr_warning,
    }


# ---------------------------------------------------------------------------
# 2-6. 청년전용 보증부월세대출
# ---------------------------------------------------------------------------

def calculate_wolse_loan_benefit(listing: Listing) -> Optional[dict]:
    """
    대상 주택 요건: 전용면적 60㎡ 이하, 보증금 6,500만원 이하, 월세 70만원 이하
    보증금대출(4,500만/1.3%) + 월세대출(월 50만 한도, 20만까지 무이자, 초과분 1.0%) 동시 시뮬레이션
    """
    if listing.get("size_m2", 999) > BOJEUNGBU_HOUSE_SIZE_MAX:
        return None
    if listing.get("deposit", 999999) > BOJEUNGBU_HOUSE_DEPOSIT_MAX:
        return None
    if listing.get("monthly_rent", 999999) > BOJEUNGBU_HOUSE_RENT_MAX:
        return None

    deposit_loan = min(listing.get("deposit", 0), BOJEUNGBU_DEPOSIT_LIMIT)
    deposit_loan_monthly_interest = round(deposit_loan * (BOJEUNGBU_DEPOSIT_RATE / 100) / 12, 2)

    rent_loan = min(listing.get("monthly_rent", 0), BOJEUNGBU_RENT_LIMIT_MONTHLY)
    free_part = min(rent_loan, BOJEUNGBU_RENT_FREE_LIMIT)
    over_part = max(0, rent_loan - BOJEUNGBU_RENT_FREE_LIMIT)
    rent_loan_monthly_interest = round(over_part * (BOJEUNGBU_RENT_RATE_OVER / 100) / 12, 2)

    total_monthly_interest = round(deposit_loan_monthly_interest + rent_loan_monthly_interest, 2)
    # 원금은 계약 종료 시 정산되는 구조이므로, 월 현금흐름 개선분 = 대출로 충당한 월세 원금 - 이번달 이자 부담
    net_monthly_cashflow_improvement = round(rent_loan - total_monthly_interest, 2)

    return {
        "listing_id": listing.get("id"),
        "deposit_loan_amount": round(deposit_loan),
        "rent_loan_monthly": round(rent_loan),
        "total_monthly_interest_10k": total_monthly_interest,
        "net_monthly_cashflow_improvement": net_monthly_cashflow_improvement,
        "note": "원금은 계약 종료 시 정산되는 구조입니다.",
    }


# ---------------------------------------------------------------------------
# 2-7. KB 자체 월세대출 상품
# ---------------------------------------------------------------------------

def calculate_kb_wolse_loan(finance_info: FinanceInfo) -> dict:
    credit_band = finance_info.get("credit_score_band", "보통")
    rate = KB_WOLSE_RATE_BY_CREDIT.get(credit_band, KB_WOLSE_RATE_BY_CREDIT["보통"])
    return {
        "product_name": "KB 청년 맞춤형 월세자금대출",
        "limit": KB_WOLSE_LIMIT,
        "base_rate": KB_WOLSE_BASE_RATE,
        "interest_support": KB_WOLSE_INTEREST_SUPPORT,
        "effective_rate": rate,
        "repayment": "원금균등분할상환 (13년)",
    }


def decide_wolse_loan_priority(finance_info: FinanceInfo, listing: Optional[Listing] = None) -> dict:
    """
    case1_kb_match_node 내 월세대출 우선순위 로직 (문서 2-7):
    1. 무소득자 -> 즉시 KB 청년 맞춤형 월세자금대출
    2. 소득자 -> 청년전용 보증부월세대출 우선 심사
    3. 정책 자격 미달 시 -> 연령 조건 충족하면 KB 청년 맞춤형 월세자금대출로 재시도
    4. 연령 조건 미달 시 -> None 반환
    """
    age = finance_info.get("age", 0)
    monthly_income = finance_info.get("monthly_income", 0)
    is_youth_age = YOUTH_AGE_MIN <= age <= YOUTH_AGE_MAX

    if monthly_income == 0 or monthly_income is None:
        if not is_youth_age:
            return {"decision": "unavailable", "reason": "연령 조건(만 19~34세) 미달"}
        return {"decision": "kb_wolse", "product": calculate_kb_wolse_loan(finance_info), "reason": "무소득자 즉시 연결"}

    # 소득자: 정책상품 우선 심사
    if listing is not None:
        policy_result = calculate_wolse_loan_benefit(listing)
        if policy_result is not None:
            return {"decision": "bojeungbu", "product": policy_result, "reason": "정책상품(청년전용 보증부월세대출) 자격 충족"}

    if not is_youth_age:
        return {"decision": "unavailable", "reason": "연령 조건(만 19~34세) 미달"}

    return {
        "decision": "kb_wolse",
        "product": calculate_kb_wolse_loan(finance_info),
        "reason": "정책상품 자격 미달, KB 청년 맞춤형 월세자금대출로 재시도",
    }


# ---------------------------------------------------------------------------
# 2-8. 조건 완화 (case2_kb_expand_node에서 사용)
# ---------------------------------------------------------------------------

def expand_preference(preference: HousingPreference, finance_info: FinanceInfo) -> HousingPreference:
    """자격이 되는 대출 상품 중 최대 한도를 적용하여 deposit 확장, max_admin_fee +5만원"""
    current_deposit = preference.get("deposit", 0) or 0
    best_product = select_best_loan_product(finance_info, max(current_deposit, 1))

    new_preference = dict(preference)
    if best_product is not None:
        new_preference["deposit"] = max(current_deposit, best_product["limit"])
    new_preference["max_admin_fee"] = (preference.get("max_admin_fee", 0) or 0) + 5

    return new_preference  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# 2-9. 대출 실행 vs 기존 투자 유지 기회비용 비교
# ---------------------------------------------------------------------------

def get_default_investment_return_rate(product_type: Optional[str]) -> Optional[float]:
    """투자 상품 카테고리별 기본 기대수익률 조회. 미분류/미해당 시 None (근거 없는 값 방지)."""
    if not product_type:
        return None
    return INVESTMENT_RETURN_RATE_BY_PRODUCT.get(product_type)


def compare_loan_vs_opportunity_cost(
    finance_info: FinanceInfo,
    monthly_loan_interest: float,
    opportunity_principal: float,
    principal_label: str,
) -> Optional[dict]:
    """
    "대출을 받아 기존 투자를 유지" vs "그 원금을 유동화해서 대출 없이 충당"을 비교한다.
    monthly_recurring_investment(투자 이력 자체)가 없거나 기대수익률을 모르면(근거 부족)
    섣불리 결론 내지 않고 None을 반환한다.

    opportunity_principal은 호출부(build_opportunity_cost_analysis)에서 대출 성격에 맞게 넘겨준다:
    목돈(전세자금대출)이면 대출 원금, 월 단위 흐름(월세대출)이면 월 적립식 투자액.
    같은 "월 단위 금액"끼리만 비교해야 의미가 있어서, 항상 월 기준으로 환산해 비교한다.

    간이 모델: 월 기회비용 = opportunity_principal x (기대수익률 / 12)
    """
    monthly_investment = finance_info.get("monthly_recurring_investment", 0) or 0
    if monthly_investment <= 0:
        return None  # 투자 이력이 없으면 "투자를 유지/포기"라는 비교 자체가 성립하지 않음

    return_rate = finance_info.get("investment_expected_return_rate")
    if return_rate is None:
        return_rate = get_default_investment_return_rate(finance_info.get("investment_product_type"))
    if return_rate is None:
        return None

    if not opportunity_principal or opportunity_principal <= 0:
        return None

    monthly_opportunity_gain = round(opportunity_principal * (return_rate / 100) / 12, 2)
    loan_is_better = monthly_loan_interest < monthly_opportunity_gain

    if loan_is_better:
        message = (
            f"{principal_label} 기대되는 월 수익은 {monthly_opportunity_gain}만원인데, "
            f"대출 월 이자는 {monthly_loan_interest}만원으로 더 낮습니다. "
            "대출을 받아 투자를 유지하는 편이 유리할 수 있습니다."
        )
    else:
        message = (
            f"{principal_label} 기대되는 월 수익은 {monthly_opportunity_gain}만원인데, "
            f"대출 월 이자는 {monthly_loan_interest}만원으로 더 높습니다. "
            "투자를 정리해서 대출 없이 충당하는 편이 유리할 수 있습니다."
        )

    return {
        "monthly_loan_interest": monthly_loan_interest,
        "opportunity_principal": opportunity_principal,
        "opportunity_principal_label": principal_label,
        "investment_expected_return_rate": return_rate,
        "monthly_opportunity_gain": monthly_opportunity_gain,
        "conclusion": "loan_better" if loan_is_better else "liquidate_better",
        "message": message,
        "disclaimers": [
            "세전 기준이며 세금/수수료/중도해지 페널티는 반영하지 않았습니다.",
            "기대수익률은 과거 평균에 근거한 가정치이며 실제 수익을 보장하지 않고, 투자 원금 손실 위험이 있습니다.",
            "대출 실행 가능 여부(한도·DSR·심사)는 이 비교와 별개로 결정됩니다.",
        ],
    }


def build_opportunity_cost_analysis(
    finance_info: FinanceInfo,
    kb_loan_simulation: Optional[dict],
    wolse_loan_simulation: Optional[dict],
    wolse_upsell_simulation: Optional[dict],
) -> Optional[dict]:
    """
    generate_report_node에서 호출하는 진입점. 대출 성격에 따라 비교 원금 기준을 다르게 선택한다:
    - 전세자금대출(kb_loan_simulation): 목돈 성격 -> 대출 원금(loan_amount) 기준으로 비교
    - 청년전용 보증부월세대출(wolse_*_simulation, decision == "bojeungbu"): 월 단위 흐름 성격
      -> 월 적립식 투자액(monthly_recurring_investment) 기준으로 비교
    (KB 청년 맞춤형 월세자금대출은 실행 금액이 미정이라 월 이자를 특정할 수 없어 비교 대상에서 제외)
    전세자금대출을 우선 확인하고, 없으면 월세대출(보증부) 순으로 확인한다.
    """
    if kb_loan_simulation is not None:
        monthly_interest = kb_loan_simulation.get("monthly_interest_10k")
        loan_amount = kb_loan_simulation.get("loan_amount")
        if monthly_interest is not None and loan_amount:
            result = compare_loan_vs_opportunity_cost(
                finance_info, monthly_interest, loan_amount, "대출 원금을 계속 투자했다면"
            )
            if result is not None:
                return result

    for wolse_sim in (wolse_loan_simulation, wolse_upsell_simulation):
        if wolse_sim and wolse_sim.get("decision") == "bojeungbu":
            monthly_interest = (wolse_sim.get("product") or {}).get("total_monthly_interest_10k")
            monthly_investment = finance_info.get("monthly_recurring_investment", 0) or 0
            if monthly_interest is not None and monthly_investment > 0:
                result = compare_loan_vs_opportunity_cost(
                    finance_info, monthly_interest, monthly_investment, "매달 적립하는 투자금을 계속 투자했다면"
                )
                if result is not None:
                    return result

    return None
