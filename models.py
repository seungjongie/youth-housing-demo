"""
청년 주거 금융 도우미 - State 스키마 및 데이터 모델
문서 섹션 3-1 (State 스키마 명세) 기준으로 구현
"""
from __future__ import annotations
from typing import TypedDict, Optional, List, Literal


# ---------------------------------------------------------------------------
# 하위 구조체 (TypedDict) - finance_info / preference / listing
# ---------------------------------------------------------------------------

class FinanceInfo(TypedDict, total=False):
    age: int
    monthly_income: int          # 만원 단위
    monthly_expense: int         # 만원 단위
    liquid_assets: int           # 만원 단위
    net_asset_10k: int           # 만원 단위 (순자산, 선택)
    credit_score_band: Literal["우수", "양호", "보통"]

    # --- 대출 vs 기회비용 비교(compare_loan_vs_opportunity_cost)용 필드 ---
    monthly_recurring_investment: int   # 만원 단위, 매달 적립식으로 투자 중인 금액 (0/미입력이면 비교 생략)
    investment_product_type: str        # INVESTMENT_RETURN_RATE_BY_PRODUCT 키 중 하나 (MyData 연동 전 임시 분류)
    investment_expected_return_rate: float  # 연 %, 직접 입력 시 product_type 기본값보다 우선
    existing_debt_monthly_payment: int  # 만원 단위, 기존 대출 월 상환액 (DSR 계산에 합산)


class HousingPreference(TypedDict, total=False):
    lease_type: Literal["전세", "월세"]
    region: List[str]            # 희망 자치구 목록 (예: ["성북구", "관악구"]), 빈 리스트면 전체
    deposit: int                 # 희망 보증금 (만원)
    monthly_rent: int            # 희망 월세 (만원, 월세일 때만 사용)
    min_size: float              # 최소 평수(㎡)
    max_admin_fee: int           # 최대 관리비 (만원)
    unstructured_conditions: str  # 비정형 조건 자연어 (예: "햇빛 잘 드는 역세권 원룸")


class Listing(TypedDict, total=False):
    id: str
    region: str
    deposit: int                 # 만원
    monthly_rent: int            # 만원 (전세면 0)
    size_m2: float
    admin_fee: int                # 만원
    lease_type: Literal["전세", "월세"]
    description: str              # 비정형 텍스트 (semantic search 대상)
    built_year: int
    floor: int


# ---------------------------------------------------------------------------
# 메인 그래프 State (문서 3-1 원문 그대로 반영)
# ---------------------------------------------------------------------------

class ChatAgentState(TypedDict, total=False):
    finance_info: FinanceInfo
    budget_recommendation: dict
    preference: HousingPreference
    preference_before_expand: Optional[HousingPreference]  # case2_kb_expand_node 최초 완화 직전 스냅샷 (투명성 공개용)
    all_listings: List[Listing]
    candidate_listings: List[Listing]
    matched_listings: List[Listing]
    semantic_excluded_counts: dict  # {제외 키워드: 건수} - "OO 제외" 조건으로 하드 제외된 매물 집계
    kb_loan_simulation: Optional[dict]
    wolse_loan_simulation: Optional[dict]
    wolse_upsell_simulation: Optional[dict]
    final_report: Optional[dict]
    retry_count: int


# ---------------------------------------------------------------------------
# 대출 상품 상수 테이블 (문서 2-5 / 2-6 / 2-7 반영)
# ---------------------------------------------------------------------------

# 청년전용 버팀목 전세자금대출 - 소득구간별 3단계 금리 (문서 "논의 Point" 명시대로 임시 단순화)
BUTTIMOK_RATE_BANDS = [
    {"income_max": 2000, "base_rate": 2.2},
    {"income_max": 4000, "base_rate": 2.7},
    {"income_max": 5000, "base_rate": 3.3},
]
BUTTIMOK_MAX_INCOME = 5000          # 연소득 5,000만원 이하
BUTTIMOK_LIMIT_RATIO = 0.8          # 보증금의 80%
BUTTIMOK_LIMIT_MAX = 20000          # 최대 2억원(만원 단위)
BUTTIMOK_PREFER_CAP = 0.5           # 우대금리 상한 0.5%p

KB_JEONSE_RATE = 4.5                # KB 청년 맞춤형 전세자금대출 근사 금리
KB_JEONSE_LIMIT_RATIO = 0.9         # 보증금의 90%
KB_JEONSE_LIMIT_MAX = 20000         # 최대 2억원

# 청년전용 보증부월세대출 (문서 2-6)
BOJEUNGBU_DEPOSIT_LIMIT = 4500       # 보증금 대출 한도 (만원)
BOJEUNGBU_DEPOSIT_RATE = 1.3         # 보증금 대출 금리
BOJEUNGBU_RENT_LIMIT_MONTHLY = 50    # 월세 대출 월 한도 (만원)
BOJEUNGBU_RENT_FREE_LIMIT = 20       # 무이자 구간 (만원)
BOJEUNGBU_RENT_RATE_OVER = 1.0       # 초과분 금리
BOJEUNGBU_HOUSE_SIZE_MAX = 60        # 전용면적 60㎡ 이하
BOJEUNGBU_HOUSE_DEPOSIT_MAX = 6500   # 보증금 6,500만원 이하
BOJEUNGBU_HOUSE_RENT_MAX = 70        # 월세 70만원 이하

# KB 청년 맞춤형 월세자금대출 (문서 2-7)
KB_WOLSE_LIMIT = 1200                # 최대 1,200만원
KB_WOLSE_BASE_RATE = 3.99
KB_WOLSE_INTEREST_SUPPORT = 0.3      # 이자지원 0.3%p
KB_WOLSE_RATE_BY_CREDIT = {
    "우수": 3.19,
    "양호": 3.44,
    "보통": 3.69,
}

# 가드레일 (문서 2-4)
MAX_UPSELL_DEPOSIT_RATIO = 2.0
MAX_UPSELL_RENT_RATIO = 2.0

# DSR 경고 기준 (문서 2-5 관련 논의 Point)
DSR_WARNING_RATIO = 0.40

# 시맨틱 매칭 threshold (문서 2-3)
SEMANTIC_MATCH_THRESHOLD = 0.75

# 절(clause) 단위 매칭 근거 표시용 임계값 (문서 2-3). 짧은 구(2~4단어) 임베딩끼리는 문장 대 문장
# 비교보다 코사인 유사도가 전반적으로 낮게 나와서(실측: 정확히 일치하는 표현도 0.5~0.72 수준),
# SEMANTIC_MATCH_THRESHOLD를 그대로 쓰면 "원룸" 조건이 "원룸"이 포함된 매물에서도 매칭 실패로 뜬다.
# 그래서 (a) 표현이 문자 그대로 포함되면 무조건 매칭, (b) 아니면 이 완화된 임계값으로 판정한다.
CLAUSE_MATCH_THRESHOLD = 0.7

# 시맨틱 매칭 임베딩 모델 (로컬 실행, 한국어 특화 sentence-transformers 모델)
EMBEDDING_MODEL_NAME = "jhgan/ko-sroberta-multitask"

# 투자 상품 카테고리별 기대수익률 기본값 (연 %, 세전/장기평균 근사치)
# NOTE(MyData 연동): 지금은 사용자가 상품 "종류"만 고르면 카테고리 평균값을 쓰는 임시 로직이다.
# 실 서비스에서 MyData 포트폴리오 연동이 붙으면, 이 테이블 대신 사용자의 실제 보유 상품별
# 실측/공시 수익률로 investment_expected_return_rate를 직접 채워야 한다 (get_default_investment_return_rate 참고).
INVESTMENT_RETURN_RATE_BY_PRODUCT: dict[str, Optional[float]] = {
    "예금/적금": 3.0,
    "채권형": 4.0,
    "국내주식형": 6.0,
    "해외주식형(S&P500 등)": 7.0,
    "개별종목/기타": None,  # 변동성이 커서 대표값 산정이 부적절 -> 기본값 없음, 직접 입력 필수
}

# 청년 연령 기준
YOUTH_AGE_MIN = 19
YOUTH_AGE_MAX = 34

YOUTH_RIR_RANGE = (18.9, 22.2)  # 국토부 주거실태조사 참고치 (문서 2-1)
