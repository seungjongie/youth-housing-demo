"""
개발/회귀 테스트용 페르소나 세트.
데모 초기 버전에서는 app.py 시작 화면에 노출됐지만, 실 서비스 전환 이후에는
UI에서 제거하고 로컬 검증 스크립트 용도로만 사용한다 (실행: `python test_personas.py`).
"""
from models import FinanceInfo

TEST_PERSONAS = [
    {
        "name": "무소득 사회초년생 (대학생)",
        "finance_info": FinanceInfo(
            age=22, monthly_income=0, monthly_expense=60,
            liquid_assets=500, credit_score_band="보통",
        ),
        "target_node": "KB 청년 맞춤형 월세자금대출 (무소득자 트랙) 검증",
    },
    {
        "name": "저소득/저자산 사회초년생",
        "finance_info": FinanceInfo(
            age=26, monthly_income=200, monthly_expense=120,
            liquid_assets=1000, credit_score_band="양호",
        ),
        "target_node": "청년전용 버팀목 전세자금대출 + RIR 30% 한도 검증",
    },
    {
        "name": "중위소득 고자산 청년",
        "finance_info": FinanceInfo(
            age=29, monthly_income=320, monthly_expense=180,
            liquid_assets=5000, credit_score_band="우수",
        ),
        "target_node": "case1_kb_match_node (보증금 업셀 트랙) 검증",
    },
    {
        "name": "소득 초과 청년 (버팀목 탈락 대상)",
        "finance_info": FinanceInfo(
            age=32, monthly_income=450, monthly_expense=200,
            liquid_assets=3000, credit_score_band="우수",
        ),
        "target_node": "KB 청년 맞춤형 전세자금대출 폴백(Fallback) 검증",
    },
    {
        "name": "극단적 조건 희망자 (매물 없음)",
        "finance_info": FinanceInfo(
            age=25, monthly_income=150, monthly_expense=100,
            liquid_assets=300, credit_score_band="보통",
        ),
        "target_node": "case2_kb_expand_node (조건 완화 재검색 1회) 및 Fallback 검증",
    },
]


if __name__ == "__main__":
    from calc_engine import calculate_affordable_budget

    for persona in TEST_PERSONAS:
        budget = calculate_affordable_budget(persona["finance_info"])
        print(f"[{persona['name']}] {persona['target_node']}")
        print(f"  -> {budget}")
