import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px

# set_page_config는 가장 먼저 호출
st.set_page_config(page_title="EDA", layout="wide")

from ui.header import render_header
from adapters.PurchaseIntentModelAdapter import PurchaseIntentModelAdapter

render_header()

st.title("🔍 EDA (탐색적 데이터 분석)")
st.markdown("---")



# app/pages/05... -> app/
APP_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = APP_DIR / "artifacts"

# 기본 데이터 로딩을 위한 어댑터 (기본 모델 경로 사용)
default_model_path = ARTIFACTS_DIR / "best_balancedrf_pipeline.joblib"

@st.cache_resource
def get_adapter(path: str) -> PurchaseIntentModelAdapter:
    return PurchaseIntentModelAdapter(path)

# 데이터 로드용 어댑터 (Selection 전)
adapter = get_adapter(str(default_model_path))

@st.cache_data
def load_data_from_adapter():
    """Adapter를 통해 학습 데이터를 로드합니다."""
    try:
        return adapter.get_training_data()
    except Exception as e:
        st.error(f"❌ 데이터 로드 실패: {e}")
        return None

df = load_data_from_adapter()

if df is not None:
    # ----------------------------------------------------
    # 1. 변수 간 상관관계 히트맵 (Training Data Original)
    # ----------------------------------------------------
    st.header("1. 변수 간 상관관계 히트맵")
    
    # 수치형 컬럼만 선택
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    # Revenue 포함
    if 'Revenue' not in numeric_cols and 'Revenue' in df.columns:
        numeric_cols.append('Revenue')
        
    # row_id는 분석에서 제외
    if 'row_id' in numeric_cols:
        numeric_cols.remove('row_id')
        
    # 한글 폰트 설정 (OS별 처리)
    import platform
    if platform.system() == 'Darwin': # Mac
        plt.rc('font', family='Apple SD Gothic Neo')
    else: # Windows/Linux
        plt.rc('font', family='Malgun Gothic')
    plt.rc('axes', unicode_minus=False)

    # 컬럼명 한글 매핑
    col_mapping = {
        'Administrative': '관리 페이지 조회 수',
        'Administrative_Duration': '관리 페이지 체류 시간',
        'Informational': '정보 페이지 조회 수',
        'Informational_Duration': '정보 페이지 체류 시간',
        'ProductRelated': '제품 관련 페이지 조회 수',
        'ProductRelated_Duration': '제품 관련 페이지 체류 시간',
        'BounceRates': '이탈률',
        'ExitRates': '종료율',
        'PageValues': '페이지 가치',
        'SpecialDay': '기념일',
        'Month': '월',
        'OperatingSystems': '운영체제',
        'Browser': '브라우저',
        'Region': '지역',
        'TrafficType': '트래픽 유형',
        'VisitorType': '방문자 유형',
        'Weekend': '주말 여부',
        'Revenue': '구매 여부'
    }

    corr_matrix = df[numeric_cols].rename(columns=col_mapping, index=col_mapping).corr()
    
    # 인덱스와 컬럼명을 매핑된 한글 이름으로 변경 (rename 후 corr()을 호출했으므로 컬럼은 이미 변경됨, 인덱스 확인)
    # corr()은 컬럼명과 인덱스를 유지하므로, 위에서 rename을 먼저 하고 corr()을 구하는 것이 깔끔함.
    # 다만, numeric_cols는 영어이므로, df[numeric_cols]로 선택 후 rename 수행.

    fig_corr, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', linewidths=0.5, ax=ax)
    ax.set_xticklabels(
        ax.get_xticklabels(), 
        rotation=25,          # 45도 회전
        horizontalalignment='right' # 글자 끝을 축에 맞춤
    )
    
    st.pyplot(fig_corr)
    
    st.markdown("---")

    # ----------------------------------------------------
    # ----------------------------------------------------
    # 2. 주요 변수 분포 비교
    # ----------------------------------------------------
    st.header("2. 주요 변수 분포 비교")

    # target_col 선택 (Revenue류 제외) 리스트 생성 및 정렬
    selectable_cols = [c for c in numeric_cols if c != 'Revenue']

    # PageValues를 최상단으로 이동 (관심도 높은 변수)
    if 'PageValues' in selectable_cols:
        selectable_cols.remove('PageValues')
        selectable_cols.insert(0, 'PageValues')

    target_col = st.selectbox(
        "분석할 변수를 선택하세요:",
        selectable_cols
    )
    
    # 그룹 기준은 실제값(Revenue)으로 고정
    group_key = 'Revenue'

    fig_dist = px.box(
        df, 
        x=group_key, 
        y=target_col, 
        color=group_key, 
        title=f"{target_col} Distribution by {group_key}",
        color_discrete_map={True: '#2ecc71', False: '#e74c3c', 1: '#2ecc71', 0: '#e74c3c'},
        points="outliers"
    )
    st.plotly_chart(fig_dist, use_container_width=True)
