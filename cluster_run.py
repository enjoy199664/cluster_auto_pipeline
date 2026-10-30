import pandas as pd
import numpy as np
import joblib
import json
import os
import logging 
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import URL
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from google.cloud import storage 
import pingouin as pg
from scipy import stats



# ======================================================준비=====================================================================
# 환경 변수 불러오기
load_dotenv()  


# sql 엔진
engine = create_engine(URL.create(
    "postgresql+psycopg2",
    username=os.getenv("PG_USER"),
    password=os.getenv("PG_PASSWORD"),
    host=os.getenv("PG_HOST"),
    port=int(os.getenv("PG_PORT")),
    database=os.getenv("PG_DB"),
))

# 클라우드 버킷
bucket = storage.Client(project=os.getenv("PROJECT")).bucket(os.getenv("BUCKET"))


# 에러 로그
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)


# 군집 변수
cols = ['days_delayed', 'num_items_at_once', 'sum_price', 'sum_freight_value',
       'max_payment_installments', 'max_payment_sequentials',
       'credit_card_paid', 'voucher_paid', 'boleto_paid', 'debit_paid']


# 군집 모델, 이상값의 기준 거리, 군집별 비율
pipeline_km_c6, threshold, cluster_ratio = joblib.load('cluster_pipe_model/cluster_model.pkl')




# ======================================================시작======================================================
# postgresql로부터 새로운 데이터 가져오기
# 매주 월요일 아침 8시에 데이터를 자동으로 불러옴. 
# 불러오는 데이터는 현재로부터 일주일 전인 월요일 부터, 한 주간 새로 작성된 데이터만. 
def sql():
    now = datetime.now(ZoneInfo('Asia/Seoul'))
    end = now.strftime('%Y-%m-%d')
    start = (now - timedelta(days=7)).strftime('%Y-%m-%d')


    query = f"""
    
    with customer_city_state as (
    select 
    customer_id, customer_unique_id, customer_city, customer_state 

    from olist.olist_customers), 

    price_and_freight_catname_weight_volumn as (
    select  
    order_id, max(order_item_id) as num_items_at_once, sum(price) as sum_price, 
    sum(freight_value) as sum_freight_value

    from olist.olist_order_items 

    group by order_id), 

    paid_value_with_diff_payment_method as (
    select
    order_id, 
    max(payment_installments) as max_payment_installments,
    max(payment_sequential) as max_payment_sequentials, 
    sum(case when payment_type = 'credit_card' then payment_value else 0 end) as credit_card_paid,
    sum(case when payment_type = 'voucher' then payment_value else 0 end) as voucher_paid,
    sum(case when payment_type = 'boleto' then payment_value else 0 end) as boleto_paid,
    sum(case when payment_type = 'debit_card' then payment_value else 0 end) as debit_paid,
    sum(case when payment_type = 'not_defined' then payment_value else 0 end) as not_defined_paid

    from olist.olist_order_payments

    group by order_id), 

    order_review_score_and_message as (
    select
    order_id,
    avg(review_score) as avg_review_score
    from olist.olist_order_reviews
    group by order_id), 

    master_table as (
    select 
    order_id,
    customer_id,
    order_purchase_timestamp,
    round(extract(epoch from (order_delivered_customer_date::timestamp - order_purchase_timestamp::timestamp)) / 86400, 3) as days_for_delivery,
    round(extract(epoch from (order_delivered_customer_date::timestamp - order_estimated_delivery_date::timestamp)) / 86400, 3) as days_delayed

    from olist.olist_orders

    where order_delivered_customer_date is not null
    and order_estimated_delivery_date is not null
    and order_status not in ('unavailable', 'canceled')
    and order_delivered_customer_date::timestamp >= '{start}'
    and order_delivered_customer_date::timestamp <  '{end}') 

    select
    mt.order_id, cct.customer_unique_id, cct.customer_city, cct.customer_state,
    mt.order_purchase_timestamp, mt.days_for_delivery, mt.days_delayed,

    pafcwv.num_items_at_once, pafcwv.sum_price, pafcwv.sum_freight_value, 

    pvwdp.max_payment_installments, pvwdp.max_payment_sequentials, pvwdp.credit_card_paid,
    pvwdp.voucher_paid, pvwdp.boleto_paid, pvwdp.debit_paid, pvwdp.not_defined_paid,

    orsam.avg_review_score

    from master_table mt 

    left join customer_city_state cct on mt.customer_id = cct.customer_id 
    left join price_and_freight_catname_weight_volumn pafcwv on mt.order_id = pafcwv.order_id 
    left join paid_value_with_diff_payment_method pvwdp on mt.order_id = pvwdp.order_id 
    left join order_review_score_and_message orsam on mt.order_id = orsam.order_id
    """

    float_cols = ['days_delayed', 'sum_price', 'sum_freight_value', 'credit_card_paid',
                  'voucher_paid', 'boleto_paid', 'debit_paid']
    int_cols = ['max_payment_installments', 'max_payment_sequentials', 'num_items_at_once']

    new = pd.read_sql(query, engine)
    new_df = new.dropna(subset=cols)          
    new_df[float_cols] = new_df[float_cols].astype("float64")
    new_df[int_cols] = new_df[int_cols].astype("int64")

    return new_df


# 클러스터링 시작 및 결과 클라우드 스토라지에 적재
def cluster(df):
    new_df = df.copy()

    now = datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d')

    X = new_df[cols]

    new_df['cluster'] = pipeline_km_c6.predict(X)
    new_df['distance_from_their_clusters'] = pipeline_km_c6.transform(X).min(axis = 1)
    new_df['possible_outlier'] = (new_df['distance_from_their_clusters'] > threshold).astype(int)

    # 새 데이터의 군집 비율, 거리 이상치 (많으면 모델 재학습), 이상치 개수, 새 데이터 개수 -> 구글 스토라지에 저장
    train_ratio = np.asarray(cluster_ratio)
    new_ratio = np.bincount(new_df['cluster'], minlength=len(train_ratio)) / len(new_df)

    result = {
        'count_rows': int(len(new_df)),
        'count_outliers': int(new_df['possible_outlier'].sum()),
        'outlier_ratio': float(new_df['possible_outlier'].mean()),
        'train_cluster_ratio': train_ratio.tolist(),
        'new_cluster_ratio': new_ratio.tolist()
    }
    
    bucket.blob(f"cluster_auto_pipeline/cluster_results_{now}.json").upload_from_string(
    json.dumps(result, ensure_ascii=False, indent=2), content_type="application/json")
    
    # 군집 프로파일링 결과 구글 스토라지에 저장 
    profile_cols = cols + ['avg_review_score']
    profile = new_df.groupby('cluster')[profile_cols].describe()

    bucket.blob(f"cluster_auto_pipeline/profile_{now}.csv").upload_from_string(profile.to_csv(), content_type = "text/csv")
    
    # 군집 간 변수 분포 차이 검정
    rows = []
    for c in cols:
        groups = [g[c] for _, g in new_df.groupby('cluster')]
        rows.append({
            'var': c,
            'kruskal_pvalue': stats.kruskal(*groups).pvalue,
            'welch_anova_pvalue': pg.welch_anova(data=new_df, dv=c, between='cluster')['p-unc'].iloc[0],
        })
    pval = pd.DataFrame(rows)
    pval['kruskal_padj'] = stats.false_discovery_control(pval['kruskal_pvalue'])
    pval['welch_padj'] = stats.false_discovery_control(pval['welch_anova_pvalue'])

    bucket.blob(f"cluster_auto_pipeline/pval_{now}.csv").upload_from_string(pval.to_csv(index=False),
                                                                             content_type = "text/csv")
                

    # 군집 배정이 끝난 전체 데이터
    bucket.blob(f"cluster_auto_pipeline/new_df_{now}.csv").upload_from_string(new_df.to_csv(index=False),
                                                                               content_type = "text/csv")




# 실행 코드
if __name__ == "__main__":
    try:
        logging.info("start")

        new_df = sql()
        if len(new_df) == 0:
            logging.warning("새 데이터 없음")
        else:
            cluster(new_df)

        logging.info("end")

    except Exception:
        logging.exception("failed")
        raise