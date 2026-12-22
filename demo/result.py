"""What the page shows after the Predict button: price, verdict, inputs, similar ads."""

import pandas as pd
import streamlit as st

from src.end2end.predict import predict

from .settings import TEST_MAE
from .similar import show_similar
from .verdict import show_verdict


def show_result(phone, listed, model_name, date):
    try:
        with st.spinner("Đang tính… (working)"):
            price = predict(phone, date=str(date), model_name=model_name)
    except FileNotFoundError:
        st.error("Không tìm thấy file mô hình. Model file missing: run "
                 "`python src/end2end/train.py` first.")
        return
    st.metric("Giá rao ban đầu dự đoán (Predicted first asking price)", f"{price:,.0f} VND")
    mae = TEST_MAE.get(model_name)
    if mae:
        st.caption(f"Khoảng {price / 1e6:,.1f} triệu đồng. Trên tập kiểm tra, {model_name} "
                   f"sai trung bình khoảng {mae / 1e6:,.2f} triệu (average test error "
                   f"{mae:,.0f} VND).")
    if listed:
        show_verdict(listed, price)
    else:
        st.caption("Nhập giá rao ở mục 2 để so sánh. Enter the listed price in section 2 to compare.")
    with st.expander("Dữ liệu gửi cho mô hình (Inputs sent to the model)"):
        st.dataframe(pd.DataFrame([phone]).T.rename(columns={0: "value"}).astype("string"))
    show_similar(phone, listed)
