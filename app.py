"""Streamlit demo: guess the first asking price of a used phone."""

import streamlit as st

from demo.data import load_choices, load_example
from demo.form import ad_section, phone_section, predict_section, prefill
from demo.result import show_result

st.set_page_config(page_title="Định giá điện thoại cũ", page_icon="📱", layout="centered")
st.title("📱 Định giá điện thoại cũ")
st.caption("Nhập thông tin chiếc điện thoại bạn thấy trên mạng "
           "(ví dụ tin đăng Chợ Tốt) để xem giá rao ban đầu mà mô hình dự đoán.")

example = load_example()
choices = load_choices()
prefill(example)

phone = phone_section(choices, example)
ad, listed = ad_section(choices)
model_name, date = predict_section()

if st.button("Dự đoán giá", type="primary", width="stretch"):
    phone = {**phone, **ad}
    show_result(phone, listed, model_name, date)
