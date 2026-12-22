"""Bargain / fair / overpriced verdict for the listed price."""

import streamlit as st

from .data import load_cutoffs


def show_verdict(listed, predicted):
    bargain, overpriced = load_cutoffs()
    gap = listed / predicted - 1
    st.metric("Giá rao trong tin (Listed price)", f"{listed:,.0f} VND",
              delta=f"{gap:+.0%} so với dự đoán (vs. predicted)", delta_color="inverse")
    if gap <= bargain:
        st.success(f"🟢 **Giá hời (Bargain).** Rẻ hơn dự đoán {-gap:.0%}. "
                   "Nên kiểm tra kỹ máy vì giá thấp bất thường có thể do lỗi chưa nói rõ. "
                   "Check the phone carefully: a very low price can hide a problem.")
    elif gap >= overpriced:
        st.error(f"🔴 **Giá cao (Overpriced).** Đắt hơn dự đoán {gap:.0%}. "
                 "Bạn có thể thương lượng giảm giá. You have room to negotiate.")
    else:
        st.info("⚪ **Giá hợp lý (Fair price).** Gần với giá dự đoán. Close to the predicted price.")
    st.caption(
        f"Cách phân loại: giá rao thấp hơn dự đoán từ {-bargain:.0%} trở lên là hời, cao hơn từ "
        f"{overpriced:.0%} trở lên là giá cao, còn lại là hợp lý. Ngưỡng này do nhóm chọn trên tập "
        "validation: ở các mức đó, tỉ lệ tin biến mất trong 72 giờ khác mức trung bình ít nhất 10 điểm. "
        f"(Bargain if at least {-bargain:.0%} below the prediction, overpriced if at least "
        f"{overpriced:.0%} above. The team chose these cut-offs on validation ads, where those "
        "gaps changed the share of ads gone within 72 hours by 10+ points.)"
    )
