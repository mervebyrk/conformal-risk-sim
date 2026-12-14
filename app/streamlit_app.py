"""Interactive Financial Cost & Conformal HITL Risk Simulator (Streamlit)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from risk_sim.data.loader import FEATURE_LABELS_TR, TARGET_COLUMN
from risk_sim.data.real_loader import ULB_FEATURE_LABELS_TR
from risk_sim.decision.cost_matrix import (
    ACTION_HITL_REVIEW,
    CostParameters,
)
from risk_sim.decision.router import compare_strategies
from risk_sim.evaluation.drift_sim import simulate_drift_comparison
from risk_sim.models.conformal import SplitConformalClassifier
from risk_sim.models.explain import build_rationale_card
from risk_sim.pipeline import load_dataset_artifacts

st.set_page_config(
    page_title="conformal-risk-sim | Conformal HITL Karar Simülatörü",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATASET_OPTIONS = {
    "real_creditcard": "🌍 Gerçek Veri: ULB European Credit Card Fraud (284.807 işlem)",
    "synthetic_drift": "🧪 Drift Senaryosu: 90 Günlük Fintek Concept Drift (Sentetik)",
}


@st.cache_data(show_spinner="Veri seti ve model artefaktları yükleniyor...")
def get_artifacts(dataset_key: str):
    return load_dataset_artifacts(dataset_key=dataset_key)


def format_currency(amount: float, currency: str) -> str:
    return f"{amount:,.0f} {currency}".replace(",", ".")


def main() -> None:
    st.title("🛡️ conformal-risk-sim — Conformal Prediction & HITL Risk Simülatörü")
    st.caption(
        "AUC/F1 tek başına yetmez: Finansal maliyet matrisi, analist inceleme kapasitesi ve "
        "istatistiksel kapsama garantisiyle (Conformal Prediction) 3 bölgeli karar optimizasyonu."
    )

    with st.sidebar:
        st.header("📂 Veri Seti Seçimi")
        dataset_key = st.radio(
            "Test Edilecek Veri Seti",
            options=list(DATASET_OPTIONS.keys()),
            format_func=lambda k: DATASET_OPTIONS[k],
            index=0,
        )

    calib_df, test_df, shap_df, top_features_df, metadata = get_artifacts(dataset_key)
    currency = metadata.get("currency", "TL")
    time_unit = metadata.get("time_unit_label", "Test Günü")
    feature_cols = metadata["feature_columns"]
    feature_labels = ULB_FEATURE_LABELS_TR if dataset_key == "real_creditcard" else FEATURE_LABELS_TR

    is_real = dataset_key == "real_creditcard"

    # --- Sidebar: 4 Core Business Parameters + Conformal Controls ---
    with st.sidebar:
        st.divider()
        st.header(f"⚙️ İş Maliyeti & Kapasite ({currency})")
        fraud_loss_val = st.slider(
            f"Ortalama Fraud Kaybı (FN Maliyeti, {currency})",
            min_value=100 if is_real else 500,
            max_value=10_000 if is_real else 25_000,
            value=1_500 if is_real else 4_500,
            step=100 if is_real else 250,
            help="Kaçırılan bir dolandırıcılık işleminin ortalama finansal zararı.",
        )
        fp_cost_val = st.slider(
            f"Yanlış Engelleme Maliyeti (FP Maliyeti, {currency})",
            min_value=10 if is_real else 50,
            max_value=1_000 if is_real else 3_000,
            value=120 if is_real else 350,
            step=10 if is_real else 50,
            help="Meşru müşteriyi yanlışlıkla engellemenin churn / itibar maliyeti.",
        )
        review_cost_val = st.slider(
            f"Manuel İnceleme Maliyeti (HITL, {currency})",
            min_value=2 if is_real else 10,
            max_value=150 if is_real else 500,
            value=15 if is_real else 45,
            step=1 if is_real else 5,
            help="Bir işlemin risk analisti tarafından incelenmesinin operasyonel maliyeti.",
        )
        daily_capacity = st.slider(
            f"Dönem Başı Maksimum Analist Kapasitesi (Vaka / {time_unit})",
            min_value=0,
            max_value=200,
            value=40 if is_real else 45,
            step=5,
            help="Operasyon ekibinin her zaman penceresinde inceleyebileceği en fazla belirsiz işlem.",
        )

        st.divider()
        st.header("📐 Conformal Prediction Ayarları")
        alpha = st.slider(
            "Fraud Kaçırma Toleransı (α₁)",
            min_value=0.01,
            max_value=0.25,
            value=0.12 if is_real else 0.10,
            step=0.01,
            help="Fraud sınıfı kapsama garantisi: 1 - α₁. Küçük α₁ daha geniş HITL belirsizlik bölgesi üretir.",
        )
        class_conditional = st.toggle(
            "Sınıf Koşullu (Mondrian) Conformal",
            value=True,
            help="Dengesiz fraud verisinde (%0.13 gibi) hem meşru hem fraud sınıfı için ayrı kapsama garantisi sağlar.",
        )
        alpha_0: float | None = None
        if class_conditional:
            if is_real:
                alpha_0_bp = st.slider(
                    "Meşru Sınıf Oto-Engelleme Toleransı (α₀, %)",
                    min_value=0.01,
                    max_value=1.00,
                    value=0.03,
                    step=0.01,
                    help="Aşırı dengesiz gerçek veride (%0.13 fraud) meşru müşterilerin yanlışlıkla otomatik engellenme üst sınırı.",
                )
                alpha_0 = alpha_0_bp / 100.0
            else:
                alpha_0 = st.slider(
                    "Meşru Sınıf Oto-Engelleme Toleransı (α₀)",
                    min_value=0.01,
                    max_value=0.25,
                    value=0.10,
                    step=0.01,
                )
        analyst_accuracy = st.slider(
            "Analist Doğruluk Oranı",
            min_value=0.75,
            max_value=1.00,
            value=0.94,
            step=0.01,
        )

        st.divider()
        st.subheader("📊 Model & Veri Özeti (Temporal Split)")
        test_m = metadata["test_metrics"]
        st.markdown(
            f"- **Veri:** {metadata.get('dataset_name', dataset_key)}\n"
            f"- **Train / Calib / Test:** `{metadata['n_train']:,}` / `{metadata['n_calib']:,}` / `{metadata['n_test']:,}`\n"
            f"- **Test Fraud Oranı:** `%{test_m['base_rate'] * 100:.2f}`\n"
            f"- **Test ROC-AUC:** `{test_m['roc_auc']:.4f}`\n"
            f"- **Test PR-AUC:** `{test_m['pr_auc']:.4f}`\n"
            f"- **Test ECE (Kalibrasyon):** `{test_m['ece']:.4f}`"
        )

    params = CostParameters(
        fraud_loss_try=float(fraud_loss_val),
        false_positive_cost_try=float(fp_cost_val),
        review_cost_try=float(review_cost_val),
        analyst_accuracy=float(analyst_accuracy),
    )

    # Fit Split Conformal on held-out calibration predictions
    conformal = SplitConformalClassifier(class_conditional=class_conditional).fit(
        y_calib=calib_df[TARGET_COLUMN].to_numpy(),
        p_calib=calib_df["p_fraud"].to_numpy(),
    )
    conf_res = conformal.predict_sets(
        test_df["p_fraud"].to_numpy(), alpha=alpha, alpha_0=alpha_0
    )

    breakdowns, routing = compare_strategies(
        y_true=test_df[TARGET_COLUMN].to_numpy(),
        p_fraud=test_df["p_fraud"].to_numpy(),
        prediction_sets=conf_res.prediction_sets,
        day_indices=test_df["day_index"].to_numpy(),
        params=params,
        daily_capacity=daily_capacity,
    )
    classic_bd, opt_bd, hitl_bd = breakdowns

    tab1, tab2, tab3 = st.tabs(
        [
            "💰 1. Maliyet & Kapasite Simülatörü",
            "🔍 2. Analist İnceleme Kuyruğu (SHAP)",
            "📉 3. Concept Drift & ACI Takibi",
        ]
    )

    # =========================================================================
    # TAB 1: COST & CAPACITY SIMULATOR
    # =========================================================================
    with tab1:
        savings_vs_classic = classic_bd.total_cost_try - hitl_bd.total_cost_try
        savings_vs_opt = opt_bd.total_cost_try - hitl_bd.total_cost_try

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Conformal HITL Toplam Maliyet",
            format_currency(hitl_bd.total_cost_try, currency),
            delta=f"{format_currency(-savings_vs_classic, currency)} vs Klasik (0.50)",
            delta_color="inverse",
        )
        c2.metric(
            "Maliyet Optimize Eşiğe Göre Tasarruf",
            format_currency(savings_vs_opt, currency),
            delta=f"{(savings_vs_opt / max(opt_bd.total_cost_try, 1.0)) * 100:.1f}%",
        )
        c3.metric(
            "Yakalanan Fraud Oranı (HITL)",
            f"%{hitl_bd.fraud_capture_rate * 100:.1f}",
            delta=f"+{(hitl_bd.fraud_capture_rate - classic_bd.fraud_capture_rate) * 100:.1f} puan vs 0.50",
        )
        c4.metric(
            "HITL İnceleme & Kapasite Taşması",
            f"{hitl_bd.hitl_review_count:,} vaka",
            delta=f"Taşma: {routing.overflow_count:,} vaka",
            delta_color="off",
        )

        col_left, col_right = st.columns([1.35, 1.0])

        with col_left:
            st.subheader(f"Strateji Bazlı Maliyet Kırılımı ({currency})")
            cost_df = pd.DataFrame(
                [
                    {
                        "Strateji": b.strategy_name,
                        "Kaçırılan Fraud (FN)": b.fn_cost_try,
                        "Yanlış Engelleme (FP)": b.fp_cost_try,
                        "Analist İnceleme (HITL)": b.review_cost_try,
                        "Toplam Maliyet": b.total_cost_try,
                    }
                    for b in breakdowns
                ]
            )
            melted = cost_df.melt(
                id_vars=["Strateji"],
                value_vars=[
                    "Kaçırılan Fraud (FN)",
                    "Yanlış Engelleme (FP)",
                    "Analist İnceleme (HITL)",
                ],
                var_name="Maliyet Kalemi",
                value_name=f"Tutar ({currency})",
            )
            fig_cost = px.bar(
                melted,
                x="Strateji",
                y=f"Tutar ({currency})",
                color="Maliyet Kalemi",
                barmode="stack",
                color_discrete_map={
                    "Kaçırılan Fraud (FN)": "#EF4444",
                    "Yanlış Engelleme (FP)": "#F59E0B",
                    "Analist İnceleme (HITL)": "#3B82F6",
                },
                text_auto=".2s",
            )
            fig_cost.update_layout(height=380, margin=dict(t=20, b=20))
            st.plotly_chart(fig_cost, use_container_width=True)

        with col_right:
            st.subheader("3 Bölgeli Karar Dağılımı")
            zone_df = pd.DataFrame(
                {
                    "Karar Bölgesi": [
                        "{0} Otomatik Onay",
                        "{0,1} İnsan İncelemesi (HITL)",
                        "{1} Otomatik Engelleme",
                    ],
                    "İşlem Sayısı": [
                        hitl_bd.auto_approve_count,
                        hitl_bd.hitl_review_count,
                        hitl_bd.auto_block_count,
                    ],
                }
            )
            fig_zone = px.pie(
                zone_df,
                names="Karar Bölgesi",
                values="İşlem Sayısı",
                hole=0.45,
                color="Karar Bölgesi",
                color_discrete_map={
                    "{0} Otomatik Onay": "#10B981",
                    "{0,1} İnsan İncelemesi (HITL)": "#3B82F6",
                    "{1} Otomatik Engelleme": "#EF4444",
                },
            )
            fig_zone.update_layout(height=380, margin=dict(t=20, b=20))
            st.plotly_chart(fig_zone, use_container_width=True)

        st.subheader(f"{time_unit} Bazlı Analist Kapasitesi vs. Belirsiz Vaka Kuyruğu")
        qstats = routing.daily_queue_stats
        fig_cap = go.Figure()
        fig_cap.add_trace(
            go.Bar(
                x=qstats["day_index"],
                y=qstats["reviewed"],
                name="İncelenen (Kapasite İçi)",
                marker_color="#3B82F6",
            )
        )
        fig_cap.add_trace(
            go.Bar(
                x=qstats["day_index"],
                y=qstats["overflow"],
                name="Kapasite Taşması (Otomatik Yönlendirilen)",
                marker_color="#9CA3AF",
            )
        )
        fig_cap.add_hline(
            y=daily_capacity,
            line_dash="dash",
            line_color="#EF4444",
            annotation_text=f"Kapasite ({daily_capacity})",
        )
        fig_cap.update_layout(
            barmode="stack",
            xaxis_title=time_unit,
            yaxis_title="Vaka Sayısı",
            height=300,
            margin=dict(t=20, b=20),
        )
        st.plotly_chart(fig_cap, use_container_width=True)

        st.subheader("Detaylı Strateji Karşılaştırma Tablosu")
        summary_table = pd.DataFrame(
            [
                {
                    "Strateji": b.strategy_name,
                    f"Toplam Maliyet ({currency})": round(b.total_cost_try, 0),
                    f"İşlem Başı Maliyet ({currency})": round(b.cost_per_tx_try, 2),
                    f"FN Maliyeti ({currency})": round(b.fn_cost_try, 0),
                    f"FP Maliyeti ({currency})": round(b.fp_cost_try, 0),
                    f"HITL Maliyeti ({currency})": round(b.review_cost_try, 0),
                    "Fraud Yakalama (%)": round(b.fraud_capture_rate * 100, 1),
                    "HITL Vaka": b.hitl_review_count,
                }
                for b in breakdowns
            ]
        )
        st.dataframe(summary_table, width="stretch", hide_index=True)

    # =========================================================================
    # TAB 2: ANALYST HITL QUEUE & SHAP RATIONALE CARD
    # =========================================================================
    with tab2:
        st.subheader("Analist İnceleme Kuyruğu — Beklenen Kayba Göre Önceliklendirilmiş")
        queue_df = test_df.copy()
        queue_df["prediction_set"] = conf_res.prediction_sets
        queue_df["action"] = routing.actions
        queue_df["expected_loss"] = routing.priority_scores

        hitl_queue = (
            queue_df[queue_df["action"] == ACTION_HITL_REVIEW]
            .sort_values("expected_loss", ascending=False)
            .reset_index(drop=True)
        )

        # Restrict SHAP dropdown to transactions with precomputed SHAP rows
        shap_ids = set(shap_df["transaction_id"].tolist())
        hitl_with_shap = hitl_queue[hitl_queue["transaction_id"].isin(shap_ids)]

        if hitl_queue.empty:
            st.info(
                "Mevcut α ve kapasite ayarlarıyla HITL inceleme kuyruğunda vaka bulunmuyor. "
                "α değerini düşürerek veya kapasiteyi artırarak belirsiz vakaları inceleyebilirsiniz."
            )
        else:
            st.caption(
                f"Toplam **{len(hitl_queue):,}** vaka analist kuyruğuna yönlendirildi. "
                "Aşağıdan bir işlem seçerek SHAP gerekçe kartını inceleyin."
            )
            base_display = [
                "transaction_id",
                "transaction_dt",
                "amount_try",
                "p_fraud",
                "expected_loss",
                "prediction_set",
            ]
            extra_display = [
                c for c in ("tx_count_1h", "device_change_flag", "is_international") if c in hitl_queue.columns
            ]
            st.dataframe(
                hitl_queue[base_display + extra_display].head(50),
                width="stretch",
                hide_index=True,
            )

            if hitl_with_shap.empty:
                st.warning("Seçili kuyrukta önceden hesaplanmış SHAP satırı bulunamadı.")
            else:
                tx_options = hitl_with_shap["transaction_id"].head(100).tolist()
                selected_tx = st.selectbox(
                    "Gerekçe Kartı İçin İşlem Seçin (En Yüksek Beklenen Kayıp İlk 100)",
                    options=tx_options,
                )

                tx_row = hitl_with_shap[hitl_with_shap["transaction_id"] == selected_tx].iloc[0]
                shap_row = shap_df[shap_df["transaction_id"] == selected_tx].iloc[0]
                if top_features_df is not None:
                    feat_row = top_features_df[
                        top_features_df["transaction_id"] == selected_tx
                    ].iloc[0]
                else:
                    feat_row = tx_row

                rationale = build_rationale_card(
                    feat_row,
                    shap_row,
                    top_k=3,
                    feature_columns=feature_cols,
                    feature_labels=feature_labels,
                )

                st.divider()
                card_left, card_right = st.columns([1.05, 1.15])

                with card_left:
                    st.markdown(f"### 🪪 SHAP Gerekçe Kartı — `{selected_tx}`")
                    st.markdown(
                        f"**Neden belirsiz kuyruğuna (`{{0,1}}`) düştü?**\n\n"
                        f"Model olasılığı **`{tx_row['p_fraud']:.2%}`** ile kesin onay ve kesin engelleme "
                        f"conformal eşikleri arasında kaldı. Beklenen kayıp: **{format_currency(tx_row['expected_loss'], currency)}**."
                    )
                    for idx, item in enumerate(rationale, start=1):
                        icon = "🔺" if item.direction == "risk_artirici" else "🟢"
                        st.markdown(f"{idx}. {icon} {item.summary_tr}")

                    actual_label = (
                        "🔴 Gerçek Fraud (1)"
                        if int(tx_row[TARGET_COLUMN]) == 1
                        else "🟢 Meşru İşlem (0)"
                    )
                    st.info(
                        f"**Replay Gerçek Etiketi (Sadece Simülasyon Doğrulaması):** {actual_label}"
                    )

                with card_right:
                    st.markdown("### Özellik Bazlı SHAP Katkıları (İlk 8 Etken)")
                    shap_pairs = [
                        {
                            "Özellik": feature_labels.get(col, col),
                            "SHAP": float(shap_row[col]),
                        }
                        for col in feature_cols
                    ]
                    shap_plot_df = (
                        pd.DataFrame(shap_pairs)
                        .assign(abs_shap=lambda d: d["SHAP"].abs())
                        .sort_values("abs_shap", ascending=False)
                        .head(8)
                        .sort_values("SHAP")
                    )
                    shap_plot_df["Etki"] = np.where(
                        shap_plot_df["SHAP"] >= 0, "Risk Artırıcı", "Risk Azaltıcı"
                    )
                    fig_shap = px.bar(
                        shap_plot_df,
                        x="SHAP",
                        y="Özellik",
                        color="Etki",
                        orientation="h",
                        color_discrete_map={
                            "Risk Artırıcı": "#EF4444",
                            "Risk Azaltıcı": "#10B981",
                        },
                    )
                    fig_shap.update_layout(height=340, margin=dict(t=10, b=20))
                    st.plotly_chart(fig_shap, use_container_width=True)

    # =========================================================================
    # TAB 3: CONCEPT DRIFT & ADAPTIVE CONFORMAL (ACI)
    # =========================================================================
    with tab3:
        st.subheader("Zaman İçinde Kapsama Takibi: Statik Split Conformal vs. ACI")
        gamma = st.slider(
            "ACI Öğrenme Hızı (γ — Adaptasyon Adım Büyüklüğü)",
            min_value=0.005,
            max_value=0.050,
            value=0.020,
            step=0.005,
            help="Yüksek γ, dağılım kaymasına daha hızlı tepki verir ancak α_t salınımını artırabilir.",
        )

        drift_df = simulate_drift_comparison(
            split_conformal=conformal,
            p_test=test_df["p_fraud"].to_numpy(),
            y_test=test_df[TARGET_COLUMN].to_numpy(),
            day_indices=test_df["day_index"].to_numpy(),
            params=params,
            alpha=alpha,
            gamma=gamma,
            daily_capacity=daily_capacity,
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Hedef Kapsama (1 - α)", f"%{(1.0 - alpha) * 100:.1f}")
        m2.metric(
            "Ortalama Statik Conformal Kapsama",
            f"%{drift_df['static_coverage'].mean() * 100:.2f}",
            delta=f"{(drift_df['static_coverage'].mean() - (1.0 - alpha)) * 100:+.2f} puan",
        )
        m3.metric(
            "Ortalama ACI Kapsama",
            f"%{drift_df['aci_coverage'].mean() * 100:.2f}",
            delta=f"{(drift_df['aci_coverage'].mean() - (1.0 - alpha)) * 100:+.2f} puan",
        )

        fig_cov = go.Figure()
        fig_cov.add_trace(
            go.Scatter(
                x=drift_df["day_index"],
                y=drift_df["static_rolling_cov"],
                mode="lines+markers",
                name="Statik Split Conformal (3 Dönem Ort.)",
                line=dict(color="#EF4444", width=2.5),
            )
        )
        fig_cov.add_trace(
            go.Scatter(
                x=drift_df["day_index"],
                y=drift_df["aci_rolling_cov"],
                mode="lines+markers",
                name="Adaptif Conformal — ACI (3 Dönem Ort.)",
                line=dict(color="#10B981", width=2.5),
            )
        )
        fig_cov.add_hline(
            y=1.0 - alpha,
            line_dash="dash",
            line_color="#6B7280",
            annotation_text=f"Hedef Kapsama ({1.0 - alpha:.0%})",
        )
        if not is_real:
            drift_day = int(
                drift_df["day_index"].min()
                + (drift_df["day_index"].max() - drift_df["day_index"].min()) * 0.25
            )
            fig_cov.add_vline(
                x=drift_day,
                line_dash="dot",
                line_color="#F59E0B",
                annotation_text="Concept Drift Başlangıcı",
            )
        fig_cov.update_layout(
            xaxis_title=time_unit,
            yaxis_title="Ampirik Kapsama Oranı",
            yaxis=dict(range=[0.6, 1.02], tickformat=".0%"),
            height=380,
            margin=dict(t=20, b=20),
        )
        st.plotly_chart(fig_cov, use_container_width=True)

        col_d1, col_d2 = st.columns(2)
        with col_d1:
            st.markdown("#### ACI Dinamik αₜ Adaptasyonu")
            fig_alpha = px.line(
                drift_df,
                x="day_index",
                y="aci_alpha_t",
                markers=True,
                labels={"day_index": time_unit, "aci_alpha_t": "Dönem Ortalama αₜ"},
            )
            fig_alpha.add_hline(y=alpha, line_dash="dash", line_color="#6B7280")
            fig_alpha.update_layout(height=300, margin=dict(t=15, b=15))
            st.plotly_chart(fig_alpha, use_container_width=True)

        with col_d2:
            st.markdown("#### Gerçek Fraud Oranı vs. ACI HITL Kuyruk Oranı")
            fig_rate = go.Figure()
            fig_rate.add_trace(
                go.Scatter(
                    x=drift_df["day_index"],
                    y=drift_df["fraud_rate"],
                    mode="lines+markers",
                    name="Gerçek Fraud Oranı",
                    line=dict(color="#EF4444"),
                )
            )
            fig_rate.add_trace(
                go.Scatter(
                    x=drift_df["day_index"],
                    y=drift_df["aci_hitl_rate"],
                    mode="lines+markers",
                    name="ACI HITL Kuyruk Oranı",
                    line=dict(color="#3B82F6"),
                )
            )
            fig_rate.update_layout(
                xaxis_title=time_unit,
                yaxis_title="Oran",
                yaxis=dict(tickformat=".1%"),
                height=300,
                margin=dict(t=15, b=15),
            )
            st.plotly_chart(fig_rate, use_container_width=True)


if __name__ == "__main__":
    main()
