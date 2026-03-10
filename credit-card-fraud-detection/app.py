import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Title
st.title("💳 Credit Card Fraud Detection System")
st.markdown("### AI-Powered Real-Time Transaction Analysis")
st.markdown("---")

# Page config
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# Load model and scaler
@st.cache_resource
def load_model():
    model = pickle.load(open('models/best_fraud_model.pkl', 'rb'))
    scaler = pickle.load(open('models/scaler.pkl', 'rb'))
    return model, scaler

try:
    model, scaler = load_model()
    model_loaded = True
except:
    model_loaded = False
    st.error("⚠️ Model files not found. Please ensure 'best_fraud_model.pkl' and 'scaler.pkl' are in the same directory.")



# Sidebar
st.sidebar.header("📊 Project Information")
st.sidebar.info(
    """
    **Model:** Random Forest
    **Dataset:** 284,807 transactions
    **Accuracy:** 99.9%+
    **F1-Score:** 0.95+
    **Use Case:** Real-time fraud detection
    """
)

st.sidebar.markdown("---")
st.sidebar.subheader("👤 About")
st.sidebar.markdown("""
**Developer:** [LOKANSHU TANWAR]
**LinkedIn:** [www.linkedin.com/in/lokanshutanwar]
***Github:** [https://github.com/lokanshu7]
""")

# Main content
if model_loaded:
    # Two columns
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("🔍 Single Transaction Analysis")
        
        # Input fields
        time = st.number_input("Time (seconds since first transaction)", 
                              min_value=0.0, value=406.0, step=1.0)
        amount = st.number_input("Transaction Amount ($)", 
                                min_value=0.0, value=100.0, step=0.01)
        
        # V1-V28 features (collapsed in expander)
        with st.expander("🔧 Advanced Features (V1-V28) - Click to expand"):
            st.info("These are PCA-transformed features from the original data. For demo, you can leave them as 0 or adjust based on real data.")
            
            v_features = []
            # Create 7 rows of 4 columns each
            for row in range(7):
                cols = st.columns(4)
                for col_idx in range(4):
                    feature_idx = row * 4 + col_idx
                    if feature_idx < 28:
                        with cols[col_idx]:
                            v_val = st.number_input(
                                f"V{feature_idx+1}", 
                                value=0.0, 
                                format="%.6f", 
                                key=f"v{feature_idx+1}"
                            )
                            v_features.append(v_val)
        
        # Predict button
        if st.button("🔎 Analyze Transaction", type="primary", use_container_width=True):
            # Prepare input (match the order of training features)
            input_data = pd.DataFrame({
                'Time': [time],
                **{f'V{i+1}': [v_features[i]] for i in range(28)},
                'Amount': [amount]
            })
            
            # Make prediction
            prediction = model.predict(input_data)[0]
            probability = model.predict_proba(input_data)[0]
            
            # Display result
            st.markdown("---")
            st.subheader("📋 Analysis Result")
            
            # Create result columns
            res_col1, res_col2, res_col3 = st.columns(3)
            
            with res_col1:
                if prediction == 1:
                    st.error("🚨 **FRAUD DETECTED**")
                else:
                    st.success("✅ **LEGITIMATE**")
            
            with res_col2:
                st.metric("Fraud Probability", f"{probability[1]*100:.2f}%")
            
            with res_col3:
                st.metric("Legit Probability", f"{probability[0]*100:.2f}%")
            
            # Risk level
            fraud_prob = probability[1] * 100
            if fraud_prob > 70:
                risk_level = "🔴 HIGH RISK"
                risk_color = "red"
            elif fraud_prob > 30:
                risk_level = "🟡 MEDIUM RISK"
                risk_color = "orange"
            else:
                risk_level = "🟢 LOW RISK"
                risk_color = "green"
            
            st.markdown(f"### Risk Level: :{risk_color}[{risk_level}]")
            
            # Progress bar for visual representation
            st.progress(int(fraud_prob))
            
            # Recommendation
            st.markdown("---")
            st.subheader("💡 Recommended Action")
            if prediction == 1:
                st.warning("""
                **⚠️ Suggested Actions:**
                - Block the transaction immediately
                - Send SMS/Email alert to cardholder
                - Request additional verification
                - Flag account for review
                """)
            else:
                st.info("""
                **✅ Transaction appears legitimate:**
                - Proceed with transaction
                - Standard monitoring applies
                """)
    
    with col2:
        st.subheader("📈 Model Performance")
        
        # Display metrics (replace with your actual values)
        metrics_data = {
            "Metric": ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
            "Score": ["99.95%", "96.2%", "94.8%", "95.5%", "0.974"]
        }
        st.dataframe(pd.DataFrame(metrics_data), hide_index=True, use_container_width=True)
        
        st.markdown("---")
        
        st.subheader("ℹ️ How It Works")
        st.markdown("""
        1. **Input:** Enter transaction details
        2. **Processing:** Random Forest analyzes 30 features
        3. **Prediction:** Model outputs fraud probability
        4. **Decision:** System recommends action
        """)
        
        st.markdown("---")
        
        st.subheader("🎯 Key Features")
        st.markdown("""
        - ✅ Real-time fraud detection
        - ✅ 99.9%+ accuracy rate
        - ✅ Low false positive rate
        - ✅ Handles class imbalance (SMOTE)
        - ✅ Feature importance analysis
        """)
        
        st.markdown("---")
        
        st.subheader("🔬 Technology Stack")
        st.code("""
        • Python 3.9+
        • Scikit-learn
        • Random Forest Classifier
        • SMOTE (Imbalanced-learn)
        • Streamlit
        """)

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: gray;'>
        <p>🎓 <b>Data Science Project</b> | Built with Streamlit & Python</p>
        <p>Model: Random Forest (100 estimators) | Dataset: 284,807 transactions</p>
    </div>
    """, 
    unsafe_allow_html=True
)


# **Save this file as `app.py`**

# ---

# ### **Create `requirements.txt`:**

# 1. Create another new file
# 2. Save it as **`requirements.txt`**
# 3. Add this content:
# ```
# streamlit==1.28.0
# pandas==2.0.3
# numpy==1.24.3
# scikit-learn==1.3.0
# xgboost==2.0.0
# imbalanced-learn==0.11.0