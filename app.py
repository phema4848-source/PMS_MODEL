import streamlit as st
import json
import time
from llama_cpp import Llama

# ------------------------------
# 1. Page Configuration
# ------------------------------
st.set_page_config(page_title="PMS Intelligence", layout="wide")
st.title("🩺 Medical Device PMS Complaint Analyzer")

@st.cache_resource
def load_pms_model():
    # Optimization: n_threads=8 for your i5-12450H
    # Optimization: n_batch=512 helps with initial prompt processing speed
    return Llama(
        model_path="pms_mistral.q4_k_m.gguf",
        n_ctx=1024,
        n_threads=8, 
        n_batch=512,
        use_mlock=True
    )

llm = load_pms_model()

# ------------------------------
# 2. UI Layout
# ------------------------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("📥 Input")
    user_input = st.text_area("Paste complaint text:", height=300, placeholder="Enter complaint details here...")
    analyze_btn = st.button("🚀 Run Analysis")

with col2:
    st.subheader("📂 Structured Output")
    
    if analyze_btn and user_input.strip():
        with st.spinner("Processing... (This should take ~60-90s on your CPU)"):
            start_time = time.time()
            
            # The exact prompt format the model was trained for
            prompt = f"<s>[INST] Extract all complaints into a JSON list. Output ONLY JSON. \n\n{user_input} [/INST]"

            # NO STREAMING: This allows the CPU to focus 100% on the math
            response = llm(
                prompt,
                max_tokens=450,
                temperature=0.1,
                top_p=0.9,
                stop=["</s>"]
            )
            
            full_text = response["choices"][0]["text"]
            end_time = time.time()
            duration = round(end_time - start_time, 2)

            # 3. CLEAN AND DISPLAY
            try:
                # Find JSON bounds in case the model added extra text
                start_idx = full_text.find('[')
                end_idx = full_text.rfind(']') + 1
                json_str = full_text[start_idx:end_idx]
                
                parsed_json = json.loads(json_str)
                st.code(json.dumps(parsed_json, indent=4), language="json")
                st.success(f"Analysis Complete in {duration} seconds!")
            except Exception as e:
                st.code(full_text)
                st.warning("JSON formatting failed, but raw output is shown above.")