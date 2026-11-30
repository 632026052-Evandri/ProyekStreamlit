
import streamlit as st

st.title("Halo Streamlit!")
st.write("Aplikasi pertama saya sudah berjalan.")

nama = st.text_input("falentinus evandri abi")
if nama:
    st.success("Selamat datang, falentinus evandri abi")
