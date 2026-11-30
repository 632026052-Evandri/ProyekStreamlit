
import streamlit as st

st.title("Halo Streamlit!")
st.write("Aplikasi pertama saya sudah berjalan.")

nama = st.text_input("Masukkan nama kamu")
if nama:
    st.success("Selamat datang, falentinus evandri abi")
