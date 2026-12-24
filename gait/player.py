import streamlit as st


def show_video(data, *, comparison=False):
    """Keep both landscape and portrait recordings within the review layout."""
    st.html("""
        <style>
        .st-key-gait-player { max-width: 768px; }
        .st-key-gait-player video { max-height: 340px; object-fit: contain; }
        .st-key-gait-player h4 { margin: 0; padding: 0; }
        </style>
    """)
    with st.container(key="gait-player"):
        if comparison:
            left, right = st.columns(2)
            left.markdown("#### Исходное видео")
            right.markdown("#### Скелет MediaPipe")
        st.video(data, format="video/mp4")
